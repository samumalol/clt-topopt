"""Finite-element checks against closed-form results. Run: pytest -s tests"""
import numpy as np
import pytest

from clt_topopt.fe import SPDSolver, UpperAssembler, VoxelMesh, hex8_stiffness
from clt_topopt.material import TimberMaterial, isotropic_stiffness


def test_rotation_90_swaps_x_and_y():
    m = TimberMaterial()
    C0, C90 = m.stiffness(0), m.stiffness(90)
    perm = [1, 0, 2, 4, 3, 5]  # xx<->yy, yz<->xz
    assert np.allclose(C90, C0[np.ix_(perm, perm)], rtol=1e-9, atol=1e-3)
    assert np.all(np.linalg.eigvalsh(C0) > 0)
    # rolling shear: for a 90 degree layer the x-z shear stiffness is G_TR
    assert np.isclose(C90[4, 4], m.G_TR) and np.isclose(C0[4, 4], m.G_LR)


@pytest.mark.parametrize("incompatible", [False, True])
def test_element_rigid_body_modes(incompatible):
    KE = hex8_stiffness(TimberMaterial().stiffness(90), (0.1, 0.1, 0.04), incompatible)
    ev = np.linalg.eigvalsh(KE)
    assert np.allclose(KE, KE.T)
    assert np.sum(np.abs(ev) < 1e-8 * ev.max()) == 6
    assert ev.min() > -1e-8 * ev.max()


def _solve_beam(nelx, nely, nelz, L, b, h, D_list, layer_of_z, fixed, F, solver="auto"):
    mesh = VoxelMesh(nelx, nely, nelz, L / nelx, b / nely, h / nelz)
    KEs = np.stack([hex8_stiffness(D, (mesh.dx, mesh.dy, mesh.dz), True) for D in D_list])
    iu, ju = np.triu_indices(24)
    group = layer_of_z[mesh.elem_ez]
    asm = UpperAssembler(mesh, fixed(mesh))
    K = asm.assemble(KEs[:, iu, ju][group])
    u = np.zeros(mesh.ndof)
    f = F(mesh)
    u[asm.free] = SPDSolver(solver).solve(K, f[asm.free])
    return mesh, u


def test_pardiso_matches_scipy():
    D = [isotropic_stiffness(1e10, 0.3)]

    def fixed(m):
        n = m.node_id(*np.meshgrid(0, np.arange(m.nny), np.arange(m.nnz), indexing="ij"))
        return (3 * n.ravel()[:, None] + np.arange(3)).ravel()

    def F(m):
        f = np.zeros(m.ndof)
        f[3 * m.node_id(m.nelx, 0, m.nelz) + 2] = -1e3
        return f

    _, u1 = _solve_beam(8, 3, 2, 1.0, 0.3, 0.2, D, np.zeros(2, int), fixed, F, "pardiso")
    _, u2 = _solve_beam(8, 3, 2, 1.0, 0.3, 0.2, D, np.zeros(2, int), fixed, F, "scipy")
    assert np.allclose(u1, u2, rtol=1e-8, atol=1e-14)


@pytest.mark.parametrize("incompatible,tol", [(True, 0.03), (False, None)])
def test_isotropic_cantilever(incompatible, tol):
    """Tip-loaded cantilever vs Timoshenko beam theory. Coarse mesh: 2 elements over the depth."""
    E, nu, L, b, h, P = 10e9, 0.3, 2.0, 0.2, 0.2, 1e4
    nelx, nely, nelz = 20, 2, 2
    mesh = VoxelMesh(nelx, nely, nelz, L / nelx, b / nely, h / nelz)
    KE = hex8_stiffness(isotropic_stiffness(E, nu), (mesh.dx, mesh.dy, mesh.dz), incompatible)
    iu, ju = np.triu_indices(24)
    J, K_ = np.meshgrid(np.arange(mesh.nny), np.arange(mesh.nnz), indexing="ij")
    clamp = mesh.node_id(0, J, K_).ravel()
    tip = mesh.node_id(nelx, J, K_).ravel()
    fixed = (3 * clamp[:, None] + np.arange(3)).ravel()
    asm = UpperAssembler(mesh, fixed)
    Kg = asm.assemble(np.tile(KE[iu, ju], (mesh.nele, 1)))
    f = np.zeros(mesh.ndof)
    f[3 * tip + 2] = -P / tip.size
    u = np.zeros(mesh.ndof)
    u[asm.free] = SPDSolver().solve(Kg, f[asm.free])
    w_fe = -u[3 * tip + 2].mean()
    I, A, G = b * h**3 / 12, b * h, E / (2 * (1 + nu))
    w_ref = P * L**3 / (3 * E * I) + P * L / (5 / 6 * G * A)
    err = w_fe / w_ref - 1
    print(f"\ncantilever {'H8I' if incompatible else 'H8 '}: FE {w_fe:.4e}  Timoshenko {w_ref:.4e}  error {err:+.2%}")
    if tol is not None:
        assert abs(err) < tol
    else:
        assert err < -0.08  # plain H8 locks: clearly too stiff on this mesh


@pytest.mark.parametrize("elems_per_layer", [1, 2])
def test_clt_strip_vs_shear_analogy(elems_per_layer):
    """Simply supported 5-layer CLT strip under uniform load vs the shear-analogy (Kreuzinger) beam."""
    m = TimberMaterial()
    layup = [0, 90, 0, 90, 0]
    t, L, b, q = 0.04, 4.0, 0.4, 5e3
    nelx, nely = 40, 4
    nelz = len(layup) * elems_per_layer
    mesh = VoxelMesh(nelx, nely, nelz, L / nelx, b / nely, t / elems_per_layer)
    angles = [0, 90]
    KEs = np.stack([hex8_stiffness(m.stiffness(a), (mesh.dx, mesh.dy, mesh.dz), True) for a in angles])
    iu, ju = np.triu_indices(24)
    layer = mesh.elem_ez // elems_per_layer
    group = np.array([angles.index(a) for a in layup])[layer]

    j = np.arange(mesh.nny)
    left = mesh.node_id(0, j, 0)
    right = mesh.node_id(nelx, j, 0)
    fixed = np.concatenate([3 * left + 2, 3 * right + 2, 3 * left, [3 * left[0] + 1]])
    asm = UpperAssembler(mesh, fixed)
    Kg = asm.assemble(KEs[:, iu, ju][group])
    f = np.zeros(mesh.ndof)
    I_, J_ = np.meshgrid(np.arange(nelx), np.arange(nely), indexing="ij")
    w = q * mesh.dx * mesh.dy / 4
    for di, dj in ((0, 0), (1, 0), (1, 1), (0, 1)):
        np.add.at(f, 3 * mesh.node_id(I_ + di, J_ + dj, nelz).ravel() + 2, -w)
    u = np.zeros(mesh.ndof)
    u[asm.free] = SPDSolver().solve(Kg, f[asm.free])
    Jm, Km = np.meshgrid(j, np.arange(mesh.nnz), indexing="ij")
    w_fe = -u[3 * mesh.node_id(nelx // 2, Jm, Km).ravel() + 2].mean()

    # shear analogy (gamma = 1 limit is not assumed; layered beam with shear flexible cross layers)
    h = t * len(layup)
    zc = (np.arange(len(layup)) + 0.5) * t - h / 2
    Ex = np.array([m.E_L if a == 0 else m.E_T for a in layup])
    Gxz = np.array([m.G_LR if a == 0 else m.G_TR for a in layup])
    EI = np.sum(Ex * b * (t**3 / 12 + t * zc**2))
    a_ = zc[-1] - zc[0]
    GA = a_**2 / (t / (2 * Gxz[0] * b) + np.sum(t / (Gxz[1:-1] * b)) + t / (2 * Gxz[-1] * b))
    qb = q * b
    w_ref = 5 * qb * L**4 / (384 * EI) + qb * L**2 / (8 * GA)
    err = w_fe / w_ref - 1
    print(f"\nCLT strip, {elems_per_layer} elem/layer: FE {w_fe * 1e3:.3f} mm  shear analogy {w_ref * 1e3:.3f} mm  error {err:+.2%}")
    assert abs(err) < 0.05
