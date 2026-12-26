"""Structured hexahedral voxel finite elements for layered orthotropic slabs.

Mesh conventions
----------------
* Elements are boxes of size dx * dy * dz on a regular grid.
* Element index e = ex + nelx * (ey + nely * ez); density arrays use shape
  (nelz, nely, nelx), so a C-order ravel gives the element index.
* Node index n = i + nnx * (j + nny * k) with nnx = nelx + 1, nny = nely + 1.
* DOF index = 3 * n + {0: ux, 1: uy, 2: uz}.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

# Local node order of the 8-node brick, as signs of the natural coordinates.
NODE_SIGNS = np.array(
    [
        [-1, -1, -1],
        [1, -1, -1],
        [1, 1, -1],
        [-1, 1, -1],
        [-1, -1, 1],
        [1, -1, 1],
        [1, 1, 1],
        [-1, 1, 1],
    ],
    dtype=float,
)
_GAUSS = (-1 / np.sqrt(3.0), 1 / np.sqrt(3.0))


def _strain_matrix(dN: np.ndarray) -> np.ndarray:
    """B matrix (6 x 3n) from shape-function derivatives dN (n x 3) w.r.t. x, y, z."""
    n = dN.shape[0]
    B = np.zeros((6, 3 * n))
    B[0, 0::3] = dN[:, 0]
    B[1, 1::3] = dN[:, 1]
    B[2, 2::3] = dN[:, 2]
    B[3, 1::3] = dN[:, 2]
    B[3, 2::3] = dN[:, 1]
    B[4, 0::3] = dN[:, 2]
    B[4, 2::3] = dN[:, 0]
    B[5, 0::3] = dN[:, 1]
    B[5, 1::3] = dN[:, 0]
    return B


def hex8_stiffness(D: np.ndarray, size: tuple[float, float, float], incompatible: bool = True) -> np.ndarray:
    """24x24 stiffness of a box element with constitutive matrix D.

    incompatible=True adds Wilson's nine incompatible bubble modes and
    condenses them out (often called H8I or Q6 in 3D). On box-shaped
    elements this passes the patch test and removes most shear locking in
    bending, which matters for thin slabs with one element per lamella.
    """
    a, b, c = size
    inv_j = np.array([2.0 / a, 2.0 / b, 2.0 / c])
    det_j = a * b * c / 8.0
    n_extra = 9 if incompatible else 0
    K = np.zeros((24 + n_extra, 24 + n_extra))
    s = NODE_SIGNS
    for xi in _GAUSS:
        for eta in _GAUSS:
            for zeta in _GAUSS:
                nat = np.array([xi, eta, zeta])
                f = 1.0 + s * nat
                dN_nat = np.empty((8, 3))
                dN_nat[:, 0] = s[:, 0] * f[:, 1] * f[:, 2] / 8.0
                dN_nat[:, 1] = s[:, 1] * f[:, 0] * f[:, 2] / 8.0
                dN_nat[:, 2] = s[:, 2] * f[:, 0] * f[:, 1] / 8.0
                B = _strain_matrix(dN_nat * inv_j)
                if incompatible:
                    # bubble modes P_m = 1 - nat_m^2, one per axis, for each displacement component
                    dP = np.diag(-2.0 * nat * inv_j)
                    B = np.hstack([B, _strain_matrix(dP)])
                K += B.T @ D @ B * det_j
    if incompatible:
        Kuu, Kua, Kaa = K[:24, :24], K[:24, 24:], K[24:, 24:]
        K = Kuu - Kua @ np.linalg.solve(Kaa, Kua.T)
    return 0.5 * (K + K.T)


class VoxelMesh:
    def __init__(self, nelx: int, nely: int, nelz: int, dx: float, dy: float, dz: float):
        self.nelx, self.nely, self.nelz = int(nelx), int(nely), int(nelz)
        self.dx, self.dy, self.dz = float(dx), float(dy), float(dz)
        self.nnx, self.nny, self.nnz = self.nelx + 1, self.nely + 1, self.nelz + 1
        self.nele = self.nelx * self.nely * self.nelz
        self.nnode = self.nnx * self.nny * self.nnz
        self.ndof = 3 * self.nnode
        self.shape = (self.nelz, self.nely, self.nelx)

        ez, ey, ex = np.meshgrid(
            np.arange(self.nelz), np.arange(self.nely), np.arange(self.nelx), indexing="ij"
        )
        self.elem_ex, self.elem_ey, self.elem_ez = ex.ravel(), ey.ravel(), ez.ravel()
        n0 = self.node_id(self.elem_ex, self.elem_ey, self.elem_ez)
        bottom = np.stack([n0, n0 + 1, n0 + 1 + self.nnx, n0 + self.nnx], axis=1)
        self.enodes = np.hstack([bottom, bottom + self.nnx * self.nny])
        self.edof = (3 * self.enodes[:, :, None] + np.arange(3)).reshape(self.nele, 24)

    def node_id(self, i, j, k):
        return np.asarray(i) + self.nnx * (np.asarray(j) + self.nny * np.asarray(k))

    @property
    def element_volume(self) -> float:
        return self.dx * self.dy * self.dz


class UpperAssembler:
    """Fast repeated assembly of K restricted to the free DOFs, upper triangle, CSR.

    The sparsity pattern and the slot of every element entry are computed
    once; each assembly is then a single weighted bincount.
    """

    def __init__(self, mesh: VoxelMesh, fixed_dofs: np.ndarray):
        free = np.ones(mesh.ndof, dtype=bool)
        free[np.asarray(fixed_dofs, dtype=np.int64)] = False
        self.free = np.flatnonzero(free)
        self.nfree = int(self.free.size)
        dofmap = np.full(mesh.ndof, -1, dtype=np.int64)
        dofmap[self.free] = np.arange(self.nfree)

        self.iu, self.ju = np.triu_indices(24)
        fi = dofmap[mesh.edof[:, self.iu]]
        fj = dofmap[mesh.edof[:, self.ju]]
        valid = (fi >= 0) & (fj >= 0)
        rows = np.minimum(fi, fj)
        cols = np.maximum(fi, fj)
        key = np.where(valid, rows * self.nfree + cols, -1).ravel()
        ok = key >= 0
        uniq, inv = np.unique(key[ok], return_inverse=True)
        self.nnz = int(uniq.size)
        self.slot = np.full(key.size, self.nnz, dtype=np.int64)  # invalid entries go to a dummy slot
        self.slot[ok] = inv
        r = uniq // self.nfree
        self.indices = (uniq % self.nfree).astype(np.int32)
        self.indptr = np.searchsorted(r, np.arange(self.nfree + 1)).astype(np.int32)

    def assemble(self, elem_vals: np.ndarray) -> sp.csr_matrix:
        """elem_vals: (nele, 300) upper-triangle entries of each scaled element matrix."""
        data = np.bincount(self.slot, weights=elem_vals.ravel(), minlength=self.nnz + 1)[: self.nnz]
        K = sp.csr_matrix((data, self.indices, self.indptr), shape=(self.nfree, self.nfree), copy=False)
        K.has_sorted_indices = True
        return K


class SPDSolver:
    """Solve K u = f for symmetric positive definite K given as upper-triangular CSR.

    Uses MKL PARDISO through pypardiso when it is installed, otherwise
    SciPy's sparse direct solver.
    """

    def __init__(self, backend: str = "auto"):
        self.backend = backend
        self._pardiso = None
        self._analysed = None  # (indptr, indices) of the pattern PARDISO has analysed
        if backend in ("auto", "pardiso"):
            try:
                import pypardiso

                self._pardiso = pypardiso.PyPardisoSolver(mtype=2)
                self.backend = "pardiso"
            except ImportError:
                if backend == "pardiso":
                    raise
                self.backend = "scipy"

    def solve(self, K_upper: sp.csr_matrix, f: np.ndarray) -> np.ndarray:
        if self._pardiso is not None:
            p = self._pardiso
            same = (
                self._analysed is not None
                and np.array_equal(self._analysed[0], K_upper.indptr)
                and np.array_equal(self._analysed[1], K_upper.indices)
            )
            if not same:
                # Symbolic analysis (reordering) once per sparsity pattern; topology
                # optimisation only changes the values, so later calls skip it.
                p._check_A(K_upper)
                p.set_phase(11)
                p._call_pardiso(K_upper, f)
                self._analysed = (K_upper.indptr.copy(), K_upper.indices.copy())
            p.set_phase(23)  # numerical factorisation + solve
            return np.asarray(p._call_pardiso(K_upper, f)).ravel()
        K = K_upper + sp.triu(K_upper, k=1).T
        return spla.spsolve(K.tocsc(), f)

    def free(self) -> None:
        if self._pardiso is not None:
            self._pardiso.set_phase(-1)
            self._pardiso._call_pardiso(sp.eye(1, format="csr"), np.zeros(1))
            self._analysed = None
