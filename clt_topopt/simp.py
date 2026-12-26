"""SIMP topology optimisation of a layered orthotropic (CLT) slab.

Minimum compliance under a fixed timber volume, with
* a density filter that works inside each lamella (in-plane radius),
* Heaviside projection with beta continuation, for crisp 0/1 designs,
* an optimality-criteria update whose bisection keeps the physical volume exact,
* an optional diversity term that pushes a run away from designs found
  before, so one load case yields several different local optima.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field, replace

import numpy as np
import scipy.fft as sfft
import scipy.sparse as sp
from scipy import ndimage

from .fe import SPDSolver, UpperAssembler
from .postprocess import STRUCT6, binarize_exact, connected_design, connecting_paths
from .problem import LoadCase, SlabDomain, boundary_conditions, passive_solid, tipping_margin


@dataclass
class SIMPSettings:
    volfrac: float = 0.5  # timber volume / bounding-box volume, passive elements included
    penal: float = 3.0
    rmin: float = 3.0  # in-plane filter radius, in elements (3 x 0.1 m = 0.3 m on the default grid)
    rmin_z: float = 0.0  # through-thickness filter radius in elements (0 = filter within each element layer)
    eta: float = 0.5
    beta_init: float = 1.0
    beta_max: float = 16.0
    beta_every: int = 25  # max iterations between beta doublings
    tol_beta: float = 0.01  # double beta early when the design change drops below this
    tol: float = 0.01  # stop at beta_max once the design change drops below this ...
    tol_obj: float = 1e-3  # ... or once compliance changed less than this (relative) over obj_window iterations
    obj_window: int = 10
    move: float = 0.1
    max_iter: int = 200
    emin: float = 1e-6
    connect_all: bool = True  # join every support to the load surface, even one the optimiser would leave out
    # porosity: penalise neighbourhoods whose average density exceeds local_volume, which
    # breaks solid regions up into bone-like struts and openings (off when weight = 0)
    porosity_weight: float = 0.0
    local_volume: float = 0.6
    local_radius: float = 3.0  # neighbourhood radius in elements, in-plane
    local_radius_z: float = 3.0  # and through the thickness
    # extra load case for supports outside the load surface: the platform is held and those
    # supports push up, so the optimiser itself grows a connection to them (off when weight = 0)
    column_weight: float = 0.0
    # diversity (only used when previous designs are given)
    diversity_weight: float = 0.0
    diversity_scale: float = 0.05
    repel_until_beta: float = 8.0  # repulsion is switched off above this beta, so the run settles
    init_noise: float = 0.0  # std of a smooth random perturbation of the initial densities
    init_noise_radius: float = 6.0  # smoothing radius of that perturbation, in elements
    seed: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SIMPResult:
    density: np.ndarray  # (nelz, nely, nelx) final physical densities
    design: np.ndarray  # (nelz, nely, nelx) bool, exact volume, one connected piece
    compliance: float  # of the continuous design, J
    compliance_binary: float  # of `design`, J
    iterations: int
    grayness: float  # 4 * mean(rho * (1 - rho)) over design elements, 0 = crisp
    valid: bool  # one piece carries the whole load surface and does not tip on the supports it uses
    supports_used: int  # support patches the kept piece stands on (postprocess["n_supports"] in total)
    postprocess: dict
    history: list = field(default_factory=list)
    seconds: float = 0.0
    settings: dict = field(default_factory=dict)


def project(xt: np.ndarray, beta: float, eta: float) -> np.ndarray:
    a, b = np.tanh(beta * eta), np.tanh(beta * (1 - eta))
    return (a + np.tanh(beta * (xt - eta))) / (a + b)


def dproject(xt: np.ndarray, beta: float, eta: float) -> np.ndarray:
    a, b = np.tanh(beta * eta), np.tanh(beta * (1 - eta))
    return beta * (1 - np.tanh(beta * (xt - eta)) ** 2) / (a + b)


def _shift_slices(d: int, n: int):
    return slice(max(0, -d), n - max(0, d)), slice(max(0, d), n - max(0, -d))


def density_filter(shape, rmin: float, rmin_z: float = 0.0):
    """Linear (cone) density filter. rmin in elements in-plane; rmin_z through the thickness."""
    nelz, nely, nelx = shape
    n = nelz * nely * nelx
    idx = np.arange(n).reshape(shape)
    R = max(int(np.ceil(rmin)) - 1, 0)
    Rz = max(int(np.ceil(rmin_z)) - 1, 0) if rmin_z > 0 else 0
    rows, cols, vals = [], [], []
    for dk in range(-Rz, Rz + 1):
        for dj in range(-R, R + 1):
            for di in range(-R, R + 1):
                zterm = (dk * rmin / rmin_z) ** 2 if rmin_z > 0 else 0.0
                w = rmin - np.sqrt(di * di + dj * dj + zterm)
                if w <= 0 or abs(dk) >= nelz or abs(dj) >= nely or abs(di) >= nelx:
                    continue
                (sk0, sk1), (sj0, sj1), (si0, si1) = _shift_slices(dk, nelz), _shift_slices(dj, nely), _shift_slices(di, nelx)
                src = idx[sk0, sj0, si0].ravel()
                dst = idx[sk1, sj1, si1].ravel()
                rows.append(src)
                cols.append(dst)
                vals.append(np.full(src.size, w))
    H = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    Hs = np.asarray(H.sum(axis=1)).ravel()
    return H, Hs


class LocalAverage:
    """Same cone weights as density_filter, applied by FFT: cheap in time and memory for wide radii."""

    def __init__(self, shape, r: float, rz: float):
        R, Rz = max(int(np.ceil(r)) - 1, 0), max(int(np.ceil(rz)) - 1, 0)
        k, j, i = np.meshgrid(*(np.arange(-q, q + 1) for q in (Rz, R, R)), indexing="ij")
        kernel = np.maximum(r - np.sqrt(i**2 + j**2 + (k * r / rz) ** 2), 0.0)
        self.shape = shape
        self.size = [sfft.next_fast_len(n + 2 * q, real=True) for n, q in zip(shape, (Rz, R, R))]
        self.crop = tuple(slice(q, q + n) for n, q in zip(shape, (Rz, R, R)))
        self.kernel = sfft.rfftn(kernel, self.size)
        self.sums = self.weigh(np.ones(int(np.prod(shape))))

    def weigh(self, x):
        """Weighted sum over the neighbourhood of every element (a symmetric operator)."""
        return sfft.irfftn(sfft.rfftn(x.reshape(self.shape), self.size) * self.kernel, self.size)[self.crop].ravel()


class TopOptProblem:
    """One slab + load case, set up once and optimised any number of times."""

    def __init__(
        self,
        domain: SlabDomain,
        case: LoadCase,
        element: str = "h8i",
        passive_load_top: bool = True,
        passive_supports: bool = True,
        solver: str = "auto",
    ):
        self.domain, self.case = domain, case
        self.mesh = domain.mesh()
        self.KE, self.elem_group, self.angles = domain.stiffness_groups(incompatible=(element == "h8i"))
        iu, ju = np.triu_indices(24)
        self.KE_upper = self.KE[:, iu, ju]  # (ngroups, 300)
        self.F, self.fixed = boundary_conditions(domain, self.mesh, case)
        self.assembler = UpperAssembler(self.mesh, self.fixed)
        self.F_free = self.F[self.assembler.free]
        self.passive_grid = passive_solid(domain, case, passive_load_top, passive_supports)
        self.passive = self.passive_grid.ravel()
        self.design_mask = ~self.passive
        self.solver = SPDSolver(solver)
        self._filters: dict = {}
        self._column_case = None
        self._local = None
        epl = domain.elems_per_layer
        self.support_elems = np.zeros(domain.shape, dtype=bool)
        self.support_elems[:epl, case.support_mask] = True
        self.load_elems = np.zeros(domain.shape, dtype=bool)
        self.load_elems[-epl:, case.load_mask > 0] = True

    # ---------------------------------------------------------------- FE
    def solve_fe(self, E: np.ndarray):
        """Displacements and unit element energies u_e^T K0_e u_e for element stiffness factors E."""
        vals = self.KE_upper[self.elem_group] * E[:, None]
        K = self.assembler.assemble(vals)
        u = np.zeros(self.mesh.ndof)
        u[self.assembler.free] = self.solver.solve(K, self.F_free)
        return u, self._energies(u)

    def solve_columns(self, E: np.ndarray):
        """Unit element energies when the platform is held and the outlying supports push up; None if there are none."""
        if self._column_case is None:
            m, case = self.mesh, self.case
            labels, k = ndimage.label(case.support_mask)
            out = [q for q in range(1, k + 1) if not (case.load_mask[labels == q] > 0).any()]
            f = np.zeros(m.ndof)
            corners = ((0, 0), (1, 0), (1, 1), (0, 1))
            for q in out:
                iy, ix = np.nonzero(labels == q)
                nid = np.unique(np.concatenate([m.node_id(ix + a, iy + b, 0) for a, b in corners]))
                f[3 * nid + 2] = 1.0 / nid.size
            iy, ix = np.nonzero(case.load_mask > 0)
            held = np.unique(np.concatenate([m.node_id(ix + a, iy + b, m.nelz) for a, b in corners]))
            fixed = (3 * held[:, None] + np.arange(3)).ravel()
            self._column_case = (UpperAssembler(m, fixed), f, SPDSolver(self.solver.backend)) if out else ()
        if not self._column_case:
            return None
        asm, f, solver = self._column_case
        u = np.zeros(self.mesh.ndof)
        u[asm.free] = solver.solve(asm.assemble(self.KE_upper[self.elem_group] * E[:, None]), f[asm.free])
        return self._energies(u)

    def _energies(self, u):
        ue = u[self.mesh.edof]
        ce = np.empty(self.mesh.nele)
        for g in range(self.KE.shape[0]):
            m = self.elem_group == g
            ce[m] = ((ue[m] @ self.KE[g]) * ue[m]).sum(axis=1)
        return ce

    def compliance(self, density: np.ndarray, penal: float = 3.0, emin: float = 1e-6) -> float:
        rho = np.asarray(density, dtype=float).ravel()
        E = emin + (1 - emin) * rho**penal
        _, ce = self.solve_fe(E)
        return float(E @ ce)

    def solid_energy_field(self) -> np.ndarray:
        """Strain energy density (J/m^3) of the fully solid slab, shape (nelz, nely, nelx).

        A cheap physics channel to condition a generative model on.
        """
        _, ce = self.solve_fe(np.ones(self.mesh.nele))
        return (0.5 * ce / self.mesh.element_volume).reshape(self.domain.shape)

    def filter(self, rmin: float, rmin_z: float = 0.0):
        key = (float(rmin), float(rmin_z))
        if key not in self._filters:
            while len(self._filters) >= 4:  # radii vary from run to run: do not collect them all
                del self._filters[next(iter(self._filters))]
            H, Hs = density_filter(self.domain.shape, rmin, rmin_z)
            self._filters[key] = (H, H.T.tocsr(), Hs)
        return self._filters[key]

    # ---------------------------------------------------------------- optimisation
    def evaluate(self, x, beta, s: SIMPSettings, H, HT, Hs, previous=(), c_ref=1.0, repel=False, col_ref=None):
        """Objective and its gradient w.r.t. the design variables x (all elements)."""
        xt = (H @ x) / Hs
        xp = project(xt, beta, s.eta)
        xp[self.passive] = 1.0
        E = s.emin + (1 - s.emin) * xp**s.penal
        _, ce = self.solve_fe(E)
        c = float(E @ ce)
        g = -(1 - s.emin) * s.penal * xp ** (s.penal - 1) * ce / c_ref
        obj = c / c_ref
        c_col = None
        if s.column_weight > 0:
            ce2 = self.solve_columns(E)
            if ce2 is not None:
                c_col = float(E @ ce2)
                scale = s.column_weight / (col_ref or c_col)
                obj += scale * c_col
                g -= scale * (1 - s.emin) * s.penal * xp ** (s.penal - 1) * ce2
        g_por = None
        if s.porosity_weight > 0:
            key = (self.domain.shape, s.local_radius, s.local_radius_z)
            if self._local is None or self._local[0] != key:
                self._local = (key, LocalAverage(*key))
            local = self._local[1]
            over = np.maximum(local.weigh(xp) / local.sums - s.local_volume, 0.0)
            obj += s.porosity_weight * float(np.mean(over**2))
            g_por = s.porosity_weight * 2.0 / over.size * np.maximum(local.weigh(over / local.sums), 0.0)
            g_por[self.passive] = 0.0
            g += g_por
        min_dist = None
        if previous:
            dm = self.design_mask
            nd = dm.sum()
            dists = []
            for pk in previous:
                diff = (xp - pk) * dm
                d = float(diff @ diff) / nd
                dists.append(d)
                if repel:
                    phi = np.exp(-d / s.diversity_scale)
                    obj += s.diversity_weight * phi
                    g += s.diversity_weight * phi * (-1.0 / s.diversity_scale) * 2.0 * diff / nd
            min_dist = min(dists)
        g[self.passive] = 0.0
        dp = dproject(xt, beta, s.eta)
        grad = HT @ (g * dp / Hs)
        dv = HT @ (self.design_mask * dp / Hs)
        grad_por = None if g_por is None else HT @ (g_por * dp / Hs)
        return dict(obj=obj, c=c, grad=grad, dv=dv, xp=xp, min_dist=min_dist, c_col=c_col, grad_por=grad_por)

    def _physical_volume(self, x, beta, s, H, Hs):
        xp = project((H @ x) / Hs, beta, s.eta)
        return float(xp[self.design_mask].sum()) + float(self.passive.sum())

    def _oc_update(self, x, grad, dv, beta, s, H, Hs, v_target, price=None):
        """`price` (>= 0) is a local cost of timber added to the global volume multiplier.

        The porosity gradient enters here: adding it to the compliance gradient instead
        flips its sign, and the update then oscillates and leaves broken struts.
        """
        dm = self.design_mask
        xd = x[dm]
        neg = np.maximum(-grad[dm], 0.0)
        dvd = np.maximum(dv[dm], 1e-12)
        pr = 0.0 if price is None else price[dm]
        lo = np.maximum(0.0, xd - s.move)
        hi = np.minimum(1.0, xd + s.move)
        base = np.maximum(xd, 1e-3)
        xnew = x.copy()
        l1, l2 = 1e-40, 1e40
        while l2 / l1 > 1 + 1e-10:
            lmid = np.sqrt(l1 * l2)
            xnew[dm] = np.clip(base * np.sqrt(neg / (dvd * lmid + pr)), lo, hi)
            if self._physical_volume(xnew, beta, s, H, Hs) > v_target:
                l1 = lmid
            else:
                l2 = lmid
        return xnew

    def _forced_connections(self, binary, grid, n_solid: int) -> np.ndarray:
        """Passive voxels plus the paths that tie every support and load-surface piece together."""
        terminals = []
        for elems in (self.load_elems, self.support_elems):
            lab, k = ndimage.label(elems, STRUCT6)
            terminals += [lab == q for q in range(1, k + 1)]
        path, wide = connecting_paths(binary | self.passive_grid, grid, terminals)
        forced = self.passive_grid | wide
        return forced if forced.sum() <= n_solid else self.passive_grid | path

    def initial_density(self, s: SIMPSettings, rng: np.random.Generator) -> np.ndarray:
        n = self.mesh.nele
        v_target = s.volfrac * n
        npass = int(self.passive.sum())
        ndes = n - npass
        if npass >= v_target:
            raise ValueError(
                f"passive solid elements ({npass}) already exceed the volume target ({v_target:.0f}); "
                "raise volfrac or shrink the load surface"
            )
        x = np.ones(n)
        x[self.design_mask] = (v_target - npass) / ndes
        if s.init_noise > 0:
            Hn, _, Hsn = self.filter(s.init_noise_radius, 0.0)
            noise = (Hn @ rng.standard_normal(n)) / Hsn
            noise = (noise - noise.mean()) / (noise.std() + 1e-12)
            x[self.design_mask] += s.init_noise * noise[self.design_mask]
            x = np.clip(x, 0.02, 0.98)
            x[self.passive] = 1.0
        return x

    def optimize(
        self,
        settings: SIMPSettings | None = None,
        previous=(),
        c_ref: float | None = None,
        verbose: bool = False,
    ) -> SIMPResult:
        """Run SIMP. `previous`: designs (any shape, nele values) to stay away from."""
        s = settings or SIMPSettings()
        t0 = time.perf_counter()
        rng = np.random.default_rng(s.seed)
        H, HT, Hs = self.filter(s.rmin, s.rmin_z)
        prev = [np.asarray(p, dtype=float).ravel() for p in previous]
        n = self.mesh.nele
        v_target = s.volfrac * n
        x = self.initial_density(s, rng)
        beta = s.beta_init
        if c_ref is None:
            xp0 = project((H @ x) / Hs, beta, s.eta)
            xp0[self.passive] = 1.0
            c_ref = self.compliance(xp0, s.penal, s.emin)

        history = []
        since_beta = 0
        col_ref = None
        it = 0
        for it in range(1, s.max_iter + 1):
            repel = bool(prev) and s.diversity_weight > 0 and beta <= s.repel_until_beta
            ev = self.evaluate(x, beta, s, H, HT, Hs, prev, c_ref, repel, col_ref)
            col_ref = col_ref or ev["c_col"]
            if ev["grad_por"] is None:
                xnew = self._oc_update(x, ev["grad"], ev["dv"], beta, s, H, Hs, v_target)
            else:  # scaled by c / c_ref so the weight means the same early and late in the run
                xnew = self._oc_update(
                    x, ev["grad"] - ev["grad_por"], ev["dv"], beta, s, H, Hs, v_target, ev["grad_por"] * ev["c"] / c_ref
                )
            change = float(np.abs(xnew - x)[self.design_mask].max())
            x = xnew
            history.append(
                dict(it=it, c=ev["c"], obj=ev["obj"], beta=beta, change=change, min_dist=ev["min_dist"], repel=repel)
            )
            if verbose:
                md = "" if ev["min_dist"] is None else f" dist {ev['min_dist']:.3f}"
                print(f"  it {it:3d}  c {ev['c']:.4e}  beta {beta:5.1f}  change {change:.3f}{md}{' R' if repel else ''}")
            since_beta += 1
            if beta < s.beta_max:
                if since_beta >= s.beta_every or change < s.tol_beta:
                    beta = min(2 * beta, s.beta_max)
                    since_beta = 0
            elif change < s.tol:
                break
            elif since_beta > s.obj_window:
                c_old = history[-1 - s.obj_window]["c"]
                if abs(c_old - ev["c"]) < s.tol_obj * ev["c"]:
                    break

        xp = project((H @ x) / Hs, beta, s.eta)
        xp[self.passive] = 1.0
        c_cont = self.compliance(xp, s.penal, s.emin)
        grid = xp.reshape(self.domain.shape)
        n_solid = int(round(v_target))
        binary = binarize_exact(grid, n_solid, self.passive_grid)
        added = 0
        if s.connect_all:
            forced = self._forced_connections(binary, grid, n_solid)
            added = int((forced & ~binary).sum())
            binary = binarize_exact(grid, n_solid, forced)
        design, info = connected_design(binary, grid, self.support_elems, self.load_elems, n_solid)
        c_bin = self.compliance(design.astype(float), s.penal, s.emin)
        if self.case.support_type == "fixed":
            stable = info["supports_used"] >= 1
        else:
            stable = info["supports_used"] >= 1 and tipping_margin(self.domain, self.case, info["supports_used_mask"]) > 0
        info["stable"] = bool(stable)
        info["connection_voxels_added"] = added
        dm = self.design_mask
        grayness = float(4 * np.mean(xp[dm] * (1 - xp[dm])))
        return SIMPResult(
            density=grid,
            design=design,
            compliance=c_cont,
            compliance_binary=c_bin,
            iterations=it,
            grayness=grayness,
            valid=bool(info["loads_connected"] and stable and (info["supports_connected"] or not s.connect_all)),
            supports_used=int(info["supports_used"]),
            postprocess=info,
            history=history,
            seconds=time.perf_counter() - t0,
            settings=s.to_dict(),
        )


def design_distance(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Fraction of (design) voxels where two binary designs differ."""
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    if mask is None:
        return float(np.mean(a != b))
    return float(np.mean((a != b)[mask]))


def diverse_designs(
    problem: TopOptProblem,
    n_variants: int,
    base: SIMPSettings | None = None,
    diversity_weight: float = 1.0,
    init_noise: float = 0.15,
    min_distance: float = 0.03,
    rng: np.random.Generator | None = None,
    verbose: bool = False,
):
    """Several different optimised designs for one load case.

    Variant 0 is the plain SIMP optimum. Every later variant starts from a
    smooth random perturbation and is repelled from all earlier designs
    until beta passes `repel_until_beta`, then settles freely into its own
    local optimum. A variant closer than `min_distance` (fraction of design
    voxels) to an earlier one is marked as not distinct.
    """
    base = base or SIMPSettings()
    rng = rng or np.random.default_rng()
    results, distances, distinct = [], [], []
    for v in range(n_variants):
        seed = int(rng.integers(2**31 - 1))
        if v == 0:
            s = replace(base, seed=seed)
            r = problem.optimize(s, verbose=verbose)
        else:
            s = replace(base, seed=seed, diversity_weight=diversity_weight, init_noise=init_noise)
            kept = [res.design for res, ok in zip(results, distinct) if ok]
            r = problem.optimize(s, previous=kept, c_ref=results[0].compliance, verbose=verbose)
        dm = problem.design_mask.reshape(problem.domain.shape)
        d = min((design_distance(r.design, q.design, dm) for q in results), default=1.0)
        results.append(r)
        distances.append(d)
        distinct.append(v == 0 or d >= min_distance)
        if verbose:
            print(
                f"variant {v}: C_bin {r.compliance_binary:.4e}  dist {d:.3f}  "
                f"gray {r.grayness:.3f}  valid {r.valid}  {r.iterations} it  {r.seconds:.1f}s"
            )
    return results, distances, distinct
