"""Sensitivity and end-to-end checks of the SIMP optimiser."""
import numpy as np

from clt_topopt import LoadCase, SIMPSettings, SlabDomain, TopOptProblem, rect_mask, support_mask_from_points


def small_problem():
    domain = SlabDomain(length=1.2, width=0.6, nelx=12, nely=6, layup=(0, 90, 0), layer_thickness=0.04)
    load = rect_mask(domain, 0.0, 0.0, 1.2, 0.6)
    sup, _ = support_mask_from_points(domain, [(0.2, 0.1), (1.0, 0.1), (0.6, 0.5)], size=0.2)
    return TopOptProblem(domain, LoadCase(load, sup))


def test_gradient_matches_finite_differences():
    p = small_problem()
    s = SIMPSettings(volfrac=0.6, rmin=1.5, diversity_weight=0.7, diversity_scale=0.5)
    H, HT, Hs = p.filter(s.rmin)
    rng = np.random.default_rng(0)
    x = rng.uniform(0.2, 0.8, p.mesh.nele)
    x[p.passive] = 1.0
    prev = [(rng.random(p.mesh.nele) > 0.5).astype(float)]
    beta = 4.0
    c_ref = p.evaluate(x, beta, s, H, HT, Hs).get("c")

    def obj(xx):
        return p.evaluate(xx, beta, s, H, HT, Hs, prev, c_ref, repel=True)["obj"]

    def vol(xx):
        return p._physical_volume(xx, beta, s, H, Hs)

    ev = p.evaluate(x, beta, s, H, HT, Hs, prev, c_ref, repel=True)
    idx = rng.choice(np.flatnonzero(p.design_mask), 10, replace=False)
    h = 1e-6
    for e in idx:
        xp, xm = x.copy(), x.copy()
        xp[e] += h
        xm[e] -= h
        fd = (obj(xp) - obj(xm)) / (2 * h)
        fdv = (vol(xp) - vol(xm)) / (2 * h)
        assert np.isclose(ev["grad"][e], fd, rtol=1e-4, atol=1e-8 * np.abs(ev["grad"]).max()), (e, ev["grad"][e], fd)
        assert np.isclose(ev["dv"][e], fdv, rtol=1e-5, atol=1e-10), (e, ev["dv"][e], fdv)


def test_gradient_of_porosity_and_column_terms():
    domain = SlabDomain(length=1.2, width=0.6, nelx=12, nely=6, layup=(0, 90, 0, 90), layer_thickness=0.04)
    sup, _ = support_mask_from_points(domain, [(0.2, 0.1), (1.0, 0.1), (0.3, 0.5)], size=0.2)
    p = TopOptProblem(domain, LoadCase(rect_mask(domain, 0, 0, 0.6, 0.6), sup))
    s = SIMPSettings(rmin=1.5, rmin_z=1.5, porosity_weight=20.0, local_volume=0.4, column_weight=0.5)
    H, HT, Hs = p.filter(s.rmin, s.rmin_z)
    rng = np.random.default_rng(1)
    x = np.where(p.passive, 1.0, rng.uniform(0.3, 0.9, p.mesh.nele))
    first = p.evaluate(x, 4.0, s, H, HT, Hs)
    args = dict(c_ref=first["c"], col_ref=first["c_col"])
    ev = p.evaluate(x, 4.0, s, H, HT, Hs, **args)
    for e in rng.choice(np.flatnonzero(p.design_mask), 8, replace=False):
        d = np.zeros_like(x)
        d[e] = 1e-6
        fd = (p.evaluate(x + d, 4.0, s, H, HT, Hs, **args)["obj"] - p.evaluate(x - d, 4.0, s, H, HT, Hs, **args)["obj"]) / 2e-6
        assert np.isclose(ev["grad"][e], fd, rtol=1e-4, atol=1e-7 * np.abs(ev["grad"]).max())


def test_small_optimisation_is_exact_and_connected():
    p = small_problem()
    s = SIMPSettings(volfrac=0.5, rmin=1.5, max_iter=150)
    r = p.optimize(s)
    n_target = round(s.volfrac * p.mesh.nele)
    assert r.design.sum() == n_target
    assert r.valid
    assert r.grayness < 0.1
    uniform = np.full(p.mesh.nele, s.volfrac)
    c_uniform = p.compliance(uniform)
    print(f"\nsmall run: {r.iterations} it, C_bin {r.compliance_binary:.4e} vs uniform grey {c_uniform:.4e}, gray {r.grayness:.3f}")
    assert r.compliance_binary < c_uniform
