"""Every column must end up joined to the load surface, whatever the optimiser prefers."""
import numpy as np
import pytest
from scipy import ndimage

from clt_topopt import LoadCase, SIMPSettings, SlabDomain, TopOptProblem, rect_mask, support_mask_from_points


def far_column_problem(two_loads=False):
    d = SlabDomain(length=4.0, width=2.0, nelx=40, nely=20)
    load = rect_mask(d, 0, 0, 1.0, 2.0)
    if two_loads:
        load = load | rect_mask(d, 1.8, 0, 2.2, 0.5)
    sup, _ = support_mask_from_points(d, [(0.2, 0.2), (0.2, 1.8), (0.9, 1.0), (3.8, 1.8), (3.8, 0.2)])
    return TopOptProblem(d, LoadCase(load, sup)), sup, load


def joined(design, sup, load):
    lab, n = ndimage.label(design)
    return n == 1 and design[0][sup].all() and design[-1][load].all()


@pytest.mark.parametrize("two_loads", [False, True])
def test_far_columns_are_always_connected(two_loads):
    p, sup, load = far_column_problem(two_loads)
    s = dict(volfrac=0.3, rmin=2.0, max_iter=25, beta_every=5)
    r = p.optimize(SIMPSettings(**s))
    assert joined(r.design, sup, load)
    assert r.design.sum() == round(0.3 * p.mesh.nele)
    assert r.postprocess["supports_connected"] and r.postprocess["connection_voxels_added"] > 0
    if not two_loads:  # without the step, the optimiser leaves the far columns out
        assert not p.optimize(SIMPSettings(connect_all=False, **s)).postprocess["supports_connected"]


def test_random_density_still_connects():
    p, sup, load = far_column_problem(True)
    rng = np.random.default_rng(0)
    from clt_topopt.postprocess import binarize_exact, connected_design

    n = round(0.3 * p.mesh.nele)
    for _ in range(30):
        grid = rng.random(p.domain.shape)
        forced = p._forced_connections(binarize_exact(grid, n, p.passive_grid), grid, n)
        design, _ = connected_design(binarize_exact(grid, n, forced), grid, p.support_elems, p.load_elems, n)
        assert joined(design, sup, load) and design.sum() == n
