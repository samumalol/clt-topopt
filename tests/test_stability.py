"""Slabs must not need columns that pull them down."""
import numpy as np

from clt_topopt import LoadCase, SIMPSettings, SlabDomain, TopOptProblem, rect_mask, support_mask_from_points
from clt_topopt.problem import tipping_margin
from clt_topopt.sampling import SamplingConfig, random_load_case


def test_tipping_margin_matches_hand_calculation():
    d = SlabDomain()
    sup, _ = support_mask_from_points(d, [(1, 0.5), (5, 0.5), (5, 2.5), (1, 2.5)])
    centred = LoadCase(rect_mask(d, 0, 0, 6, 3), sup)
    assert np.isclose(tipping_margin(d, centred), 1.0)  # resultant (3, 1.5), nearest hull edge y = 0.5
    left = LoadCase(rect_mask(d, 0, 0, 1, 3), sup)
    assert np.isclose(tipping_margin(d, left), -0.5)  # resultant (0.5, 1.5), hull starts at x = 1
    assert tipping_margin(d, centred, used=[True, True, False, False]) == -np.inf


def test_sampler_never_returns_a_tipping_case():
    d, cfg = SlabDomain(), SamplingConfig()
    margins, loaded, n = [], [], []
    for i in range(400):
        c = random_load_case(d, np.random.default_rng([0, i]), cfg)
        margins.append(tipping_margin(d, c))
        loaded.append(np.mean(c.load_mask > 0))
        n.append(len(c.support_points))
    print(f"\nsampler: min margin {min(margins):.2f} m, loaded share {min(loaded):.2f}-{max(loaded):.2f}, supports {np.bincount(n)[3:]}")
    assert min(margins) >= cfg.min_tipping_margin
    assert min(loaded) < 0.2 and max(loaded) == 1.0
    assert all(np.bincount(n)[3:7] > 0)


def test_tipping_design_is_not_valid():
    d = SlabDomain(length=1.2, width=0.6, nelx=12, nely=6, layup=(0, 90, 0))
    sup, _ = support_mask_from_points(d, [(0.7, 0.1), (1.1, 0.1), (0.9, 0.5)])
    r = TopOptProblem(d, LoadCase(rect_mask(d, 0, 0, 0.5, 0.6), sup)).optimize(SIMPSettings(volfrac=0.6, rmin=1.5, max_iter=20))
    assert r.postprocess["loads_connected"] and not r.valid
