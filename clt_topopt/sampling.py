"""Random load cases (load surface + support points) for dataset generation."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from .problem import LoadCase, SlabDomain, rect_mask, support_mask_from_points, tipping_margin


@dataclass
class SamplingConfig:
    n_supports: tuple[int, int] = (3, 6)  # inclusive range
    support_size: float = 0.2  # m, side of a square column head
    min_support_spacing: float = 1.0  # m
    min_hull_fraction: float = 0.10  # convex hull of supports / plan area (avoids near-collinear supports)
    min_tipping_margin: float = 0.2  # m, load resultant at least this far inside the hull of the supports
    p_full: float = 0.15  # probability the whole top is loaded
    p_two_rects: float = 0.35  # probability of two load rectangles (else one)
    rect_min_fraction: float = 0.3  # min rectangle side as a fraction of the slab side
    pressure: float = 5.0e3  # Pa
    support_type: str = "pin"

    def to_dict(self) -> dict:
        return asdict(self)


def _random_rect(domain: SlabDomain, rng, fmin: float):
    w = rng.uniform(fmin, 1.0) * domain.length
    h = rng.uniform(fmin, 1.0) * domain.width
    x0 = rng.uniform(0, domain.length - w)
    y0 = rng.uniform(0, domain.width - h)
    return rect_mask(domain, x0, y0, x0 + w, y0 + h)


def random_load_case(domain: SlabDomain, rng: np.random.Generator, cfg: SamplingConfig | None = None) -> LoadCase:
    cfg = cfg or SamplingConfig()
    u = rng.random()
    if u < cfg.p_full:
        load = np.ones((domain.nely, domain.nelx), dtype=bool)
    elif u < cfg.p_full + cfg.p_two_rects:
        load = _random_rect(domain, rng, cfg.rect_min_fraction) | _random_rect(domain, rng, cfg.rect_min_fraction)
    else:
        load = _random_rect(domain, rng, cfg.rect_min_fraction)

    half = cfg.support_size / 2
    for _ in range(5000):
        n = int(rng.integers(cfg.n_supports[0], cfg.n_supports[1] + 1))
        pts = np.column_stack(
            [rng.uniform(half, domain.length - half, n), rng.uniform(half, domain.width - half, n)]
        )
        d = np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1)) + np.eye(n) * 1e9
        if d.min() < cfg.min_support_spacing:
            continue
        try:
            area = ConvexHull(pts).volume if n >= 3 else 0.0
        except QhullError:
            area = 0.0
        if area < cfg.min_hull_fraction * domain.length * domain.width:
            continue
        mask, snapped = support_mask_from_points(domain, pts, cfg.support_size)
        case = LoadCase(load.astype(float), mask, cfg.pressure, cfg.support_type, [tuple(p) for p in snapped])
        if cfg.support_type != "fixed" and tipping_margin(domain, case) < cfg.min_tipping_margin:
            continue
        return case
    raise RuntimeError("could not place supports; relax min_support_spacing, min_hull_fraction or min_tipping_margin")
