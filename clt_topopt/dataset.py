"""Generate one dataset case: random load case -> several diverse optimised CLT designs.

Each case is saved as cases/case_XXXXX.npz with
    load_mask      (nely, nelx)                 float32  load multiplier on the top face
    support_mask   (nely, nelx)                 uint8    support patches on the bottom face
    support_points (n, 2)                       float32  support centres, m
    solid_sed      (nelz, nely, nelx)           float32  strain energy density of the solid slab, J/m^3
    designs        (V, nelz, nely, nelx)        uint8    binary designs, exact equal volume
    densities      (V, nelz, nely, nelx)        float16  final SIMP densities
    compliance     (V,)                         float64  FE compliance of each binary design, J
    compliance_continuous (V,)                  float64  compliance of the final SIMP densities, J
    distance       (V,)                         float32  min fraction of differing design voxels to earlier variants
    distinct       (V,)                         bool     distance >= min_distance (variant 0 always True)
    valid          (V,)                         bool     one piece carries the whole load surface and does not tip
    supports_used  (V,)                         int16    support patches the design stands on
"""
from __future__ import annotations

import os
import time
from dataclasses import replace

import numpy as np

from .problem import SlabDomain
from .sampling import SamplingConfig, random_load_case
from .simp import SIMPSettings, TopOptProblem, diverse_designs


def case_path(out_dir: str, index: int) -> str:
    return os.path.join(out_dir, "cases", f"case_{index:05d}.npz")


def generate_case(job: dict) -> dict:
    """job keys: index, seed, out_dir, domain, simp, sampling, variants, diversity_weight,
    init_noise, min_distance, rmin_range (optional), preview (bool), element."""
    t0 = time.perf_counter()
    index = job["index"]
    rng = np.random.default_rng([job["seed"], index])
    domain = SlabDomain.from_dict(job["domain"])
    cfg = SamplingConfig(**job["sampling"])
    case = random_load_case(domain, rng, cfg)
    base = SIMPSettings(**job["simp"])
    if job.get("rmin_range"):
        lo, hi = job["rmin_range"]
        base = replace(base, rmin=float(rng.uniform(lo, hi)))
    problem = TopOptProblem(domain, case, element=job.get("element", "h8i"))
    sed = problem.solid_energy_field()
    results, dist, distinct = diverse_designs(
        problem,
        job["variants"],
        base,
        diversity_weight=job["diversity_weight"],
        init_noise=job["init_noise"],
        min_distance=job["min_distance"],
        rng=rng,
    )
    problem.solver.free()

    path = case_path(job["out_dir"], index)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path[:-4] + ".tmp.npz"
    np.savez_compressed(
        tmp,
        load_mask=case.load_mask.astype(np.float32),
        support_mask=case.support_mask.astype(np.uint8),
        support_points=np.asarray(case.support_points, dtype=np.float32),
        solid_sed=sed.astype(np.float32),
        designs=np.stack([r.design for r in results]).astype(np.uint8),
        densities=np.stack([r.density for r in results]).astype(np.float16),
        compliance=np.array([r.compliance_binary for r in results]),
        compliance_continuous=np.array([r.compliance for r in results]),
        distance=np.array(dist, dtype=np.float32),
        distinct=np.array(distinct),
        valid=np.array([r.valid for r in results]),
        supports_used=np.array([r.supports_used for r in results], dtype=np.int16),
        rmin=np.float32(base.rmin),
    )
    os.replace(tmp, path)

    if job.get("preview"):
        from .export import save_preview

        c0 = results[0].compliance_binary
        ns = len(case.support_points)
        titles = [
            f"v{v} C={r.compliance_binary / c0:.3f}xC0 d={d:.2f} sup {r.supports_used}/{ns}"
            f"{'' if ok else ' dup'}{'' if r.valid else ' INVALID'}"
            for v, (r, d, ok) in enumerate(zip(results, dist, distinct))
        ]
        os.makedirs(os.path.join(job["out_dir"], "previews"), exist_ok=True)
        save_preview(os.path.join(job["out_dir"], "previews", f"case_{index:05d}.png"), [r.design for r in results], domain, case, titles)

    return dict(
        index=index,
        n_supports=len(case.support_points),
        load_fraction=float(np.mean(case.load_mask > 0)),
        rmin=base.rmin,
        compliance=[r.compliance_binary for r in results],
        distance=[float(d) for d in dist],
        distinct=[bool(x) for x in distinct],
        valid=[bool(r.valid) for r in results],
        supports_used=[int(r.supports_used) for r in results],
        grayness=[r.grayness for r in results],
        iterations=[r.iterations for r in results],
        seconds=time.perf_counter() - t0,
    )
