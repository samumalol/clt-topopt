"""One hand-made load case, several diverse designs, exported for Rhino.

    .venv\\Scripts\\python scripts\\run_example.py --variants 4
Outputs go to outputs/example/: preview.png, design_<v>.obj (+ .mtl), result.npz
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from clt_topopt import LoadCase, SIMPSettings, SlabDomain, TopOptProblem, diverse_designs, rect_mask, support_mask_from_points  # noqa: E402
from clt_topopt.export import save_obj, save_preview  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", type=int, default=4)
    ap.add_argument("--nelx", type=int, default=60)
    ap.add_argument("--nely", type=int, default=30)
    ap.add_argument("--volfrac", type=float, default=0.5)
    ap.add_argument("--rmin", type=float, default=3.0)
    ap.add_argument("--diversity-weight", type=float, default=1.0)
    ap.add_argument("--diversity-scale", type=float, default=0.05)
    ap.add_argument("--init-noise", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="outputs/example")
    ap.add_argument("--mm", action="store_true", help="export OBJ in millimetres instead of metres")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()

    domain = SlabDomain(length=6.0, width=3.0, nelx=a.nelx, nely=a.nely)
    load = rect_mask(domain, 0.4, 0.0, 5.2, 3.0)
    supports, pts = support_mask_from_points(domain, [(1.0, 0.6), (4.6, 0.5), (1.6, 2.5), (5.5, 2.3)], size=0.2)
    case = LoadCase(load, supports, pressure=5e3, support_points=pts)

    t0 = time.perf_counter()
    problem = TopOptProblem(domain, case)
    print(f"slab {domain.length} x {domain.width} x {domain.thickness:.2f} m, layup {domain.layup}, "
          f"{problem.mesh.nele} elements, {problem.assembler.nfree} free DOFs, solver {problem.solver.backend}, "
          f"setup {time.perf_counter() - t0:.2f}s")
    base = SIMPSettings(volfrac=a.volfrac, rmin=a.rmin, diversity_scale=a.diversity_scale)
    results, dist, distinct = diverse_designs(
        problem, a.variants, base, diversity_weight=a.diversity_weight, init_noise=a.init_noise,
        rng=np.random.default_rng(a.seed), verbose=True,
    )

    os.makedirs(a.out, exist_ok=True)
    c0 = results[0].compliance_binary
    titles = [f"v{v}  C = {r.compliance_binary / c0:.3f} x C0  d = {d:.2f}" for v, (r, d) in enumerate(zip(results, dist))]
    save_preview(os.path.join(a.out, "preview.png"), [r.design for r in results], domain, case, titles)
    for v, r in enumerate(results):
        save_obj(os.path.join(a.out, f"design_{v}.obj"), r.design, domain, case, scale=1000.0 if a.mm else 1.0)
    np.savez_compressed(
        os.path.join(a.out, "result.npz"),
        designs=np.stack([r.design for r in results]).astype(np.uint8),
        densities=np.stack([r.density for r in results]).astype(np.float16),
        compliance=np.array([r.compliance_binary for r in results]),
        load_mask=case.load_mask, support_mask=case.support_mask,
    )
    print("\nvariant  C_binary [J]  vs v0   min dist  distinct  valid  supports  timber m3")
    vol = domain.dx * domain.dy * domain.dz
    for v, (r, d, ok) in enumerate(zip(results, dist, distinct)):
        print(f"{v:7d}  {r.compliance_binary:.4e}  {r.compliance_binary / c0:6.3f}  {d:8.3f}  {str(ok):8s}  {str(r.valid):5s}  "
              f"{r.supports_used}/{len(pts):<6d}  {r.design.sum() * vol:.4f}")
    print(f"total {time.perf_counter() - t0:.1f}s -> {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
