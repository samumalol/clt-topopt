"""Generate a training set: random load cases -> several diverse optimised CLT slab designs each.

    .venv\\Scripts\\python scripts\\generate_dataset.py --out data\\run1 --cases 2000 --variants 4 --workers 16

Writes
    <out>/config.json            everything needed to reproduce the run
    <out>/cases/case_XXXXX.npz   one file per load case (see clt_topopt/dataset.py)
    <out>/index.jsonl            one summary line per finished case
    <out>/previews/*.png         layer previews of the first --previews cases
Re-running with the same --out skips cases that already exist, so an interrupted run can be resumed.
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", type=int, default=100)
    ap.add_argument("--start", type=int, default=0, help="first case index")
    ap.add_argument("--variants", type=int, default=4)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 4))
    ap.add_argument("--threads", type=int, default=4, help="MKL threads per worker")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--previews", type=int, default=20)
    # domain
    ap.add_argument("--length", type=float, default=6.0)
    ap.add_argument("--width", type=float, default=3.0)
    ap.add_argument("--nelx", type=int, default=60)
    ap.add_argument("--nely", type=int, default=30)
    ap.add_argument("--layup", default="0,90,0,90,0", help="grain angles bottom->top")
    ap.add_argument("--layer-thickness", type=float, default=0.04)
    ap.add_argument("--elems-per-layer", type=int, default=1)
    # optimisation
    ap.add_argument("--volfrac", type=float, default=0.5)
    ap.add_argument("--rmin", type=float, default=3.0)
    ap.add_argument("--rmin-range", default=None, help="e.g. 2.5,3.5: random filter radius per case")
    ap.add_argument("--max-iter", type=int, default=200)
    ap.add_argument("--diversity-weight", type=float, default=1.0)
    ap.add_argument("--diversity-scale", type=float, default=0.05)
    ap.add_argument("--init-noise", type=float, default=0.15)
    ap.add_argument("--min-distance", type=float, default=0.03)
    # load cases
    ap.add_argument("--supports", default="3,6", help="min,max number of supports")
    ap.add_argument("--support-size", type=float, default=0.2)
    ap.add_argument("--support-spacing", type=float, default=1.0)
    ap.add_argument("--pressure", type=float, default=5.0e3)
    return ap.parse_args()


def main():
    a = parse()
    # MKL reads this when PARDISO first runs; spawned workers inherit it.
    os.environ["MKL_NUM_THREADS"] = str(a.threads)
    os.environ["OMP_NUM_THREADS"] = str(a.threads)
    sys.path.insert(0, ROOT)
    from concurrent.futures import ProcessPoolExecutor, as_completed

    from clt_topopt.dataset import case_path, generate_case
    from clt_topopt.problem import SlabDomain
    from clt_topopt.sampling import SamplingConfig
    from clt_topopt.simp import SIMPSettings

    domain = SlabDomain(
        length=a.length, width=a.width, nelx=a.nelx, nely=a.nely,
        layup=tuple(float(v) for v in a.layup.split(",")),
        layer_thickness=a.layer_thickness, elems_per_layer=a.elems_per_layer,
    )
    simp = SIMPSettings(volfrac=a.volfrac, rmin=a.rmin, max_iter=a.max_iter, diversity_scale=a.diversity_scale)
    smin, smax = (int(v) for v in a.supports.split(","))
    sampling = SamplingConfig(
        n_supports=(smin, smax), support_size=a.support_size,
        min_support_spacing=a.support_spacing, pressure=a.pressure,
    )
    rmin_range = [float(v) for v in a.rmin_range.split(",")] if a.rmin_range else None
    config = dict(
        domain=domain.to_dict(), simp=simp.to_dict(), sampling=sampling.to_dict(), variants=a.variants,
        diversity_weight=a.diversity_weight, init_noise=a.init_noise, min_distance=a.min_distance,
        rmin_range=rmin_range, seed=a.seed, element="h8i",
    )
    config = json.loads(json.dumps(config))  # tuples -> lists, so it compares equal to the saved copy
    os.makedirs(a.out, exist_ok=True)
    cfg_path = os.path.join(a.out, "config.json")
    if os.path.exists(cfg_path):
        old = json.load(open(cfg_path))
        if old != config:
            sys.exit(f"{cfg_path} exists with different settings; use a new --out folder")
    else:
        json.dump(config, open(cfg_path, "w"), indent=2)

    todo = [i for i in range(a.start, a.start + a.cases) if not os.path.exists(case_path(a.out, i))]
    print(f"{len(todo)} cases to run ({a.cases - len(todo)} already done), {a.workers} workers x {a.threads} threads")
    jobs = [dict(config, index=i, out_dir=a.out, preview=i < a.start + a.previews) for i in todo]
    t0 = time.perf_counter()
    done = 0
    with open(os.path.join(a.out, "index.jsonl"), "a") as index, ProcessPoolExecutor(a.workers) as pool:
        futures = {pool.submit(generate_case, j): j["index"] for j in jobs}
        for fut in as_completed(futures):
            i = futures[fut]
            try:
                summary = fut.result()
            except Exception as exc:  # keep going; the case can be re-run later
                print(f"case {i} failed: {exc!r}")
                continue
            index.write(json.dumps(summary) + "\n")
            index.flush()
            done += 1
            el = time.perf_counter() - t0
            rate = done / el * 3600
            print(
                f"[{done}/{len(jobs)}] case {i}: {summary['n_supports']} supports, "
                f"C/C0 {['%.3f' % (c / summary['compliance'][0]) for c in summary['compliance']]}, "
                f"distinct {sum(summary['distinct'])}/{len(summary['distinct'])}, valid {sum(summary['valid'])}, "
                f"supports used {summary['supports_used']}, "
                f"{summary['seconds']:.0f}s  | {rate:.0f} cases/h, ETA {(len(jobs) - done) / max(rate, 1e-9):.1f} h",
                flush=True,
            )


if __name__ == "__main__":
    main()
