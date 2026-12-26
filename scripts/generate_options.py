"""Many different cross-laminated designs for ONE load case (no machine learning involved).

    .venv\\Scripts\\python scripts\\generate_options.py input.toml
    .venv\\Scripts\\python scripts\\generate_options.py input.toml --height 1.5 --voxel 0.1 --ratio 0.2 --count 100

Every input can be given in the file, on the command line (which wins), or left out.
Every accepted design has exactly the requested timber volume, is one connected piece that
joins EVERY column to the whole load surface, and differs from every other accepted design
by at least --min-difference. Structural soundness is not a condition: deflection is only
reported and strength is not computed.

Designs are saved as they are found. Running the same inputs again continues where it
stopped; a larger --count adds designs to the same folder.

Writes to --out:
    overview_01.png ...   pictures, stiffest first
    options.csv           one row per design
    options.npz           all designs (N, nelz, nely, nelx), same order
    obj/option_001.obj    Rhino meshes, one closed mesh per lamella
    designs.bin/.jsonl    raw results used to continue a run
"""
import argparse
import csv
import json
import os
import sys
import time
import tomllib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULTS = dict(
    length=6.0, width=3.0, height=0.2, voxel=[0.1, 0.1, 0.04], ratio=0.35, count=100, load=None, columns=None,
    column_size=0.2, lamella=None, openings=None, min_difference=0.15, pressure=5e3, seed=0, out="outputs/options",
)
# what defines a result folder: continuing with other values would mix different problems
PROBLEM_KEYS = ("length", "width", "height", "voxel", "ratio", "load", "columns", "column_size", "lamella", "openings", "min_difference", "pressure", "seed")
_P = None  # per-worker TopOptProblem


def parse_points(text):
    return [[float(v) for v in r.split(",")] for r in text.split(";") if r.strip()]


def parse_voxel(text):
    v = [float(x) for x in text.split(",")]
    return v[0] if len(v) == 1 else v


def read_inputs(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", nargs="?", help="TOML file with the inputs, see input.toml")
    ap.add_argument("--length", type=float, help="m")
    ap.add_argument("--width", type=float, help="m")
    ap.add_argument("--height", type=float, help="m")
    ap.add_argument("--voxel", type=parse_voxel, help='voxel edge in m, or "x,y,z"')
    ap.add_argument("--ratio", "--volfrac", type=float, help="timber volume / box volume")
    ap.add_argument("--count", type=int, help="number of designs")
    ap.add_argument("--load", type=parse_points, help='x0,y0,x1,y1; several rectangles separated by ";" (default: whole top)')
    ap.add_argument("--columns", "--supports", type=parse_points, help='x,y separated by ";" (default: four near the corners)')
    ap.add_argument("--column-size", "--support-size", type=float)
    ap.add_argument("--lamella", type=float, help="board thickness in m (default: one voxel layer)")
    ap.add_argument("--openings", action=argparse.BooleanOptionalAction, default=None, help="bone-like openings (default: on from 6 voxels of height)")
    ap.add_argument("--min-difference", type=float, help="share of the movable timber that must sit elsewhere")
    ap.add_argument("--pressure", type=float, help="Pa")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--out")
    ap.add_argument("--max-runs", type=int, default=None, help="give up after this many runs (default 3 x the designs still missing + 10)")
    ap.add_argument("--export", type=int, default=200, help="write OBJ files and pictures for this many designs (stiffest first)")
    ap.add_argument("--workers", type=int, default=None, help="default: from CPU cores and free memory")
    ap.add_argument("--mm", action="store_true", help="OBJ in millimetres instead of metres")
    a = ap.parse_args(argv)
    given = {}
    if a.file:
        with open(a.file, encoding="utf-8-sig") as fh:
            given = tomllib.loads(fh.read())
        unknown = set(given) - set(DEFAULTS)
        if unknown:
            sys.exit(f"{a.file} 里有不认识的输入项：{', '.join(sorted(unknown))}。可用的有：{', '.join(DEFAULTS)}")
    cfg = {k: getattr(a, k) if getattr(a, k) is not None else given.get(k, v) for k, v in DEFAULTS.items()}
    L, W = cfg["length"], cfg["width"]
    cfg["load"] = cfg["load"] or [[0.0, 0.0, L, W]]
    if isinstance(cfg["load"][0], (int, float)):
        cfg["load"] = [cfg["load"]]
    cfg["columns"] = cfg["columns"] or [[x * L, y * W] for x in (0.15, 0.85) for y in (0.15, 0.85)]
    return cfg, a


def build(cfg):
    from clt_topopt import LoadCase, SlabDomain, rect_mask, support_mask_from_points

    d = SlabDomain.from_box(cfg["length"], cfg["width"], cfg["height"], cfg["voxel"], cfg["lamella"])
    load = sum(rect_mask(d, *r).astype(int) for r in cfg["load"]) > 0
    mask, pts = support_mask_from_points(d, cfg["columns"], cfg["column_size"])
    return d, LoadCase(load.astype(float), mask, cfg["pressure"], support_points=pts)


def check_inputs(cfg):
    """Problem objects for valid inputs; exits with an explanation otherwise."""
    from scipy import ndimage

    from clt_topopt.problem import passive_solid

    L, W = cfg["length"], cfg["width"]
    voxel = cfg["voxel"] if isinstance(cfg["voxel"], list) else [cfg["voxel"]] * 3
    if min(L, W, cfg["height"], cfg["column_size"], *voxel) <= 0 or len(voxel) != 3:
        sys.exit("长、宽、高、体素和柱子尺寸都必须大于 0；体素写一个数，或者写三个数 [x, y, z]。")
    if any(v > s / 2 for v, s in zip(voxel[:2], (L, W))) or voxel[2] > cfg["height"]:
        sys.exit(f"体素 {voxel} 相对板 {L} × {W} × {cfg['height']} m 太大。")
    if cfg["lamella"] and cfg["lamella"] < voxel[2] * 0.999:
        sys.exit(f"体素高度 {voxel[2]} m 比板层厚度 {cfg['lamella']} m 还大，请把体素改小。")
    if not 0 < cfg["ratio"] <= 1 or cfg["count"] < 1:
        sys.exit("体积比必须在 0 和 1 之间，输出数量至少是 1。")
    for x, y in cfg["columns"]:
        if not (0 <= x <= L and 0 <= y <= W):
            sys.exit(f"柱子 ({x}, {y}) 在板外面，板的范围是 0–{L} × 0–{W} m。")
    domain, case = build(cfg)
    if not case.load_mask.any():
        sys.exit("受载平台没有落在板上，请检查 load。")
    if ndimage.label(case.support_mask)[1] < len(cfg["columns"]):
        sys.exit(f"有两根柱子在 {domain.dx:.3f} m 的体素下挨在一起了，请把体素改小，或者把柱子移开。")
    fixed = passive_solid(domain, case).mean()
    if cfg["ratio"] < fixed + 0.02:
        sys.exit(f"体积比 {cfg['ratio']:.0%} 太低：平台那一层和柱脚已经占了 {fixed:.1%}。至少填 {fixed + 0.05:.2f}，或者加大高度、把体素高度改小。")
    return domain, case


def free_memory_gb():
    if os.name == "nt":
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [("size", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in ("total", "avail", "tp", "ap", "tv", "av", "ae")]

        st = Status()
        st.size = ctypes.sizeof(st)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        return st.avail / 1e9
    return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1e9


def plan_workers(domain, case, wanted):
    """(workers, threads each, GB each). Factor memory measured: 0.63 GB at 23 040 voxels, growing like n^(4/3)."""
    from scipy import ndimage

    lab, k = ndimage.label(case.support_mask)
    outside = any(not (case.load_mask[lab == q] > 0).any() for q in range(1, k + 1))
    n = domain.nelx * domain.nely * domain.nelz / 23040
    need = 0.25 + (0.65 * n ** (4 / 3) + 0.15 * n) * (2 if outside else 1)
    cpus, free = os.cpu_count() or 4, free_memory_gb()
    fit = int(0.75 * free / need)
    if fit < 1:
        coarser = (need / (0.7 * free)) ** 0.25
        sys.exit(f"{domain.nelx} × {domain.nely} × {domain.nelz} 个体素大约要 {need:.0f} GB 内存，现在只有 {free:.0f} GB 空闲。请把体素边长放大到约 {coarser:.1f} 倍。")
    workers = wanted or max(1, min(cpus // 4, fit))
    return workers, max(1, min(16, cpus // workers)), need


def settings_for(run, cfg, domain, movable, free_share):
    """SIMP settings of one run: run 0 is the plain optimum, the others vary on purpose."""
    import numpy as np

    rng = np.random.default_rng([cfg["seed"], run])
    tall = domain.nelz >= 6 if cfg["openings"] is None else cfg["openings"]
    z = 0.5 * (domain.dx + domain.dy) / domain.dz  # same physical radius upwards as in-plane
    s = dict(volfrac=cfg["ratio"], seed=int(rng.integers(2**31 - 1)), column_weight=0.3)
    if tall:
        rmin, radius = (2.0, 4.5) if run == 0 else (rng.uniform(1.7, 2.6), rng.uniform(3.5, 6.0))
        weight, dense = (60.0, 0.65) if run == 0 else (10 ** rng.uniform(1.5, 2.2), rng.uniform(0.58, 0.72))
        s.update(
            rmin=rmin, rmin_z=rmin * z, porosity_weight=weight, local_volume=min(0.97, max(dense, free_share + 0.2)),
            local_radius=radius, local_radius_z=radius * z, beta_every=7, beta_max=64.0, tol_beta=0.0, tol_obj=0.0, move=0.2, max_iter=57,
        )
    else:
        s.update(rmin=3.0 if run == 0 else rng.uniform(2.3, 4.0), beta_every=12)
    if run > 0:
        s.update(
            init_noise=rng.uniform(0.15, 0.35), init_noise_radius=rng.uniform(4, 11), diversity_weight=rng.uniform(0.5, 2.0),
            diversity_scale=0.05 * min(1.0, free_share / 0.22),
        )
    return {k: v if isinstance(v, int) else float(v) for k, v in s.items()}, rng


def init_worker(cfg):
    global _P
    sys.path.insert(0, ROOT)
    from clt_topopt import TopOptProblem

    _P = TopOptProblem(*build(cfg))


def run_one(task):
    import numpy as np
    from scipy import ndimage

    from clt_topopt import SIMPSettings
    from clt_topopt.postprocess import count_openings

    r = _P.optimize(SIMPSettings(**task["simp"]), previous=task["previous"], c_ref=task["c_ref"])
    u, _ = _P.solve_fe(1e-6 + (1 - 1e-6) * r.design.ravel().astype(float))
    m = _P.mesh
    top = u[2::3].reshape(m.nnz, m.nny, m.nnx)[-1]
    loaded = np.zeros((m.nny, m.nnx), bool)
    for a in (0, 1):
        for b in (0, 1):
            loaded[a : a + m.nely, b : b + m.nelx] |= _P.case.load_mask > 0
    joined = ndimage.label(r.design)[1] == 1 and r.design[_P.support_elems].all() and r.design[_P.load_elems].all()
    return dict(
        run=task["run"], design=r.design, joined=bool(joined), compliance=r.compliance_binary, openings=count_openings(r.design),
        added=r.postprocess["connection_voxels_added"], deflection_mm=float(-top[loaded].min() * 1e3), seconds=r.seconds,
    )


class Store:
    """Accepted designs: appended to disk at once, kept bit-packed in memory."""

    def __init__(self, out, cfg, domain, passive):
        import numpy as np

        self.np, self.shape, self.passive, self.free = np, domain.shape, passive, ~passive
        self.nbytes = (passive.size + 7) // 8
        self.bin, self.log = os.path.join(out, "designs.bin"), os.path.join(out, "designs.jsonl")
        path = os.path.join(out, "config.json")
        problem = {k: cfg[k] for k in PROBLEM_KEYS}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                old = json.load(fh)
            if {k: old.get(k) for k in PROBLEM_KEYS} != problem:
                sys.exit(f"{out} 里已经有另一组输入的结果。请换一个输出文件夹（out），不会覆盖旧的。")
        elif os.path.isdir(out) and os.listdir(out):
            sys.exit(f"{out} 不是空的，也不是这个脚本生成的。请换一个输出文件夹（out）。")
        os.makedirs(out, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(dict(problem, grid=list(domain.shape), voxel_used=[domain.dx, domain.dy, domain.dz]), fh, indent=2)
        self.info, self.bits, self.nearest = [], np.zeros((64, self.nbytes), np.uint8), []
        if os.path.exists(self.log):
            raw = np.fromfile(self.bin, np.uint8)
            with open(self.log, encoding="utf-8") as fh:
                lines = [ln for ln in fh.read().split("\n") if ln.endswith("}")]
            n = min(len(lines), raw.size // self.nbytes)  # an interrupted write leaves a partial last row
            for i in range(n):
                self._remember(json.loads(lines[i]), raw[i * self.nbytes : (i + 1) * self.nbytes])
            with open(self.log, "w", encoding="utf-8") as fh:
                fh.writelines(ln + "\n" for ln in lines[:n])
            raw[: n * self.nbytes].tofile(self.bin)

    def __len__(self):
        return len(self.info)

    def distances(self, packed):
        """Voxels that differ from every stored design."""
        return self.np.bitwise_count(self.bits[: len(self)] ^ packed).sum(axis=1, dtype=int)

    def _remember(self, info, packed):
        d = self.distances(packed)
        for i in self.np.flatnonzero(d < [q[0] for q in self.nearest]) if len(d) else ():
            self.nearest[i] = (int(d[i]), len(self))
        self.nearest.append((int(d.min()), int(d.argmin())) if len(d) else (self.passive.size, 0))
        if len(self) == len(self.bits):
            self.bits = self.np.concatenate([self.bits, self.np.zeros_like(self.bits)])
        self.bits[len(self)] = packed
        self.info.append(info)

    def add(self, r):
        packed = self.np.packbits(r["design"])
        info = {k: v for k, v in r.items() if k != "design"}
        with open(self.bin, "ab") as fh:
            fh.write(packed.tobytes())
        with open(self.log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(info) + "\n")
        self._remember(info, packed)

    def design(self, i):
        return self.np.unpackbits(self.bits[i], count=self.passive.size).reshape(self.shape).astype(bool)


def duration(seconds):
    return f"{seconds:.0f} 秒" if seconds < 90 else f"{seconds / 60:.0f} 分钟" if seconds < 5400 else f"{seconds / 3600:.1f} 小时"


def write_page(job):
    sys.path.insert(0, ROOT)
    from clt_topopt.export import save_obj, save_overview, save_views

    cfg, path, designs, first, objs, scale, tall = job
    domain, case = build(cfg)
    for obj, d in zip(objs, designs):
        save_obj(obj, d, domain, case, scale)
    (save_views if tall else save_overview)(path, designs, domain, case, first=first)


def write_results(store, cfg, domain, a, movable, pool_size):
    import numpy as np
    from concurrent.futures import ProcessPoolExecutor

    out, n = cfg["out"], len(store)
    order = sorted(range(n), key=lambda i: store.info[i]["compliance"])
    rank = {i: k + 1 for k, i in enumerate(order)}
    voxel = domain.dx * domain.dy * domain.dz
    best = store.info[order[0]]["compliance"]
    with open(os.path.join(out, "options.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["option", "openings", "timber_m3", "columns_connected", "voxels_added_to_connect", "nearest_option", "timber_placed_differently", "compliance_J", "vs_stiffest", "max_deflection_mm"])
        for i in order:
            r, (d, j) = store.info[i], store.nearest[i]
            solid = int(np.bitwise_count(store.bits[i]).sum())
            w.writerow([rank[i], r["openings"], f"{solid * voxel:.4f}", len(cfg["columns"]), r["added"], rank[j] if n > 1 else "", f"{d / 2 / movable:.3f}" if n > 1 else "",
                        f"{r['compliance']:.3f}", f"{r['compliance'] / best:.3f}", f"{r['deflection_mm']:.3f}"])
    np.savez_compressed(os.path.join(out, "options.npz"), designs=np.stack([store.design(i) for i in order]).astype(np.uint8),
                        compliance=[store.info[i]["compliance"] for i in order], openings=[store.info[i]["openings"] for i in order])
    os.makedirs(os.path.join(out, "obj"), exist_ok=True)
    tall, digits = domain.nelz >= 6, max(3, len(str(n)))
    per, shown = 20 if tall else 100, order[: a.export]
    jobs = []
    for p in range(0, len(shown), per):
        part = shown[p : p + per]
        names = [os.path.join(out, "obj", f"option_{p + k + 1:0{digits}d}.obj") for k in range(len(part))]
        jobs.append((cfg, os.path.join(out, f"overview_{p // per + 1:02d}.png"), [store.design(i) for i in part], p + 1, names, 1000.0 if a.mm else 1.0, tall))
    with ProcessPoolExecutor(min(pool_size, len(jobs))) as pool:
        list(pool.map(write_page, jobs))
    if n > len(shown):
        print(f"OBJ 和图片只写了前 {len(shown)} 个；要更多，用同样的输入再运行一次，加上 --export {n}")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    sys.path.insert(0, ROOT)
    cfg, a = read_inputs()
    domain, case = check_inputs(cfg)
    workers, threads, need = plan_workers(domain, case, a.workers)
    os.environ["MKL_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["KMP_BLOCKTIME"] = "0"  # idle solver threads give the cores back at once
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

    import numpy as np

    from clt_topopt.problem import passive_solid, tipping_margin

    passive = passive_solid(domain, case)
    n_solid = round(cfg["ratio"] * passive.size)
    movable = n_solid - int(passive.sum())
    free_share = movable / int((~passive).sum())
    store = Store(cfg["out"], cfg, domain, passive)
    print(f"板 {domain.length:g} × {domain.width:g} × {domain.thickness:g} m，体素 {domain.nelx} × {domain.nely} × {domain.nelz} 个（每个 {domain.dx * 1e3:.0f} × {domain.dy * 1e3:.0f} × {domain.dz * 1e3:.0f} mm）")
    print(f"体积比 {n_solid / passive.size:.1%}，{len(cfg['columns'])} 根柱子，要 {cfg['count']} 个方案；同时跑 {workers} 个，每个 {threads} 线程、约 {need:.1f} GB", flush=True)
    if tipping_margin(domain, case) <= 0:
        why = "柱子少于 3 根" if len(cfg["columns"]) < 3 else "载荷中心在柱子围成的范围之外"
        print(f"提示：{why}，只靠柱子托着的话真实的板会翻倒；这里不作为条件，继续生成。")
    if len(store):
        print(f"文件夹里已有 {len(store)} 个，接着做")

    rejected = dict(not_connected=0, too_similar=0)
    todo = cfg["count"] - len(store)
    max_runs = a.max_runs or 3 * max(todo, 0) + 10
    run = max((r["run"] for r in store.info), default=-1) + 1
    t0, started, times = time.perf_counter(), 0, []
    if todo > 0:
        with ProcessPoolExecutor(workers, initializer=init_worker, initargs=(cfg,)) as pool:

            def submit(k):
                simp, rng = settings_for(k, cfg, domain, movable, free_share)
                pick = rng.permutation(len(store))[:8] if k else ()
                c_ref = min((r["compliance"] for r in store.info), default=None)
                return pool.submit(run_one, dict(run=k, simp=simp, previous=[store.design(i) for i in pick], c_ref=c_ref))

            pending = {submit(run)}
            run, started = run + 1, 1
            while pending:
                finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                for r in (f.result() for f in finished):
                    if len(store) >= cfg["count"]:
                        break
                    times.append(r["seconds"])
                    d = store.distances(np.packbits(r["design"]))
                    if not r["joined"]:
                        rejected["not_connected"] += 1
                    elif len(d) and d.min() < cfg["min_difference"] * 2 * movable:
                        rejected["too_similar"] += 1
                    else:
                        store.add(r)
                    now = time.perf_counter()
                    if len(times) == 1:
                        t1, n1, shown = now, len(store), len(store)
                        print(f"第 1 个用了 {duration(times[0])}", flush=True)
                    elif workers < len(times) and len(store) < cfg["count"] and len(store) - shown >= max(1, min(workers, cfg["count"] // 10), cfg["count"] // 50):
                        left = (cfg["count"] - len(store)) * (now - t1) / max(1, len(store) - n1)
                        shown = len(store)
                        print(f"{shown}/{cfg['count']} 个，已用 {duration(now - t0)}，还要大约 {duration(left)}；太相似 {rejected['too_similar']}，没连上 {rejected['not_connected']}", flush=True)
                # never start more runs than designs still missing: the surplus would be thrown away
                while len(pending) < min(workers, cfg["count"] - len(store)) and started < max_runs:
                    pending.add(submit(run))
                    run, started = run + 1, started + 1
    if not len(store):
        sys.exit("没有得到任何方案。")
    print(f"{len(store)} 个方案，跑了 {started} 次，{duration(time.perf_counter() - t0)}；正在写图片和 OBJ……", flush=True)
    write_results(store, cfg, domain, a, movable, max(1, min(8, (os.cpu_count() or 4) // 4)))
    print(f"完成：{os.path.abspath(cfg['out'])}")
    if len(store) < cfg["count"]:
        print(f"只找到 {len(store)} 个足够不同的（目标 {cfg['count']}）。可以调低 min_difference，或者再运行一次继续找。")


if __name__ == "__main__":
    main()
