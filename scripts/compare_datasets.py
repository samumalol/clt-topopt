"""Compare dataset folders generated from the same seed (same load cases), e.g. two volume fractions.

Load cases that would tip over (load resultant outside the columns) are left out.

    .venv\\Scripts\\python scripts\\compare_datasets.py data\\smoke data\\smoke_v035
"""
import glob
import json
import os
import sys

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from clt_topopt.problem import LoadCase, SlabDomain, tipping_margin  # noqa: E402


def load(folder):
    out = {}
    for f in sorted(glob.glob(os.path.join(folder, "cases", "case_*.npz"))):
        if f.endswith(".tmp.npz"):
            continue
        with np.load(f) as z:
            out[int(os.path.basename(f)[5:10])] = {k: z[k] for k in z.files}
    return out


def stats(folder, cases, ids):
    cfg = json.load(open(os.path.join(folder, "config.json")))
    rows = [json.loads(line) for line in open(os.path.join(folder, "index.jsonl"))]
    rows = [r for r in rows if r["index"] in ids]
    layers = len(cfg["domain"]["layup"])
    epl = cfg["domain"]["elems_per_layer"]
    ratio, dist, full, thin, holes, gap, used, total = [], [], [], [], [], [], 0, 0
    valid = distinct = n = 0
    for i in ids:
        z = cases[i]
        ratio += list(z["compliance"][1:] / z["compliance"][0])
        dist += list(z["distance"][1:])
        gap += list(z["compliance"] / z["compliance_continuous"])
        valid += int(z["valid"].sum())
        distinct += int(z["distinct"].sum())
        n += len(z["valid"])
        used += int(z["supports_used"].sum())
        total += len(z["support_points"]) * len(z["valid"])
        loaded = z["load_mask"] > 0
        for d in z["designs"].astype(bool):
            full.append((d.sum(axis=0)[loaded] == layers * epl).mean())
            thin.append((d.sum(axis=0)[loaded] <= epl).mean())
            # through-voids enclosed by timber, counted per lamella below the floor layer
            for L in range(layers - 1):
                occ = d[L * epl : (L + 1) * epl].any(axis=0)
                lab, k = ndimage.label(~occ)
                edge = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
                holes.append(sum(1 for q in range(1, k + 1) if q not in edge))
    its = np.concatenate([r["iterations"] for r in rows])
    return {
        "volume fraction": f"{cfg['simp']['volfrac']:.2f}",
        "designs": n,
        "valid": valid,
        "distinct": distinct,
        "supports used": f"{used}/{total} ({used / total:.0%})",
        "voxels differing, mean / min": f"{np.mean(dist):.3f} / {np.min(dist):.3f}",
        "C / C0, mean / max": f"{np.mean(ratio):.3f} / {np.max(ratio):.3f}",
        "C binary / C continuous, mean / max": f"{np.mean(gap):.3f} / {np.max(gap):.3f}",
        "loaded area at full depth": f"{np.mean(full):.1%}",
        "loaded area with the floor lamella only": f"{np.mean(thin):.1%}",
        "enclosed openings per lamella": f"{np.mean(holes):.2f}",
        "grayness, mean / max": f"{np.mean([g for r in rows for g in r['grayness']]):.3f} / {max(g for r in rows for g in r['grayness']):.3f}",
        "iterations, mean / max": f"{its.mean():.0f} / {its.max()}",
        "runs at the iteration limit": int((its >= cfg["simp"]["max_iter"]).sum()),
    }


def main():
    folders = sys.argv[1:]
    data = [load(f) for f in folders]
    ids = sorted(set.intersection(*(set(d) for d in data)))
    for i in ids:
        for d in data[1:]:
            same = np.array_equal(data[0][i]["load_mask"], d[i]["load_mask"]) and np.array_equal(
                data[0][i]["support_mask"], d[i]["support_mask"]
            )
            if not same:
                sys.exit(f"case {i} has different load cases in these folders; they are not comparable")
    domain = SlabDomain.from_dict(json.load(open(os.path.join(folders[0], "config.json")))["domain"])
    tips = [i for i in ids if tipping_margin(domain, LoadCase(data[0][i]["load_mask"], data[0][i]["support_mask"])) <= 0]
    ids = [i for i in ids if i not in tips]
    print(f"{len(ids)} common sound cases with identical loads and supports; left out because they tip: {tips}")
    if not ids:
        sys.exit("no sound cases to compare")
    cols = [stats(f, d, ids) for f, d in zip(folders, data)]
    for k in cols[0]:
        print(f"{k:42s}" + "".join(f"{str(c[k]):>20s}" for c in cols))
    if len(data) == 2:
        r = np.array([data[1][i]["compliance"][0] / data[0][i]["compliance"][0] for i in ids])
        print(f"\nbest-design compliance, second / first folder: mean {r.mean():.2f}, range {r.min():.2f}-{r.max():.2f}")


if __name__ == "__main__":
    main()
