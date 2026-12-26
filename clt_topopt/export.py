"""Exports: OBJ meshes for Rhino and PNG previews of the lamella layers."""
from __future__ import annotations

import os

import numpy as np

from .problem import LoadCase, SlabDomain

WOOD_0 = (0.85, 0.66, 0.42)  # grain along x
WOOD_90 = (0.62, 0.40, 0.22)  # grain along y


def _boundary_quads(occ: np.ndarray):
    """Outward-oriented boundary quads of a voxel set, as (n, 4, 3) node coordinates (i, j, k)."""
    P = np.pad(occ.astype(bool), 1)
    quads = []
    for axis in range(3):  # array axes: 0 = z, 1 = y, 2 = x
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[axis] = slice(0, -1)
        hi[axis] = slice(1, None)
        A, B = P[tuple(lo)], P[tuple(hi)]
        for sign, faces in ((+1, A & ~B), (-1, B & ~A)):
            kk, jj, ii = np.nonzero(faces)
            # convert padded face index to node coordinates of the face plane / lower corner
            if axis == 0:
                k, j0, i0 = kk, jj - 1, ii - 1
                c = [(i0, j0, k), (i0 + 1, j0, k), (i0 + 1, j0 + 1, k), (i0, j0 + 1, k)]
            elif axis == 1:
                j, k0, i0 = jj, kk - 1, ii - 1
                c = [(i0, j, k0), (i0, j, k0 + 1), (i0 + 1, j, k0 + 1), (i0 + 1, j, k0)]
            else:
                i, k0, j0 = ii, kk - 1, jj - 1
                c = [(i, j0, k0), (i, j0 + 1, k0), (i, j0 + 1, k0 + 1), (i, j0, k0 + 1)]
            q = np.stack([np.stack(p, axis=-1) for p in c], axis=1)  # (n, 4, 3)
            if sign < 0:
                q = q[:, ::-1]
            quads.append(q)
    return np.concatenate(quads) if quads else np.zeros((0, 4, 3), int)


def save_obj(path: str, design: np.ndarray, domain: SlabDomain, case: LoadCase | None = None, scale: float = 1.0):
    """Write the design as one closed mesh per lamella (OBJ + MTL), for Rhino.

    scale multiplies all coordinates (1 = metres, 1000 = millimetres).
    Objects: layer_00_0deg ... (bottom up), plus load_surface and supports when `case` is given.
    """
    design = np.asarray(design, dtype=bool).reshape(domain.shape)
    base, _ = os.path.splitext(path)
    mtl_name = os.path.basename(base) + ".mtl"
    d = np.array([domain.dx, domain.dy, domain.dz]) * scale
    lines = [f"# CLT slab design, units: {'m' if scale == 1 else 'mm' if scale == 1000 else f'm x {scale}'}", f"mtllib {mtl_name}"]
    vcount = 0
    epl = domain.elems_per_layer

    def add_object(name, quads_ijk, material, origin=(0.0, 0.0, 0.0), spacing=d):
        nonlocal vcount
        if len(quads_ijk) == 0:
            return
        flat = quads_ijk.reshape(-1, 3)
        uniq, inv = np.unique(flat, axis=0, return_inverse=True)
        xyz = uniq * spacing + np.asarray(origin)
        lines.append(f"o {name}")
        lines.append(f"usemtl {material}")
        lines.extend(f"v {x:.6g} {y:.6g} {z:.6g}" for x, y, z in xyz)
        faces = inv.reshape(-1, 4) + 1 + vcount
        lines.extend(f"f {a} {b} {c} {e}" for a, b, c, e in faces)
        vcount += len(uniq)

    for L, angle in enumerate(domain.layup):
        occ = design[L * epl : (L + 1) * epl]
        q = _boundary_quads(occ)
        q[..., 2] += L * epl
        mat = "grain_0" if angle % 180 == 0 else "grain_90"
        add_object(f"layer_{L:02d}_{int(angle)}deg", q, mat)

    if case is not None:
        top = np.asarray(case.load_mask > 0)[None]
        q = _boundary_quads(top)
        q = q[(q[..., 2] == 1).all(axis=1)]  # top faces only
        add_object("load_surface", q, "load", origin=(0, 0, domain.thickness * scale - d[2] + 0.002 * scale))
        sup = np.repeat(np.asarray(case.support_mask)[None], 1, axis=0)
        col_h = 0.3 * scale
        add_object("supports", _boundary_quads(sup), "support", origin=(0, 0, -col_h), spacing=np.array([d[0], d[1], col_h]))

    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(os.path.join(os.path.dirname(path) or ".", mtl_name), "w") as fh:
        for name, rgb in (("grain_0", WOOD_0), ("grain_90", WOOD_90), ("load", (0.85, 0.2, 0.2)), ("support", (0.3, 0.3, 0.3))):
            fh.write(f"newmtl {name}\nKd {rgb[0]:.3f} {rgb[1]:.3f} {rgb[2]:.3f}\nd {0.5 if name == 'load' else 1.0}\n\n")


def save_preview(path: str, designs, domain: SlabDomain, case: LoadCase, titles=None, dpi: int = 110):
    """PNG grid: one column per design; top row = timber depth map, then every lamella from the top down."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    designs = [np.asarray(d, dtype=bool).reshape(domain.shape) for d in designs]
    nv, nl, epl = len(designs), domain.nlayers, domain.elems_per_layer
    aspect = domain.width / domain.length
    fig, axes = plt.subplots(nl + 1, nv, figsize=(3.2 * nv, (nl + 1) * 3.2 * aspect + 0.6), squeeze=False)
    ext = (0, domain.length, 0, domain.width)
    for v, des in enumerate(designs):
        depth = des.sum(axis=0) * domain.dz
        ax = axes[0, v]
        ax.imshow(depth, origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=domain.thickness, interpolation="nearest")
        ax.set_title(titles[v] if titles else f"design {v}", fontsize=9)
        for r, L in enumerate(range(nl - 1, -1, -1), start=1):
            angle = domain.layup[L]
            color = WOOD_0 if angle % 180 == 0 else WOOD_90
            occ = des[L * epl : (L + 1) * epl].any(axis=0)
            ax = axes[r, v]
            ax.imshow(occ, origin="lower", extent=ext, cmap=ListedColormap([(1, 1, 1), color]), vmin=0, vmax=1, interpolation="nearest")
            if L == nl - 1:
                ax.contour(
                    (case.load_mask > 0).astype(float), levels=[0.5], colors="red", linewidths=1.0,
                    extent=ext, origin="lower",
                )
            if L == 0:
                ax.contourf(
                    case.support_mask.astype(float), levels=[0.5, 1.5], colors="black",
                    extent=ext, origin="lower",
                )
            if v == 0:
                ax.set_ylabel(f"L{L} {int(angle)}°", fontsize=8)
    axes[0, 0].set_ylabel("depth", fontsize=8)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def _draw_view(ax, design, domain, elev=-16.0, azim=-62.0):
    """Shaded orthographic view on a flat axis; elev < 0 looks up from below, so the openings show."""
    from matplotlib.collections import PolyCollection

    e, a = np.radians(elev), np.radians(azim)
    eye = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    right = np.array([-np.sin(a), np.cos(a), 0.0])
    up = np.cross(eye, right)
    q = _boundary_quads(design)
    n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 1])
    seen = n @ eye > 0
    q, n = q[seen], n[seen]
    layer = np.floor((q[..., 2].mean(1) - 0.5 * n[:, 2]) / domain.elems_per_layer).astype(int)
    p = q * np.array([domain.dx, domain.dy, domain.dz])
    order = np.argsort(p.mean(1) @ eye)
    shade = np.where(n[:, 2] != 0, 0.55, np.where(n[:, 1] != 0, 1.0, 0.8))
    wood = np.array([WOOD_0 if g % 180 == 0 else WOOD_90 for g in domain.layup])[layer]
    ax.add_collection(PolyCollection(np.stack([p @ right, p @ up], -1)[order], facecolors=(wood * shade[:, None])[order], edgecolors="face", linewidths=0.2))
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.axis("off")


def save_views(path: str, designs, domain: SlabDomain, case: LoadCase, first: int = 1, cols: int = 5, dpi: int = 100):
    """PNG contact sheet for tall designs: view from below, and the lengthwise section through a
    column that shows the most openings."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from scipy import ndimage

    rows = -(-len(designs) // cols)
    fig, axes = plt.subplots(2 * rows, cols, figsize=(3.6 * cols, 3.2 * rows), squeeze=False, height_ratios=[2, 1] * rows)
    for ax in axes.ravel():
        ax.axis("off")
    at_columns = np.flatnonzero(case.support_mask.any(axis=1))

    def holes(sec):
        lab, k = ndimage.label(~np.pad(sec, 1))
        return k - 1

    for i, d in enumerate(designs):
        d = np.asarray(d, dtype=bool).reshape(domain.shape)
        ax = axes[2 * (i // cols), i % cols]
        _draw_view(ax, d, domain)
        ax.set_title(str(first + i), fontsize=10, pad=1)
        y = max(at_columns, key=lambda r: holes(d[:, r]))
        ax = axes[2 * (i // cols) + 1, i % cols]
        ax.imshow(d[:, y], origin="lower", extent=(0, domain.length, 0, domain.thickness), cmap=ListedColormap(["#5a72b5", "#33280f"]), vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(f"section at y = {(y + 0.5) * domain.dy:.2f} m", fontsize=7, pad=1)
    fig.tight_layout(pad=0.5)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def save_overview(path: str, designs, domain: SlabDomain, case: LoadCase, cols: int = 10, dpi: int = 130, first: int = 1):
    """PNG contact sheet: timber depth map of every design (darker = more lamellas), numbered from `first`."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(designs)
    rows = -(-n // cols)
    ext = (0, domain.length, 0, domain.width)
    fig, axes = plt.subplots(rows, cols, figsize=(1.7 * cols, (1.7 * domain.width / domain.length + 0.22) * rows), squeeze=False)
    for i, ax in enumerate(axes.ravel()):
        ax.axis("off")
        if i >= n:
            continue
        depth = np.asarray(designs[i]).reshape(domain.shape).sum(axis=0) * domain.dz
        ax.imshow(depth, origin="lower", extent=ext, cmap="YlOrBr", vmin=0, vmax=domain.thickness, interpolation="nearest")
        for x, y in case.support_points:
            ax.plot(x, y, "s", color="black", ms=2.5)
        ax.set_title(str(first + i), fontsize=7, pad=2)
    fig.tight_layout(pad=0.4)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
