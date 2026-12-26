"""Turn optimised densities into an exact-volume, single-piece voxel design."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy import ndimage
from scipy.sparse.csgraph import dijkstra

# Face connectivity: two lamella voxels only carry load if they share a face (glue line or edge).
STRUCT6 = ndimage.generate_binary_structure(3, 1)


def binarize_exact(density: np.ndarray, n_solid: int, passive: np.ndarray | None = None) -> np.ndarray:
    """Keep exactly the n_solid voxels with the highest density (passive voxels first)."""
    score = np.asarray(density, dtype=float).ravel().copy()
    if passive is not None:
        score[np.asarray(passive).ravel()] = np.inf
    order = np.argsort(-score, kind="stable")
    out = np.zeros(score.size, dtype=bool)
    out[order[:n_solid]] = True
    return out.reshape(np.shape(density))


def count_openings(design) -> int:
    """Number of through-holes (first Betti number) of a voxel solid joined face to face."""
    d = np.pad(np.asarray(design, dtype=bool), 1)
    euler, cells = 0, {(): d}
    for axes, sign in (((), 1), ((0,), -1), ((1,), -1), ((2,), -1), ((0, 1), 1), ((0, 2), 1), ((1, 2), 1), ((0, 1, 2), -1)):
        if axes:
            a = cells[axes[:-1]]
            cells[axes] = a & np.roll(a, -1, axis=axes[-1])
        euler += sign * int(cells[axes].sum())
    pieces = ndimage.label(d, STRUCT6)[1]
    cavities = ndimage.label(~d, np.ones((3, 3, 3)))[1] - 1
    return pieces + cavities - euler


def connecting_paths(binary, score, terminals):
    """Voxels that must be solid so that all terminals form one face-connected piece: (path, widened path).

    terminals: list of boolean grids (the load surface pieces and every column head).
    Each one is joined to the growing tree by the cheapest voxel path: walking through
    timber that `binary` already has is nearly free, new voxels cost more the lower
    their density. New stretches are widened to three voxels in-plane.
    """
    binary = np.asarray(binary, dtype=bool)
    shape, n = binary.shape, binary.size
    idx = np.arange(n).reshape(shape)
    cost = np.where(binary, 1e-3, 2.0 - np.clip(score, 0, 1)).ravel()
    u, v = [], []
    for ax in range(3):
        a = np.moveaxis(idx, ax, 0)
        u += [a[:-1].ravel(), a[1:].ravel()]
        v += [a[1:].ravel(), a[:-1].ravel()]
    u, v = np.concatenate(u), np.concatenate(v)
    graph = sp.csr_matrix((cost[v], (u, v)), shape=(n, n))

    tree = np.asarray(terminals[0], dtype=bool).copy()
    rest = [np.asarray(t, dtype=bool) for t in terminals[1:]]
    while rest:
        dist, pred, _ = dijkstra(graph, indices=np.flatnonzero(tree), return_predecessors=True, min_only=True)
        ends = [np.flatnonzero(t)[np.argmin(dist[t.ravel()])] for t in rest]
        k = int(np.argmin([dist[e] for e in ends]))
        node = ends[k]
        while node >= 0:
            tree.flat[node] = True
            node = pred[node]
        tree |= rest.pop(k)
    wide = ndimage.binary_dilation(tree & ~binary, np.ones((1, 3, 3), dtype=bool))
    return tree, tree | wide


def connected_design(binary, score, support_elems, load_elems, n_solid: int):
    """Keep the largest face-connected piece standing on a support, then regrow to n_solid voxels.

    Regrowth adds the highest-density voxels touching the kept piece, so the
    timber volume stays exactly n_solid.
    """
    binary = np.asarray(binary, dtype=bool)
    labels, ncomp = ndimage.label(binary, STRUCT6)
    anchor = np.unique(labels[support_elems & binary])
    anchor = anchor[anchor > 0]
    info = dict(n_components=int(ncomp), removed_voxels=0, regrown_voxels=0)
    if anchor.size == 0:
        info.update(supports_connected=False, supports_used=0, supports_used_mask=[], loads_connected=False, n_support_components=0)
        return binary, info
    sizes = ndimage.sum(binary, labels, anchor)
    main = labels == anchor[int(np.argmax(sizes))]
    info["n_support_components"] = int(anchor.size)
    info["removed_voxels"] = int(binary.sum() - main.sum())

    flat_score = np.asarray(score, dtype=float).ravel()
    while main.sum() < n_solid:
        frontier = ndimage.binary_dilation(main, STRUCT6) & ~main
        cand = np.flatnonzero(frontier)
        if cand.size == 0:
            break
        need = int(n_solid - main.sum())
        best = cand[np.argsort(-flat_score[cand], kind="stable")[:need]]
        main.flat[best] = True
        info["regrown_voxels"] += int(best.size)

    # Supports the kept piece stands on. The optimiser may leave a support unused when
    # reaching it costs more timber than it saves in compliance.
    patches, npatch = ndimage.label(support_elems.any(axis=0))
    touched = (main & support_elems).any(axis=0)
    used = [bool(touched[patches == k].any()) for k in range(1, npatch + 1)]
    info["n_supports"] = int(npatch)
    info["supports_used"] = int(sum(used))
    info["supports_used_mask"] = used
    info["supports_connected"] = bool(all(used))
    # the whole load surface (top lamella under the load) must be part of it
    info["loads_connected"] = bool(np.all(main[load_elems]))
    return main, info
