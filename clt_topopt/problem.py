"""Slab domain, load case and boundary conditions."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError

from .fe import VoxelMesh, hex8_stiffness
from .material import TimberMaterial


@dataclass
class SlabDomain:
    """Rectangular CLT slab: x = length, y = width, z = thickness (bottom to top).

    layup lists the grain angle of every lamella from the bottom up
    (0 = grain along x, 90 = grain along y). Each lamella is
    `elems_per_layer` elements thick.
    """

    length: float = 6.0
    width: float = 3.0
    nelx: int = 60
    nely: int = 30
    layup: tuple[float, ...] = (0.0, 90.0, 0.0, 90.0, 0.0)
    layer_thickness: float = 0.04
    elems_per_layer: int = 1
    material: TimberMaterial = field(default_factory=TimberMaterial)

    def __post_init__(self):
        self.layup = tuple(float(a) for a in self.layup)
        if isinstance(self.material, dict):
            self.material = TimberMaterial(**self.material)

    @classmethod
    def from_box(cls, length, width, height, voxel, lamella=None, **kw) -> "SlabDomain":
        """Cross-laminated box of exactly length x width x height (m).

        voxel: edge length, or (x, y, z) edge lengths. It is stretched slightly where the
        box is not a whole number of voxels. lamella: board thickness, default one voxel
        layer. Grain alternates 0/90 from the bottom up.
        """
        vx, vy, vz = (float(v) for v in (voxel if np.ndim(voxel) else (voxel,) * 3))
        if min(length, width, height, vx, vy, vz) <= 0:
            raise ValueError("box and voxel sizes must be positive")
        nlayers = max(1, round(height / (lamella or vz)))
        t = height / nlayers
        return cls(
            length=length, width=width, nelx=max(1, round(length / vx)), nely=max(1, round(width / vy)),
            layup=tuple(90.0 * (k % 2) for k in range(nlayers)), layer_thickness=t, elems_per_layer=max(1, round(t / vz)), **kw,
        )

    @property
    def nlayers(self) -> int:
        return len(self.layup)

    @property
    def nelz(self) -> int:
        return self.nlayers * self.elems_per_layer

    @property
    def dx(self) -> float:
        return self.length / self.nelx

    @property
    def dy(self) -> float:
        return self.width / self.nely

    @property
    def dz(self) -> float:
        return self.layer_thickness / self.elems_per_layer

    @property
    def thickness(self) -> float:
        return self.layer_thickness * self.nlayers

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.nelz, self.nely, self.nelx)

    def mesh(self) -> VoxelMesh:
        return VoxelMesh(self.nelx, self.nely, self.nelz, self.dx, self.dy, self.dz)

    def element_layer(self) -> np.ndarray:
        """Lamella index (0 = bottom) of every element, flat element order."""
        ez = np.repeat(np.arange(self.nelz), self.nelx * self.nely)
        return ez // self.elems_per_layer

    def stiffness_groups(self, incompatible: bool = True):
        """Element stiffness matrices per distinct layer angle, and the group of every element."""
        angles = sorted(set(self.layup))
        KE = np.stack(
            [hex8_stiffness(self.material.stiffness(a), (self.dx, self.dy, self.dz), incompatible) for a in angles]
        )
        layer_group = np.array([angles.index(a) for a in self.layup])
        return KE, layer_group[self.element_layer()], angles

    def to_dict(self) -> dict:
        d = asdict(self)
        d["layup"] = list(self.layup)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "SlabDomain":
        d = dict(d)
        d["material"] = TimberMaterial(**d.get("material", {}))
        return cls(**d)


@dataclass
class LoadCase:
    """Load surface on the top face and support patches on the bottom face.

    load_mask:    (nely, nelx) float >= 0, multiplier of `pressure` per top-face cell
    support_mask: (nely, nelx) bool, bottom-face cells resting on a support
    support_type: "pin"   -> vertical support on every patch, plus the minimum
                             in-plane restraint (no membrane or arch action)
                  "fixed" -> all displacements fixed on every patch
    """

    load_mask: np.ndarray
    support_mask: np.ndarray
    pressure: float = 5.0e3
    support_type: str = "pin"
    support_points: list = field(default_factory=list)

    def __post_init__(self):
        self.load_mask = np.asarray(self.load_mask, dtype=float)
        self.support_mask = np.asarray(self.support_mask, dtype=bool)


def rect_mask(domain: SlabDomain, x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    """(nely, nelx) bool mask of cells whose centres lie inside [x0, x1] x [y0, y1] (metres)."""
    xc = (np.arange(domain.nelx) + 0.5) * domain.dx
    yc = (np.arange(domain.nely) + 0.5) * domain.dy
    mx = (xc >= min(x0, x1)) & (xc <= max(x0, x1))
    my = (yc >= min(y0, y1)) & (yc <= max(y0, y1))
    return my[:, None] & mx[None, :]


def support_mask_from_points(domain: SlabDomain, points, size: float = 0.2):
    """Square support patches of side `size` (m) centred on the nearest grid node to each point.

    Returns the (nely, nelx) mask and the snapped centre points in metres.
    """
    hx = min(max(1, int(round(size / domain.dx / 2))), max(1, domain.nelx // 2))  # never wider than the slab
    hy = min(max(1, int(round(size / domain.dy / 2))), max(1, domain.nely // 2))
    mask = np.zeros((domain.nely, domain.nelx), dtype=bool)
    snapped = []
    for x, y in points:
        ix = int(np.clip(round(x / domain.dx), hx, domain.nelx - hx))
        iy = int(np.clip(round(y / domain.dy), hy, domain.nely - hy))
        mask[iy - hy : iy + hy, ix - hx : ix + hx] = True
        snapped.append((ix * domain.dx, iy * domain.dy))
    return mask, snapped


def tipping_margin(domain: SlabDomain, case: LoadCase, used=None) -> float:
    """Distance (m) from the load resultant to the edge of the hull of the support centres.

    Positive = inside, so columns that only push can carry the load. Negative = the
    slab would tip over; the FE model does not show this because its supports also
    hold the slab down. -inf when fewer than three non-collinear supports are used.
    `used`: optional bools, one per support patch in ndimage.label order.
    """
    w = case.load_mask
    q = np.array(
        [
            ((np.arange(domain.nelx) + 0.5) * w.sum(axis=0)).sum() * domain.dx,
            ((np.arange(domain.nely) + 0.5) * w.sum(axis=1)).sum() * domain.dy,
        ]
    ) / w.sum()
    labels, n = ndimage.label(case.support_mask)
    ks = [k for k in range(1, n + 1) if used is None or used[k - 1]]
    if len(ks) < 3:
        return -np.inf
    c = np.array(ndimage.center_of_mass(case.support_mask, labels, ks))  # (iy, ix)
    pts = np.column_stack([(c[:, 1] + 0.5) * domain.dx, (c[:, 0] + 0.5) * domain.dy])
    try:
        eq = ConvexHull(pts).equations
    except QhullError:
        return -np.inf
    return float(-(eq[:, :2] @ q + eq[:, 2]).max())


def boundary_conditions(domain: SlabDomain, mesh: VoxelMesh, case: LoadCase):
    """Nodal load vector and fixed DOFs."""
    F = np.zeros(mesh.ndof)
    ys, xs = np.nonzero(case.load_mask)
    w = case.load_mask[ys, xs] * case.pressure * domain.dx * domain.dy / 4.0
    for di, dj in ((0, 0), (1, 0), (1, 1), (0, 1)):
        nid = mesh.node_id(xs + di, ys + dj, mesh.nelz)
        np.add.at(F, 3 * nid + 2, -w)

    sy, sx = np.nonzero(case.support_mask)
    if sy.size == 0:
        raise ValueError("load case has no supports")
    nodes = np.unique(
        np.concatenate([mesh.node_id(sx + di, sy + dj, 0) for di, dj in ((0, 0), (1, 0), (1, 1), (0, 1))])
    )
    fixed = [3 * nodes + 2]

    labels, npatch = ndimage.label(case.support_mask)
    if case.support_type == "fixed" or npatch < 2:
        fixed += [3 * nodes, 3 * nodes + 1]
    else:
        # Statically determinate in-plane restraint: ux, uy at patch A, one component at patch B.
        cents = np.array(ndimage.center_of_mass(case.support_mask, labels, range(1, npatch + 1)))  # (iy, ix) cells
        cents_node = cents + 0.5  # cell centre -> node coordinates
        a = 0
        b = int(np.argmax(np.sum((cents_node - cents_node[a]) ** 2, axis=1)))
        na = mesh.node_id(int(round(cents_node[a, 1])), int(round(cents_node[a, 0])), 0)
        nb = mesh.node_id(int(round(cents_node[b, 1])), int(round(cents_node[b, 0])), 0)
        fixed += [np.array([3 * na, 3 * na + 1])]
        dyx = cents_node[b] - cents_node[a]
        fixed += [np.array([3 * nb + 1 if abs(dyx[1]) >= abs(dyx[0]) else 3 * nb])]
    return F, np.unique(np.concatenate(fixed))


def passive_solid(domain: SlabDomain, case: LoadCase, load_top: bool = True, supports: bool = True) -> np.ndarray:
    """(nelz, nely, nelx) elements forced to be solid.

    load_top: the whole top lamella under the load surface (it is the floor surface)
    supports: the bottom lamella above every support patch
    """
    P = np.zeros(domain.shape, dtype=bool)
    epl = domain.elems_per_layer
    if load_top:
        P[-epl:, case.load_mask > 0] = True
    if supports:
        P[:epl, case.support_mask] = True
    return P
