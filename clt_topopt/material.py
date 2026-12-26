"""Orthotropic timber material for cross-laminated timber (CLT) layers.

Voigt order used everywhere in this package: xx, yy, zz, yz, xz, xy, with
engineering shear strains (gamma = 2 * epsilon).

Material axes of a lamella:
    L  grain direction (in the slab plane)
    T  across the grain, in the slab plane
    R  through the slab thickness
A layer with angle 0 has L along global x; angle 90 has L along global y.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

_VOIGT_PAIRS = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


def _voigt_to_tensor(C: np.ndarray) -> np.ndarray:
    T = np.zeros((3, 3, 3, 3))
    for I, (i, j) in enumerate(_VOIGT_PAIRS):
        for J, (k, l) in enumerate(_VOIGT_PAIRS):
            v = C[I, J]
            T[i, j, k, l] = T[j, i, k, l] = T[i, j, l, k] = T[j, i, l, k] = v
    return T


def _tensor_to_voigt(T: np.ndarray) -> np.ndarray:
    C = np.zeros((6, 6))
    for I, (i, j) in enumerate(_VOIGT_PAIRS):
        for J, (k, l) in enumerate(_VOIGT_PAIRS):
            C[I, J] = T[i, j, k, l]
    return C


def rotate_stiffness_z(C: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate a 6x6 stiffness matrix about the global z axis.

    The material axis that was along x ends up at `angle_deg` from x.
    """
    t = np.deg2rad(angle_deg)
    c, s = np.cos(t), np.sin(t)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    T = np.einsum("ia,jb,kc,ld,abcd->ijkl", R, R, R, R, _voigt_to_tensor(C))
    Cr = _tensor_to_voigt(T)
    Cr[np.abs(Cr) < 1e-12 * np.abs(Cr).max()] = 0.0
    return 0.5 * (Cr + Cr.T)


def isotropic_stiffness(E: float, nu: float) -> np.ndarray:
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    C = np.zeros((6, 6))
    C[:3, :3] = lam
    C[np.arange(3), np.arange(3)] = lam + 2 * mu
    C[np.arange(3, 6), np.arange(3, 6)] = mu
    return C


@dataclass(frozen=True)
class TimberMaterial:
    """Orthotropic softwood lamella (SI units: Pa, kg/m^3).

    Defaults are C24 spruce mean values (EN 338): E_0 = 11 GPa,
    E_90 = 0.37 GPa, G = 0.69 GPa. The rolling shear modulus G_TR = 50 MPa
    is the usual value for CLT cross layers. Poisson ratios are typical
    spruce values.
    """

    E_L: float = 11.0e9
    E_T: float = 0.37e9
    E_R: float = 0.37e9
    G_LT: float = 0.69e9
    G_LR: float = 0.69e9
    G_TR: float = 0.05e9  # rolling shear
    nu_LT: float = 0.42
    nu_LR: float = 0.37
    nu_TR: float = 0.47
    density: float = 420.0

    def compliance_local(self) -> np.ndarray:
        """6x6 compliance in material axes (1=L along x, 2=T along y, 3=R along z)."""
        S = np.zeros((6, 6))
        S[0, 0] = 1 / self.E_L
        S[1, 1] = 1 / self.E_T
        S[2, 2] = 1 / self.E_R
        S[0, 1] = S[1, 0] = -self.nu_LT / self.E_L
        S[0, 2] = S[2, 0] = -self.nu_LR / self.E_L
        S[1, 2] = S[2, 1] = -self.nu_TR / self.E_T
        S[3, 3] = 1 / self.G_TR  # yz: T-R plane (rolling shear)
        S[4, 4] = 1 / self.G_LR  # xz: L-R plane
        S[5, 5] = 1 / self.G_LT  # xy: L-T plane
        return S

    def stiffness(self, angle_deg: float = 0.0) -> np.ndarray:
        """6x6 stiffness in global axes for a layer whose grain is at `angle_deg` from x."""
        C = np.linalg.inv(self.compliance_local())
        C = 0.5 * (C + C.T)
        if angle_deg % 360 == 0:
            return C
        return rotate_stiffness_z(C, angle_deg)

    def to_dict(self) -> dict:
        return asdict(self)
