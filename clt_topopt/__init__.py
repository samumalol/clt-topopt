"""Topology optimisation of cross-laminated timber (CLT) slabs, as a training-data generator."""
from .material import TimberMaterial, isotropic_stiffness, rotate_stiffness_z
from .problem import LoadCase, SlabDomain, rect_mask, support_mask_from_points
from .simp import SIMPResult, SIMPSettings, TopOptProblem, design_distance, diverse_designs

__all__ = [
    "TimberMaterial",
    "isotropic_stiffness",
    "rotate_stiffness_z",
    "LoadCase",
    "SlabDomain",
    "rect_mask",
    "support_mask_from_points",
    "SIMPResult",
    "SIMPSettings",
    "TopOptProblem",
    "design_distance",
    "diverse_designs",
]
