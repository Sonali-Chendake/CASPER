"""Geometric synthetic sample generation strategies (M1-M4) for CASPER."""

from .m1_euclidean.generator import generate_m1_euclidean
from .m2_cosine.generator import generate_m2_cosine
from .m3_perpendicular.generator import generate_m3_perpendicular
from .m4_cosine_perpendicular.generator import generate_m4_cosine_perpendicular

__all__ = [
    "generate_m1_euclidean",
    "generate_m2_cosine",
    "generate_m3_perpendicular",
    "generate_m4_cosine_perpendicular",
]
