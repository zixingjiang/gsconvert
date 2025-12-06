"""
gsconvert - A general 3D format converter with support for Gaussian Splatting formats.

This package provides a unified CLI for converting between various 3D formats,
including Gaussian Splatting PLY and NuRec USDZ.
"""

from .gaussians import GaussianSplattingData
from .nurec_parser import get_nurec_info, load_nurec_usdz
from .nurec_writer import (
    create_nurec_data,
    create_nurec_state_dict,
    create_nurec_usda_layers,
    write_nurec_usdz,
)
from .ply_parser import get_ply_info, parse_ply_file
from .ply_writer import write_gs_ply

__version__ = "0.1.0"

__all__ = [
    # Data models
    "GaussianSplattingData",
    # PLY operations
    "parse_ply_file",
    "get_ply_info",
    "write_gs_ply",
    # NuRec operations
    "load_nurec_usdz",
    "get_nurec_info",
    "write_nurec_usdz",
    "create_nurec_data",
    "create_nurec_state_dict",
    "create_nurec_usda_layers",
]
