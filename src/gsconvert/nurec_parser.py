"""
NuRec USDZ parser for 3D Gaussian Splatting data.
"""

import gzip
import zipfile
from pathlib import Path

import msgpack
import numpy as np

from .gaussians import GaussianSplattingData


# Key mappings for NuRec state_dict
_KEY_MAP = {
    "positions": ".gaussians_nodes.gaussians.positions",
    "rotations": ".gaussians_nodes.gaussians.rotations",
    "scales": ".gaussians_nodes.gaussians.scales",
    "densities": ".gaussians_nodes.gaussians.densities",
    "features_albedo": ".gaussians_nodes.gaussians.features_albedo",
    "features_specular": ".gaussians_nodes.gaussians.features_specular",
}

_SHAPE_KEY_MAP = {k: v + ".shape" for k, v in _KEY_MAP.items()}


def load_nurec_usdz(path: str | Path) -> GaussianSplattingData:
    """Load GaussianSplattingData from NuRec USDZ file.

    Args:
        path: Path to the NuRec USDZ file.

    Returns:
        GaussianSplattingData containing the loaded Gaussian data.

    Raises:
        ValueError: If no .nurec file is found in the USDZ archive.
    """
    path = Path(path)

    # Extract .nurec file
    nurec_data = None
    with zipfile.ZipFile(path, "r") as zf:
        for name in zf.namelist():
            if name.endswith(".nurec"):
                nurec_data = zf.read(name)
                break

    if nurec_data is None:
        raise ValueError(f"No .nurec file found in {path}")

    # Decompress and unpack
    decompressed = gzip.decompress(nurec_data)
    data = msgpack.unpackb(decompressed, raw=False)

    # Navigate to state_dict
    if "nre_data" in data:
        state_dict = data["nre_data"].get("state_dict", {})
    else:
        state_dict = data

    # Extract arrays
    arrays = {}
    for name, key in _KEY_MAP.items():
        if key in state_dict:
            value = state_dict[key]
            shape = tuple(state_dict.get(_SHAPE_KEY_MAP[name], []))

            if isinstance(value, bytes):
                arr = np.frombuffer(value, dtype=np.float16).astype(np.float32)
                if shape:
                    arr = arr.reshape(shape)
                arrays[name] = arr

    # Build GaussianSplattingData
    n = len(arrays["positions"])

    # Handle sh_rest from features_specular
    sh_rest = None
    if "features_specular" in arrays and arrays["features_specular"].size > 0:
        specular = arrays["features_specular"]
        if len(specular.shape) == 2 and specular.shape[1] > 0:
            n_rest = specular.shape[1] // 3
            if n_rest > 0:
                sh_rest = specular[:, : n_rest * 3].reshape(n, n_rest, 3)

    return GaussianSplattingData(
        positions=arrays["positions"],
        rotations=arrays["rotations"],
        scales=arrays["scales"],
        opacities=arrays["densities"].flatten(),
        sh_dc=arrays["features_albedo"],
        sh_rest=sh_rest,
    )


def get_nurec_info(path: str | Path) -> dict:
    """Get information about a NuRec USDZ file.

    Args:
        path: Path to the NuRec USDZ file.

    Returns:
        Dictionary containing file info with keys:
        - path: File path as string
        - num_gaussians: Number of Gaussians
        - sh_degree: Spherical harmonics degree
        - position_min: Minimum position values
        - position_max: Maximum position values
    """
    path = Path(path)
    gs = load_nurec_usdz(path)

    return {
        "path": str(path),
        "num_gaussians": gs.num_gaussians,
        "sh_degree": gs.sh_degree,
        "position_min": gs.positions.min(axis=0).tolist(),
        "position_max": gs.positions.max(axis=0).tolist(),
    }
