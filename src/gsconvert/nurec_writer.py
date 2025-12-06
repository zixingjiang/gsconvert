"""
NuRec USDZ writer for 3D Gaussian Splatting data.
"""

import gzip
import zipfile
from pathlib import Path

import msgpack
import numpy as np

from .gaussians import GaussianSplattingData


def _to_f16_bytes(arr: np.ndarray) -> bytes:
    """Convert numpy array to float16 bytes."""
    return arr.astype(np.float16).tobytes()


def create_nurec_state_dict(gs: GaussianSplattingData) -> dict:
    """Create NuRec state_dict from GaussianSplattingData.

    Args:
        gs: GaussianSplattingData to convert.

    Returns:
        Dictionary containing the NuRec state_dict structure.
    """
    n = gs.num_gaussians

    # Prepare SH coefficients
    # features_albedo = DC coefficients (N, 3)
    # features_specular = higher-order coefficients (N, (degree+1)^2 - 1, 3) flattened

    sh_degree = gs.sh_degree
    n_higher = (sh_degree + 1) ** 2 - 1 if sh_degree > 0 else 0

    if gs.sh_rest is not None and n_higher > 0:
        # Use available SH coefficients
        available = gs.sh_rest.shape[1]
        if available >= n_higher:
            features_specular = gs.sh_rest[:, :n_higher, :].reshape(n, -1)
        else:
            # Pad with zeros
            features_specular = np.zeros((n, n_higher * 3), dtype=np.float32)
            features_specular[:, : available * 3] = gs.sh_rest[
                :, :available, :
            ].reshape(n, -1)
    else:
        features_specular = np.zeros((n, max(n_higher * 3, 1)), dtype=np.float32)

    state_dict = {
        "._extra_state": {},
        ".gaussians_nodes.gaussians.positions": _to_f16_bytes(gs.positions),
        ".gaussians_nodes.gaussians.positions.shape": list(gs.positions.shape),
        ".gaussians_nodes.gaussians.rotations": _to_f16_bytes(gs.rotations),
        ".gaussians_nodes.gaussians.rotations.shape": list(gs.rotations.shape),
        ".gaussians_nodes.gaussians.scales": _to_f16_bytes(gs.scales),
        ".gaussians_nodes.gaussians.scales.shape": list(gs.scales.shape),
        ".gaussians_nodes.gaussians.densities": _to_f16_bytes(
            gs.opacities.reshape(-1, 1)
        ),
        ".gaussians_nodes.gaussians.densities.shape": [n, 1],
        ".gaussians_nodes.gaussians.extra_signal": b"",
        ".gaussians_nodes.gaussians.extra_signal.shape": [n, 0],
        ".gaussians_nodes.gaussians.features_albedo": _to_f16_bytes(gs.sh_dc),
        ".gaussians_nodes.gaussians.features_albedo.shape": list(gs.sh_dc.shape),
        ".gaussians_nodes.gaussians.features_specular": _to_f16_bytes(
            features_specular
        ),
        ".gaussians_nodes.gaussians.features_specular.shape": list(
            features_specular.shape
        ),
        ".gaussians_nodes.gaussians.n_active_features": np.array(
            [features_specular.shape[1]], dtype=np.float16
        ).tobytes(),
        ".gaussians_nodes.gaussians.n_active_features.shape": [1],
    }

    return state_dict


def create_nurec_data(gs: GaussianSplattingData) -> bytes:
    """Create compressed NuRec data from GaussianSplattingData.

    Args:
        gs: GaussianSplattingData to convert.

    Returns:
        Gzip-compressed msgpack bytes containing the NuRec data.
    """
    state_dict = create_nurec_state_dict(gs)

    nre_data = {
        "nre_data": {
            "version": "0.2.576",
            "model": "nre",
            "config": {
                "layers": [],
                "renderer": {},
                "name": "gaussians",
                "appearance_embedding": None,
                "background": "random",
            },
            "state_dict": state_dict,
        }
    }

    # Pack with msgpack and compress with gzip
    packed = msgpack.packb(nre_data, use_bin_type=True)
    compressed = gzip.compress(packed, compresslevel=9)

    return compressed


def create_nurec_usda_layers(
    prim_name: str = "Gaussians",
    nurec_filename: str = "scene.nurec",
    sh_degree: int = 3,
) -> tuple[str, str]:
    """Create the USDA layer content for NuRec format.

    Args:
        prim_name: Name for the USD prim.
        nurec_filename: Filename for the .nurec data file.
        sh_degree: Spherical harmonics degree (from input data).

    Returns:
        Tuple of (default_usda, gauss_usda) content strings.
    """
    # Entry layer (default.usda)
    default_usda = f"""#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
    upAxis = "Y"
)

def Xform "World"
{{
    def Xform "{prim_name}" (
        references = @./gauss.usda@</{prim_name}>
    )
    {{
        float3 xformOp:scale = (1, 1, 1)
        uniform token[] xformOpOrder = ["xformOp:scale"]
    }}
}}
"""

    # Gaussian layer (gauss.usda)
    gauss_usda = f"""#usda 1.0
(
    defaultPrim = "{prim_name}"
)

def Xform "{prim_name}"
{{
    def Volume "gauss"
    {{
        asset omni:nurec:sourceAsset = @./{nurec_filename}@
        float omni:nurec:exposure = 0
        float omni:nurec:gamma = 2.2
        float omni:nurec:saturation = 1
        int omni:nurec:sh_degree = {sh_degree}
        bool omni:nurec:sphericalHarmonics = true
        rel field:density = </{prim_name}/gauss/density>

        def OpenVDBAsset "density"
        {{
            asset filePath = @./{nurec_filename}@
            token fieldName = "density"
        }}
    }}
}}
"""

    return default_usda, gauss_usda


def write_nurec_usdz(
    gs: GaussianSplattingData,
    output_path: str | Path,
    prim_name: str = "Gaussians",
) -> Path:
    """Write GaussianSplattingData to NuRec USDZ format.

    Args:
        gs: GaussianSplattingData to write.
        output_path: Path for the output USDZ file.
        prim_name: Name for the USD prim.

    Returns:
        Path to the created file.
    """
    output_path = Path(output_path)

    # Use SH degree from data
    sh_degree = gs.sh_degree

    # Create NuRec data
    nurec_data = create_nurec_data(gs)

    # Create USDA layers
    nurec_filename = output_path.stem + ".nurec"
    default_usda, gauss_usda = create_nurec_usda_layers(
        prim_name, nurec_filename, sh_degree
    )

    # Write USDZ (uncompressed ZIP)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("default.usda", default_usda.encode("utf-8"))
        zf.writestr("gauss.usda", gauss_usda.encode("utf-8"))
        zf.writestr(nurec_filename, nurec_data)

    return output_path
