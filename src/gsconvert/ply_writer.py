"""
PLY file writer for 3D Gaussian Splatting data.
"""

import struct
from pathlib import Path

import numpy as np

from .gaussians import GaussianSplattingData


def write_gs_ply(
    gs: GaussianSplattingData,
    output_path: str | Path,
    text: bool = False,
) -> Path:
    """Write GaussianSplattingData to standard 3DGS PLY format.

    Args:
        gs: GaussianSplattingData to write.
        output_path: Path for the output PLY file.
        text: If True, write in ASCII format; if False, write in binary format.

    Returns:
        Path to the created file.
    """
    output_path = Path(output_path)
    n = gs.num_gaussians

    # Determine number of higher-order SH coefficients from data
    sh_degree = gs.sh_degree
    n_higher = (sh_degree + 1) ** 2 - 1

    # Build header
    format_type = "ascii" if text else "binary_little_endian"
    header = f"""ply
format {format_type} 1.0
element vertex {n}
property float f_dc_0
property float f_dc_1
property float f_dc_2
"""
    for i in range(n_higher * 3):
        header += f"property float f_rest_{i}\n"

    header += """property float opacity
property float rot_0
property float rot_1
property float rot_2
property float rot_3
property float scale_0
property float scale_1
property float scale_2
property float x
property float y
property float z
end_header
"""

    # Prepare sh_rest data
    if gs.sh_rest is not None and n_higher > 0:
        available = gs.sh_rest.shape[1] if len(gs.sh_rest.shape) > 1 else 0
        if available >= n_higher:
            sh_rest_flat = gs.sh_rest[:, :n_higher, :].reshape(n, -1)
        else:
            sh_rest_flat = np.zeros((n, n_higher * 3), dtype=np.float32)
            if available > 0:
                sh_rest_flat[:, : available * 3] = gs.sh_rest[:, :available, :].reshape(
                    n, -1
                )
    else:
        sh_rest_flat = np.zeros((n, n_higher * 3), dtype=np.float32)

    # Write file
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w" if text else "wb") as f:
        f.write(header.encode("ascii") if not text else header)

        for i in range(n):
            if text:
                # Write in ASCII format
                # DC SH
                f.write(" ".join(f"{x:.6f}" for x in gs.sh_dc[i]) + " ")
                # Higher-order SH
                for j in range(n_higher * 3):
                    f.write(f"{sh_rest_flat[i, j]:.6f} ")
                # Opacity
                f.write(f"{gs.opacities[i]:.6f} ")
                # Rotation
                f.write(" ".join(f"{x:.6f}" for x in gs.rotations[i]) + " ")
                # Scales
                f.write(" ".join(f"{x:.6f}" for x in gs.scales[i]) + " ")
                # Position
                f.write(" ".join(f"{x:.6f}" for x in gs.positions[i]) + "\n")
            else:
                # Write in binary format
                # DC SH
                f.write(struct.pack("<fff", *gs.sh_dc[i]))
                # Higher-order SH
                for j in range(n_higher * 3):
                    f.write(struct.pack("<f", sh_rest_flat[i, j]))
                # Opacity
                f.write(struct.pack("<f", gs.opacities[i]))
                # Rotation
                f.write(struct.pack("<ffff", *gs.rotations[i]))
                # Scales
                f.write(struct.pack("<fff", *gs.scales[i]))
                # Position
                f.write(struct.pack("<fff", *gs.positions[i]))

    return output_path
