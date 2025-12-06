"""
PLY file parser for 3D Gaussian Splatting data.
"""

import struct
from pathlib import Path
from typing import BinaryIO

import numpy as np

from .gaussians import GaussianSplattingData


# PLY property type to struct format mapping
PLY_TYPE_MAP = {
    "float": "f",
    "float32": "f",
    "double": "d",
    "float64": "d",
    "int": "i",
    "int32": "i",
    "uint": "I",
    "uint32": "I",
    "short": "h",
    "int16": "h",
    "ushort": "H",
    "uint16": "H",
    "char": "b",
    "int8": "b",
    "uchar": "B",
    "uint8": "B",
}


def parse_ply_header(f: BinaryIO) -> tuple[str, int, list[tuple[str, str]]]:
    """Parse PLY header and return format, vertex count, and properties.

    Args:
        f: Binary file handle positioned at the start of the PLY file.

    Returns:
        Tuple of (format_type, vertex_count, properties) where properties
        is a list of (name, type) tuples.

    Raises:
        ValueError: If the file is not a valid PLY file or format is missing.
    """
    # Read magic number
    magic = f.readline().decode("ascii").strip()
    if magic != "ply":
        raise ValueError(f"Not a PLY file: {magic}")

    format_type = None
    vertex_count = 0
    properties: list[tuple[str, str]] = []
    in_vertex_element = False

    while True:
        line = f.readline().decode("ascii").strip()
        if line == "end_header":
            break

        parts = line.split()
        if not parts:
            continue

        if parts[0] == "format":
            format_type = parts[1]
        elif parts[0] == "element" and parts[1] == "vertex":
            vertex_count = int(parts[2])
            in_vertex_element = True
        elif parts[0] == "element":
            in_vertex_element = False
        elif parts[0] == "property" and in_vertex_element:
            prop_type = parts[1]
            prop_name = parts[2]
            properties.append((prop_name, prop_type))

    if format_type is None:
        raise ValueError("PLY format not specified")

    return format_type, vertex_count, properties


def parse_ply_file(path: str | Path) -> GaussianSplattingData:
    """Parse a 3DGS PLY file and return GaussianSplattingData.

    Args:
        path: Path to the PLY file.

    Returns:
        GaussianSplattingData containing the parsed Gaussian data.

    Raises:
        ValueError: If the file format is unsupported or data is invalid.
    """
    path = Path(path)

    with open(path, "rb") as f:
        format_type, vertex_count, properties = parse_ply_header(f)

        if format_type not in ("binary_little_endian", "binary_big_endian", "ascii"):
            raise ValueError(f"Unsupported PLY format: {format_type}")

        # Build property map
        prop_names = [p[0] for p in properties]
        prop_types = [p[1] for p in properties]

        if format_type == "ascii":
            # Read ASCII vertex data
            vertices = []
            for _ in range(vertex_count):
                line = f.readline().decode("ascii").strip()
                if not line:
                    raise ValueError(
                        f"Incomplete PLY data: expected {vertex_count} vertices"
                    )
                values = [float(x) for x in line.split()]
                vertices.append(values)
            vertices = np.array(vertices, dtype=np.float32)
        else:
            # Read binary vertex data
            endian = "<" if format_type == "binary_little_endian" else ">"
            struct_fmt = endian + "".join(PLY_TYPE_MAP.get(t, "f") for t in prop_types)
            vertex_size = struct.calcsize(struct_fmt)

            # Read all vertex data
            data = f.read(vertex_count * vertex_size)
            if len(data) != vertex_count * vertex_size:
                raise ValueError(
                    f"Incomplete PLY data: expected {vertex_count * vertex_size}, got {len(data)}"
                )

            # Unpack all vertices
            vertices = np.array(
                [
                    struct.unpack(
                        struct_fmt, data[i * vertex_size : (i + 1) * vertex_size]
                    )
                    for i in range(vertex_count)
                ],
                dtype=np.float32,
            )

    # Extract properties by name
    def get_props(names: list[str]) -> np.ndarray | None:
        indices = []
        for name in names:
            if name in prop_names:
                indices.append(prop_names.index(name))
            else:
                return None
        return vertices[:, indices]

    # Position
    positions = get_props(["x", "y", "z"])
    if positions is None:
        raise ValueError("PLY missing position properties (x, y, z)")

    # Rotation quaternion
    rotations = get_props(["rot_0", "rot_1", "rot_2", "rot_3"])
    if rotations is None:
        # Default to identity quaternion
        rotations = np.tile([1, 0, 0, 0], (vertex_count, 1)).astype(np.float32)

    # Scales
    scales = get_props(["scale_0", "scale_1", "scale_2"])
    if scales is None:
        # Default to unit scale (log-space = 0)
        scales = np.zeros((vertex_count, 3), dtype=np.float32)

    # Opacity
    opacity = get_props(["opacity"])
    if opacity is None:
        # Default to fully opaque (pre-sigmoid)
        opacities = np.full(vertex_count, 5.0, dtype=np.float32)
    else:
        opacities = opacity.flatten()

    # Spherical harmonics DC
    sh_dc = get_props(["f_dc_0", "f_dc_1", "f_dc_2"])
    if sh_dc is None:
        # Try alternate naming
        sh_dc = get_props(["f_dc_r", "f_dc_g", "f_dc_b"])
    if sh_dc is None:
        # Default to gray
        sh_dc = np.full((vertex_count, 3), 0.5, dtype=np.float32)

    # Higher-order SH
    sh_rest = None
    for degree in [3, 2, 1]:
        n_rest = (degree + 1) ** 2 - 1  # coefficients per channel excluding DC
        rest_names = [f"f_rest_{i}" for i in range(n_rest * 3)]
        sh_rest_flat = get_props(rest_names)
        if sh_rest_flat is not None:
            # Reshape: (N, n_rest * 3) -> (N, n_rest, 3)
            sh_rest = sh_rest_flat.reshape(vertex_count, n_rest, 3)
            break

    return GaussianSplattingData(
        positions=positions,
        rotations=rotations,
        scales=scales,
        opacities=opacities,
        sh_dc=sh_dc,
        sh_rest=sh_rest,
    )


def get_ply_info(path: str | Path) -> dict:
    """Get information about a PLY file without fully parsing it.

    Args:
        path: Path to the PLY file.

    Returns:
        Dictionary containing file info with keys:
        - path: File path as string
        - format: PLY format type
        - vertex_count: Number of vertices
        - properties: List of property names
        - property_count: Number of properties
    """
    path = Path(path)

    with open(path, "rb") as f:
        format_type, vertex_count, properties = parse_ply_header(f)

    return {
        "path": str(path),
        "format": format_type,
        "vertex_count": vertex_count,
        "properties": [p[0] for p in properties],
        "property_count": len(properties),
    }
