"""
Command-line interface for gsconvert.
"""

import argparse
import sys
from pathlib import Path

from . import (
    GaussianSplattingData,
    get_nurec_info,
    get_ply_info,
    load_nurec_usdz,
    parse_ply_file,
    write_gs_ply,
    write_nurec_usdz,
)


def create_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the CLI."""
    parser = argparse.ArgumentParser(
        description="Convert between 3DGS PLY and NVIDIA NuRec USDZ formats",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Supported conversions:
    3DGS PLY <-> NVIDIA NuRec USDZ

Examples:
    # Convert PLY to USDZ (auto-generates example.usdz)
    %(prog)s example.ply

    # Convert USDZ to PLY (auto-generates example.ply)  
    %(prog)s example.usdz

    # Specify output file with -o
    %(prog)s example.ply -o output.usdz

    # Convert USDZ to textual PLY format
    %(prog)s example.usdz -o output.ply -t

    # Show file info
    %(prog)s example.ply -i
        """,
    )

    parser.add_argument(
        "input",
        type=Path,
        help="input file",
    )

    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="output file (auto-generated if not specified)",
    )

    parser.add_argument(
        "-t",
        "--textual",
        action="store_true",
        help="write PLY output in ASCII textual format, only applies to USDZ->PLY conversion",
    )

    parser.add_argument(
        "--info",
        "-i",
        action="store_true",
        help="show input file info and exit",
    )

    parser.add_argument(
        "--prim-name",
        "-p",
        type=str,
        default="Gaussians",
        help="USD prim name for USDZ output (default: Gaussians), only applies to PLY->USDZ conversion",
    )

    return parser


def generate_output_filename(input_path: Path, target_format: str) -> Path:
    """Generate output filename by replacing extension with target format."""
    stem = input_path.stem
    return input_path.with_name(f"{stem}.{target_format}")


def infer_format(path: Path) -> str:
    """Infer format from file extension."""
    ext = path.suffix.lower()
    if ext == ".ply":
        return "ply"
    elif ext == ".usdz":
        return "usdz"
    else:
        raise ValueError(f"Unsupported file extension: {ext}")


def show_file_info(path: Path) -> int:
    """Display information about a file."""
    fmt = infer_format(path)
    if fmt == "ply":
        info = get_ply_info(path)
        print(f"PLY File: {info['path']}")
        print(f"Format: {info['format']}")
        print(f"Vertex Count: {info['vertex_count']:,}")
        print(f"Properties ({info['property_count']}): {', '.join(info['properties'])}")
    elif fmt == "usdz":
        gs = load_nurec_usdz(path)
        print(f"NuRec USDZ: {path}")
        print(f"Gaussians: {gs.num_gaussians:,}")
        print(f"SH Degree: {gs.sh_degree}")
        print(
            f"Position range: {gs.positions.min(axis=0)} to {gs.positions.max(axis=0)}"
        )
    return 0


def format_file_size(size_bytes: int) -> str:
    """Format file size in human-readable format."""
    if size_bytes == 0:
        return "0 B"

    for unit in ["B", "KB", "MB", "GB"]:
        if size_bytes < 1024.0:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.1f} TB"


def convert_file(
    input_path: Path,
    output_path: Path,
    prim_name: str = "Gaussians",
    text: bool = False,
) -> int:
    """Convert between formats."""
    # Get input file size
    input_size = input_path.stat().st_size

    input_fmt = infer_format(input_path)
    output_fmt = infer_format(output_path)

    if input_fmt == output_fmt:
        print(f"Input and output formats are the same: {input_fmt}")
        return 1

    if input_fmt == "ply" and output_fmt == "usdz":
        print(f"Converting PLY to NuRec USDZ: {input_path} -> {output_path}")
        if text:
            print(
                "Warning: -t/--text flag is for USDZ->PLY conversion only and is ignored"
            )
        print(f"USDZ prim name: {prim_name}")
        gs_data = parse_ply_file(input_path)
        write_nurec_usdz(gs_data, output_path, prim_name=prim_name)
    elif input_fmt == "usdz" and output_fmt == "ply":
        print(f"Converting NuRec USDZ to PLY: {input_path} -> {output_path}")
        if prim_name != "Gaussians":
            print(
                "Warning: --prim-name/-p flag is for PLY->USDZ conversion only and is ignored"
            )
        gs_data = load_nurec_usdz(input_path)
        output_type = "textual" if text else "binary"
        print(f"Output type: {output_type}")
        write_gs_ply(gs_data, output_path, text=text)
    else:
        print(f"Unsupported conversion: {input_fmt} -> {output_fmt}")
        return 1

    # Get output file size
    output_size = output_path.stat().st_size

    print(f"Input file size: {format_file_size(input_size)}")
    print(f"Output file size: {format_file_size(output_size)}")
    print("Conversion completed successfully.")
    return 0


def main() -> None:
    """Main entry point."""
    parser = create_parser()
    args = parser.parse_args()

    # Check if input file exists first
    if not args.input.exists():
        print(f"Error: Input file not found: {args.input}")
        sys.exit(1)

    try:
        if args.info:
            sys.exit(show_file_info(args.input))

        # Determine input format
        input_fmt = infer_format(args.input)

        # Determine target format
        if args.output:
            # Infer from output file extension
            target_fmt = infer_format(args.output)
        else:
            # Auto-determine target format (opposite of input)
            target_fmt = "usdz" if input_fmt == "ply" else "ply"

        # Generate output filename if not provided
        if not args.output:
            args.output = generate_output_filename(args.input, target_fmt)
            print(f"Output file not specified, using: {args.output}")

        sys.exit(convert_file(args.input, args.output, args.prim_name, args.textual))
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"Unexpected error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
