# gsconvert

gsconvert is a lightweight command-line tool for converting between **3D Gaussian Splats (3DGS) PLY** and **NVIDIA NuRec USDZ** formats.

## Why?

Starting with version 5.0, [NVIDIA Isaac Sim](https://github.com/isaac-sim/IsaacSim) natively supports 3DGS rendering. However, it does not accept the standard PLY format produced by most 3DGS tools. Instead, it requires NVIDIA’s own [NuRec USDZ](https://docs.nvidia.com/nurec/index.html) format, which has the following structure:

```bash
example.usdz
├── defaults.usda    # Entry point, reference gauss.usda
├── gauss.usda       # Volume prim with NuRec attributes
└── example.nurec      # Compressed binary data 
```
To create 3DGS models in NuRec USDZ format, users typically turn to NVIDIA's [3DGRUT](https://github.com/nv-tlabs/3dgrut), which offers features such as:
- Training 3DGS models from scratch and exporting them directly to NuRec USDZ.
- Converting existing PLY files created with other 3DGS tools into the NuRec USDZ format (see [this guide](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/neural-rendering.html#converting-a-3dgs-ply-to-usdz)). 

However, 3DGRUT comes with heavy dependencies including CUDA and PyTorch (and therefore an NVDIA GPU), making it overkill for users who only need simple format conversion.

This is where gsconvert steps in. It provides a lightweight alternative for converting between 3DGS PLY and NuRec USDZ formats. It runs on any standard machine, without requiring CUDA or NVIDIA GPUs.

## Dependencies
- `Python>=3.10`
- `numpy>=1.21`
- `msgpack>=1.0`

## Installation

First, clone the repository:
```bash
git clone https://github.com/zixingjiang/gsconvert.git
cd gsconvert
```

It's recommended to install the command-line tool into an isolated environemnt using [uv](https://github.com/astral-sh/uv). uv will automatically manage all dependencies and you don't need to install them manually.

```bash
uv tool install -e .
```

Alternatively, you can use [pipx](https://pipxproject.github.io/pipx/) to install the tool:

```bash
pipx install -e .
```

### Uninstall
To uninstall the tool, use:

```bash
uv tool uninstall gsconvert
```
or

```bash
pipx uninstall gsconvert
```
and remove the cloned repository from your disk. 

## Usage

After installation, you can use the `gsconvert` command in your terminal.

To convert a PLY file to NuRec USDZ format, simply run:
```bash
# Convert example.ply -> example.usdz
gsconvert example.ply
```
This will produce `example.usdz` in the same directory. 

You can also specify a custom output file using the `-o` option:
```bash
# Convert example.ply -> output.usdz
gsconvert example.ply -o output.usdz
```
Conversion works the same way in reverse. The tool automatically infers the desired output format from the input file extension. No extra flags are required.
```bash
# Convert example.usdz -> example.ply
gsconvert example.usdz

# Convert example.usdz -> output.ply
gsconvert example.usdz -o output.ply
```
For full usage instructions and available options, run:
```bash
gsconvert -h
```

## License
MIT License. See [LICENSE](LICENSE) for details.
