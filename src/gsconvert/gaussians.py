"""
Data models for 3D Gaussian Splatting data.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class GaussianSplattingData:
    """Container for 3D Gaussian Splatting data.

    Attributes:
        positions: (N, 3) float32 - xyz coordinates
        rotations: (N, 4) float32 - quaternion (w, x, y, z)
        scales: (N, 3) float32 - log-space scales
        opacities: (N,) float32 - pre-sigmoid opacity
        sh_dc: (N, 3) float32 - DC spherical harmonics
        sh_rest: (N, K, 3) float32 - higher-order SH (optional)
    """

    positions: np.ndarray
    rotations: np.ndarray
    scales: np.ndarray
    opacities: np.ndarray
    sh_dc: np.ndarray
    sh_rest: np.ndarray | None

    @property
    def num_gaussians(self) -> int:
        """Return the number of Gaussians in the data."""
        return len(self.positions)

    @property
    def sh_degree(self) -> int:
        """Return the spherical harmonics degree.

        The degree is determined by the number of higher-order SH coefficients:
        - Degree 0: DC only (1 coefficient per channel)
        - Degree 1: 3 additional coefficients per channel
        - Degree 2: 8 additional coefficients per channel
        - Degree 3: 15 additional coefficients per channel
        """
        if self.sh_rest is None or self.sh_rest.size == 0:
            return 0
        n_rest = self.sh_rest.shape[1] if len(self.sh_rest.shape) > 1 else 0
        if n_rest >= 15:
            return 3
        elif n_rest >= 8:
            return 2
        elif n_rest >= 3:
            return 1
        return 0

    def __repr__(self) -> str:
        return (
            f"GaussianSplattingData("
            f"num_gaussians={self.num_gaussians}, "
            f"sh_degree={self.sh_degree})"
        )
