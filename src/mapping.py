"""Incremental colour-accumulating voxel map.

Deposits every frame's world-frame points into a voxel grid, keeping a running
weighted mean of position and colour per voxel. Compaction runs periodically so
peak memory tracks the size of the map rather than the length of the recording.

The exported cloud is metric and already coloured, which is exactly the
initialisation 3D Gaussian Splatting wants and what COLMAP would otherwise have
to be run to approximate.
"""
from __future__ import annotations

from typing import Optional

import numpy as np


class VoxelColorMap:
    """Voxel-downsampled coloured point cloud built one frame at a time."""

    def __init__(self, voxel_size: float = 0.1, compact_every: int = 2_000_000) -> None:
        self.voxel_size = voxel_size
        self.compact_every = compact_every

        self._means: Optional[np.ndarray] = None
        self._colors: Optional[np.ndarray] = None
        self._counts: Optional[np.ndarray] = None

        self._buf_pts: list[np.ndarray] = []
        self._buf_rgb: list[np.ndarray] = []
        self._buffered = 0

    def add(self, points: np.ndarray, colors: np.ndarray) -> None:
        """Add world-frame points with colours in [0, 1]."""
        self._buf_pts.append(points.astype(np.float32, copy=False))
        self._buf_rgb.append(colors.astype(np.float32, copy=False))
        self._buffered += len(points)
        if self._buffered >= self.compact_every:
            self.compact()

    def compact(self) -> None:
        """Fold buffered points into the voxel grid."""
        if not self._buf_pts and self._means is None:
            return

        if self._buf_pts:
            new_pts = np.concatenate(self._buf_pts)
            new_rgb = np.concatenate(self._buf_rgb)
            new_cnt = np.ones(len(new_pts), dtype=np.float32)
            self._buf_pts.clear()
            self._buf_rgb.clear()
            self._buffered = 0
        else:
            return

        if self._means is not None:
            new_pts = np.concatenate([self._means, new_pts])
            new_rgb = np.concatenate([self._colors, new_rgb])
            new_cnt = np.concatenate([self._counts, new_cnt])

        # Weighted sums, so repeated compaction stays equivalent to one pass.
        # A linear voxel index lets np.unique work on one 1-D array instead of
        # lexsorting an (N, 3) one, which matters once N reaches the tens of
        # millions.
        keys = np.floor(new_pts / self.voxel_size).astype(np.int64)
        origin = keys.min(axis=0)
        keys -= origin
        dims = keys.max(axis=0) + 1
        if dims[0] * dims[1] * dims[2] > np.iinfo(np.int64).max:
            raise ValueError("voxel grid too large for a 64-bit linear index")
        linear = keys[:, 0] + dims[0] * (keys[:, 1] + dims[1] * keys[:, 2])
        _, inverse = np.unique(linear, return_inverse=True)
        inverse = inverse.ravel()
        n_vox = int(inverse.max()) + 1

        counts = np.bincount(inverse, weights=new_cnt, minlength=n_vox).astype(np.float32)
        means = np.empty((n_vox, 3), dtype=np.float32)
        colors = np.empty((n_vox, 3), dtype=np.float32)
        for axis in range(3):
            means[:, axis] = np.bincount(
                inverse, weights=new_pts[:, axis] * new_cnt, minlength=n_vox
            ) / counts
            colors[:, axis] = np.bincount(
                inverse, weights=new_rgb[:, axis] * new_cnt, minlength=n_vox
            ) / counts

        self._means, self._colors, self._counts = means, colors, counts

    def __len__(self) -> int:
        self.compact()
        return 0 if self._means is None else len(self._means)

    def write_ply(self, path: str) -> int:
        """Write a binary little-endian PLY. Returns the point count."""
        self.compact()
        if self._means is None:
            raise RuntimeError("map is empty")

        rgb8 = np.clip(self._colors * 255.0, 0, 255).astype(np.uint8)
        cloud = np.empty(
            len(self._means),
            dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                   ("red", "u1"), ("green", "u1"), ("blue", "u1")],
        )
        cloud["x"], cloud["y"], cloud["z"] = self._means.T
        cloud["red"], cloud["green"], cloud["blue"] = rgb8.T

        header = (
            "ply\n"
            "format binary_little_endian 1.0\n"
            f"element vertex {len(cloud)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\n"
            "end_header\n"
        )
        with open(path, "wb") as fh:
            fh.write(header.encode("ascii"))
            fh.write(cloud.tobytes())
        return len(cloud)


def tonemap(rgb: np.ndarray, scale: float, gamma: float = 2.2) -> np.ndarray:
    """Linear HDR colour to display-referred [0, 1].

    The Rev8 emits linear radiance well above 1.0, so it needs an exposure
    divisor before the gamma curve or everything saturates to white.
    """
    return np.clip(rgb / scale, 0.0, 1.0) ** (1.0 / gamma)

