"""KISS-ICP odometry wrapper.

KISS-ICP is scan-to-map ICP with an adaptive correspondence threshold and no
feature extraction, no loop closure, and no IMU. That makes it a strong,
essentially parameter-free baseline; drift accumulates monotonically because
nothing ever closes the loop.
"""
from __future__ import annotations

from typing import List

import numpy as np
from kiss_icp.config import KISSConfig
from kiss_icp.kiss_icp import KissICP


class LidarOdometry:
    """Accumulates per-frame poses in the first frame's coordinate system."""

    def __init__(
        self,
        max_range: float = 100.0,
        min_range: float = 1.0,
        voxel_size: float | None = None,
        deskew: bool = True,
        max_points_per_voxel: int = 20,
    ) -> None:
        config = KISSConfig()
        config.data.max_range = max_range
        config.data.min_range = min_range
        config.data.deskew = deskew
        # KISS-ICP's own default: one hundredth of the working range.
        config.mapping.voxel_size = voxel_size if voxel_size else max_range / 100.0
        config.mapping.max_points_per_voxel = max_points_per_voxel

        self.config = config
        self._odom = KissICP(config)
        self.poses: List[np.ndarray] = []

    def process(self, points: np.ndarray, timestamps: np.ndarray) -> np.ndarray:
        """Register one scan and return its 4x4 pose in the world frame."""
        self._odom.register_frame(points, timestamps)
        pose = np.asarray(self._odom.last_pose, dtype=np.float64).copy()
        self.poses.append(pose)
        return pose

    @property
    def local_map(self) -> np.ndarray:
        return self._odom.local_map.point_cloud()

    def path_length(self) -> float:
        """Total distance travelled along the estimated trajectory, in metres."""
        if len(self.poses) < 2:
            return 0.0
        xyz = np.array([p[:3, 3] for p in self.poses])
        return float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum())
