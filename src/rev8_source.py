"""Streaming reader for Ouster Rev8 OSF recordings.

Yields one Frame per lidar revolution, already projected to Cartesian points in
the sensor frame. The file is read lazily so a multi-gigabyte recording never
needs to fit in memory.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Optional

import numpy as np
from ouster.sdk import open_source
from ouster.sdk.core import XYZLut, destagger


@dataclass
class Frame:
    """One deskewable lidar revolution."""

    index: int
    frame_id: int
    ts: float
    points: np.ndarray
    timestamps: np.ndarray
    rgb: Optional[np.ndarray] = None
    reflectivity: Optional[np.ndarray] = None


class Rev8Source:
    """Iterate an OSF recording as Cartesian point clouds.

    Args:
        path: OSF recording.
        min_range: drop returns closer than this, in metres. Points on the
            vehicle itself would otherwise anchor the registration.
        max_range: drop returns beyond this, in metres.
        with_rgb: also emit the per-point linear HDR colour.
    """

    def __init__(
        self,
        path: str,
        min_range: float = 1.0,
        max_range: float = 120.0,
        with_rgb: bool = True,
    ) -> None:
        self.path = path
        self.min_range = min_range
        self.max_range = max_range
        self.with_rgb = with_rgb

        self._source = open_source(path)
        self.sensor_info = self._source.sensor_info[0]
        self._lut = XYZLut(self.sensor_info)

        fmt = self.sensor_info.format
        self.height = fmt.pixels_per_column
        self.width = fmt.columns_per_frame

    def __len__(self) -> int:
        return len(self._source)

    def sample_exposure(self, n_samples: int = 16, percentile: float = 99.0) -> float:
        """Estimate one exposure divisor representative of the whole recording.

        Scene brightness on a drive can swing several stops between open sun and
        forest shade, so an exposure taken from the first frame blows out the
        rest. The OSF is indexed, making this pre-pass cheap.

        A single global value is deliberate: per-frame auto-exposure would give
        the same surface a different brightness in every frame that observed it,
        which shows up as blotching in the accumulated map.
        """
        total = len(self._source)
        step = max(1, total // n_samples)
        values = []
        for index in range(0, total, step):
            frames = self._source[index].valid_frames()
            if not frames or not frames[0].has_field("RGB"):
                continue
            rgb = frames[0].field("RGB")
            rng = frames[0].field("RANGE")
            values.append(rgb[rng > 0].astype(np.float32).ravel())
        if not values:
            raise RuntimeError("no RGB found while sampling exposure")
        return max(float(np.percentile(np.concatenate(values), percentile)), 1e-6)

    def __iter__(self) -> Iterator[Frame]:
        for index, frameset in enumerate(self._source):
            frames = frameset.valid_frames()
            if not frames:
                continue
            yield self._to_frame(index, frames[0])

    def frame(self, index: int) -> Frame:
        """Random access by index; the OSF is indexed so this is O(1)."""
        frames = self._source[index].valid_frames()
        if not frames:
            raise IndexError(f"no valid lidar frame at index {index}")
        return self._to_frame(index, frames[0])

    def destaggered_rgb(self, index: int) -> np.ndarray:
        """Linear HDR RGB as a proper 2D image, (h, w, 3) float32."""
        scan = self._source[index].valid_frames()[0]
        return destagger(self.sensor_info, scan.field("RGB").astype(np.float32))

    def destaggered_xyz(self, index: int) -> np.ndarray:
        """Cartesian points as a 2D image aligned with destaggered_rgb, (h, w, 3)."""
        scan = self._source[index].valid_frames()[0]
        return destagger(self.sensor_info, self._lut(scan))

    def _to_frame(self, index: int, scan) -> Frame:
        rng = scan.field("RANGE")
        xyz = self._lut(scan)

        # RANGE is millimetres along the beam; comparing it directly avoids a
        # second norm over half a million points.
        valid = (rng >= self.min_range * 1000.0) & (rng <= self.max_range * 1000.0)

        points = xyz[valid]

        # Column timestamps are per-azimuth; broadcast them across the beams and
        # normalise to [0, 1] so KISS-ICP can deskew within the revolution.
        # Dropped columns (packet loss) have timestamp 0; normalising against
        # column 0 or -1 would then corrupt the whole scan's deskew, and the
        # scan time would read as the epoch.
        col_ts = scan.timestamp.astype(np.float64)
        good = col_ts > 0
        t_start = col_ts[good].min() if good.any() else 0.0
        span = (col_ts[good].max() - t_start) if good.any() else 0.0
        norm = np.where(good, (col_ts - t_start) / span, 0.0) if span > 0 else np.zeros_like(col_ts)
        timestamps = np.broadcast_to(norm, (self.height, self.width))[valid]

        rgb = None
        if self.with_rgb and scan.has_field("RGB"):
            rgb = scan.field("RGB")[valid].astype(np.float32)

        reflectivity = None
        if scan.has_field("REFLECTIVITY"):
            reflectivity = scan.field("REFLECTIVITY")[valid]

        return Frame(
            index=index,
            frame_id=int(scan.frame_id),
            ts=float(t_start) / 1e9,
            points=points,
            timestamps=np.ascontiguousarray(timestamps),
            rgb=rgb,
            reflectivity=reflectivity,
        )
