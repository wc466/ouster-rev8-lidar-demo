"""LOD1 block model from OpenStreetMap building footprints.

Each building way becomes a closed polygon in the local ENU frame with a
height from `height` or `building:levels` tags (default otherwise). Walls are
the polygon edges extruded vertically; for matching against ground lidar the
edges themselves are the useful geometry -- a vertical wall projects onto its
footprint line -- so the model also exposes the edge segments and a dense
sampling of wall points.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

import numpy as np

from georef import LocalFrame

DEFAULT_LEVEL_M = 3.2
DEFAULT_HEIGHT_M = 9.0


def _parse_height(tags: dict) -> tuple[float, bool]:
    h = tags.get("height")
    if h:
        m = re.match(r"\s*([\d.]+)\s*(m|ft|')?", h)
        if m:
            v = float(m.group(1))
            return (v * 0.3048 if m.group(2) in ("ft", "'") else v), True
    lv = tags.get("building:levels")
    if lv:
        try:
            return float(lv) * DEFAULT_LEVEL_M, True
        except ValueError:
            pass
    return DEFAULT_HEIGHT_M, False


@dataclass
class Building:
    osm_id: int
    polygon: np.ndarray      # (N, 2) ENU metres, closed (first == last)
    height: float
    height_tagged: bool
    name: str = ""


class BlockModel:
    def __init__(self, osm_json: str, frame: LocalFrame) -> None:
        data = json.load(open(osm_json))
        self.buildings: list[Building] = []
        for w in data["elements"]:
            if w["type"] != "way" or "building" not in w.get("tags", {}) or "geometry" not in w:
                continue
            lat = np.array([p["lat"] for p in w["geometry"]])
            lon = np.array([p["lon"] for p in w["geometry"]])
            poly = frame.to_enu(lat, lon)
            if len(poly) < 4 or not np.allclose(poly[0], poly[-1]):
                continue
            h, tagged = _parse_height(w["tags"])
            self.buildings.append(Building(w["id"], poly, h, tagged, w["tags"].get("name", "")))
        segs_a, segs_b = [], []
        for b in self.buildings:
            segs_a.append(b.polygon[:-1])
            segs_b.append(b.polygon[1:])
        self.seg_a = np.concatenate(segs_a)
        self.seg_b = np.concatenate(segs_b)
        d = self.seg_b - self.seg_a
        self.seg_len = np.linalg.norm(d, axis=1)
        self.seg_dir = d / np.maximum(self.seg_len, 1e-9)[:, None]
        self.seg_normal = np.stack([-self.seg_dir[:, 1], self.seg_dir[:, 0]], axis=1)

    def summary(self) -> str:
        n = len(self.buildings)
        tagged = sum(b.height_tagged for b in self.buildings)
        return (f"{n} buildings, {tagged} with tagged height, {len(self.seg_a)} wall segments, "
                f"median height {np.median([b.height for b in self.buildings]):.1f} m")

    def wall_points(self, spacing: float = 0.5, z_levels=(1.0, 3.0, 5.0)) -> np.ndarray:
        """Sample points along every wall at a few heights: (M, 3) ENU."""
        pts = []
        for a, b, L in zip(self.seg_a, self.seg_b, self.seg_len):
            n = max(int(L / spacing), 1)
            t = (np.arange(n) + 0.5) / n
            xy = a[None] + t[:, None] * (b - a)[None]
            for z in z_levels:
                pts.append(np.column_stack([xy, np.full(n, z)]))
        return np.concatenate(pts)

    def nearest_segments(self, xy: np.ndarray, subset: np.ndarray | None = None):
        """For each point: index of nearest segment, signed normal distance, closest point.

        `subset` restricts the search to segment indices (e.g. those within a
        radius of the current pose) to keep the (points x segments) matrix small.
        """
        idx = np.arange(len(self.seg_a)) if subset is None else subset
        a, b = self.seg_a[idx], self.seg_b[idx]
        d = b - a
        L2 = np.maximum((d * d).sum(axis=1), 1e-9)
        ap = xy[:, None, :] - a[None]
        t = np.clip((ap * d[None]).sum(axis=2) / L2[None], 0.0, 1.0)
        closest = a[None] + t[..., None] * d[None]
        dist = np.linalg.norm(xy[:, None, :] - closest, axis=2)
        j = dist.argmin(axis=1)
        rows = np.arange(len(xy))
        seg = idx[j]
        cp = closest[rows, j]
        signed = ((xy - cp) * self.seg_normal[seg]).sum(axis=1)
        return seg, signed, cp, dist[rows, j]

    def segments_near(self, xy: np.ndarray, radius: float) -> np.ndarray:
        mid = 0.5 * (self.seg_a + self.seg_b)
        return np.flatnonzero(np.linalg.norm(mid - xy, axis=1) <= radius + 0.5 * self.seg_len)
