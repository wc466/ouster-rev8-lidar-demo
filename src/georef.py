"""Geo-reference a lidar-odometry trajectory from two lat/lon anchors.

Two anchors fix a 2D rigid transform (heading + translation) between the
odometry frame and a local east-north-up frame. Scale is deliberately *not*
solved for: lidar odometry is metric, so the ratio of anchor distance to
odometry distance is reported as a drift diagnostic rather than absorbed.

Road centerlines from OpenStreetMap and a public DEM are then a *reference*
for shape, scale, heading, and grade -- at metre-level accuracy, which is not
ground truth for per-frame pose error.
"""
from __future__ import annotations

import json
import math
import urllib.parse
import urllib.request
from dataclasses import dataclass

import numpy as np

EARTH_RADIUS_M = 6_378_137.0

# OSM highway classes a car can drive on; paths and trails would otherwise
# dominate the nearest-road residual in a national park.
DRIVABLE = {"motorway", "trunk", "primary", "secondary", "tertiary",
            "unclassified", "residential", "service", "living_street",
            "motorway_link", "trunk_link", "primary_link", "secondary_link",
            "tertiary_link"}


@dataclass
class LocalFrame:
    """Equirectangular tangent plane at (lat0, lon0). Sub-0.1% over 10 km."""

    lat0: float
    lon0: float

    def to_enu(self, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        lat = np.asarray(lat, dtype=np.float64)
        lon = np.asarray(lon, dtype=np.float64)
        east = np.radians(lon - self.lon0) * EARTH_RADIUS_M * math.cos(math.radians(self.lat0))
        north = np.radians(lat - self.lat0) * EARTH_RADIUS_M
        return np.stack([east, north], axis=-1)

    def to_latlon(self, en: np.ndarray) -> np.ndarray:
        en = np.asarray(en, dtype=np.float64)
        lat = self.lat0 + np.degrees(en[..., 1] / EARTH_RADIUS_M)
        lon = self.lon0 + np.degrees(en[..., 0] / (EARTH_RADIUS_M * math.cos(math.radians(self.lat0))))
        return np.stack([lat, lon], axis=-1)


@dataclass
class Alignment:
    yaw: float
    translation: np.ndarray
    scale_ratio: float
    odom_span_m: float
    anchor_span_m: float

    def apply(self, xy: np.ndarray) -> np.ndarray:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        R = np.array([[c, -s], [s, c]])
        return xy @ R.T + self.translation


def align_two_anchors(odom_xy_a: np.ndarray, odom_xy_b: np.ndarray,
                      enu_a: np.ndarray, enu_b: np.ndarray) -> Alignment:
    """Rigid 2D transform taking odometry point A onto anchor A and the
    direction A->B onto the anchor direction. B's residual is the drift."""
    d_odom = odom_xy_b - odom_xy_a
    d_enu = enu_b - enu_a
    yaw = math.atan2(d_enu[1], d_enu[0]) - math.atan2(d_odom[1], d_odom[0])
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s], [s, c]])
    translation = enu_a - R @ odom_xy_a
    odom_span = float(np.linalg.norm(d_odom))
    enu_span = float(np.linalg.norm(d_enu))
    return Alignment(yaw, translation, enu_span / odom_span, odom_span, enu_span)


def gravity_align(poses: list[np.ndarray]) -> np.ndarray:
    """Rotation that levels the trajectory's best-fit plane.

    The odometry frame is the sensor frame at t=0, which is tilted by however
    the sensor was mounted. Projecting a tilted trajectory straight onto x-y
    foreshortens it. The trajectory of a road vehicle is close to planar, so
    its smallest-variance direction is a usable up vector.
    """
    xyz = np.array([p[:3, 3] for p in poses])
    centred = xyz - xyz.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    up = vt[2]
    if up[2] < 0:
        up = -up
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(up, z)
    s = np.linalg.norm(v)
    c = float(np.dot(up, z))
    if s < 1e-9:
        return np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / (s * s))


def load_osm_roads(path: str, frame: LocalFrame, drivable_only: bool = True) -> list[dict]:
    """OSM ways as {name, highway, enu: (N,2)} polylines."""
    data = json.load(open(path))
    roads = []
    for way in data["elements"]:
        if way["type"] != "way" or "geometry" not in way:
            continue
        hw = way["tags"].get("highway")
        if drivable_only and hw not in DRIVABLE:
            continue
        lat = np.array([p["lat"] for p in way["geometry"]])
        lon = np.array([p["lon"] for p in way["geometry"]])
        roads.append({"name": way["tags"].get("name", ""), "highway": hw,
                      "enu": frame.to_enu(lat, lon)})
    return roads


def distance_to_roads(points: np.ndarray, roads: list[dict]) -> np.ndarray:
    """Distance from each point to the nearest road segment, in metres."""
    segs_a, segs_b = [], []
    for r in roads:
        e = r["enu"]
        if len(e) >= 2:
            segs_a.append(e[:-1])
            segs_b.append(e[1:])
    a = np.concatenate(segs_a)
    b = np.concatenate(segs_b)
    ab = b - a
    ab_len2 = np.maximum((ab * ab).sum(axis=1), 1e-12)

    best = np.full(len(points), np.inf)
    # Chunk so the (points x segments) matrix stays a few hundred MB at most.
    for start in range(0, len(points), 2000):
        p = points[start:start + 2000]
        ap = p[:, None, :] - a[None, :, :]
        t = np.clip((ap * ab[None]).sum(axis=2) / ab_len2[None], 0.0, 1.0)
        closest = a[None] + t[..., None] * ab[None]
        d = np.linalg.norm(p[:, None, :] - closest, axis=2).min(axis=1)
        best[start:start + 2000] = d
    return best


def fetch_elevation(latlon: np.ndarray, batch: int = 100) -> np.ndarray:
    """Sample a public DEM (open-elevation, SRTM-derived) at the given points."""
    out = []
    for start in range(0, len(latlon), batch):
        chunk = latlon[start:start + batch]
        body = json.dumps({"locations": [{"latitude": float(a), "longitude": float(b)} for a, b in chunk]}).encode()
        req = urllib.request.Request(
            "https://api.open-elevation.com/api/v1/lookup", data=body,
            headers={"Content-Type": "application/json", "User-Agent": "rev8-odometry-check"})
        res = json.load(urllib.request.urlopen(req, timeout=120))
        out.extend(r["elevation"] for r in res["results"])
    return np.array(out, dtype=np.float64)


class OdomToWorld:
    """Apply a saved georef_transform.json to odometry-frame points."""

    def __init__(self, path: str) -> None:
        d = json.load(open(path))
        self.frame = LocalFrame(d["lat0"], d["lon0"])
        self.G = np.asarray(d["gravity_R"])
        self.align = Alignment(d["yaw"], np.asarray(d["translation"]), 1.0, 0.0, 0.0)

    def to_enu(self, xyz: np.ndarray) -> np.ndarray:
        """(N,3) odometry -> (N,3) east, north, up (metres from anchor A)."""
        lev = xyz @ self.G.T
        en = self.align.apply(lev[:, :2])
        return np.column_stack([en, lev[:, 2]])

    def to_latlon(self, xyz: np.ndarray) -> np.ndarray:
        return self.frame.to_latlon(self.to_enu(xyz)[:, :2])
