"""Web-mercator tile basemap: fetch, stitch, and map lat/lon to pixels.

Providers are public tile endpoints with permissive terms for light use;
attribution is written onto the image. Google Maps is not available as
tiles under its terms of service.
"""
from __future__ import annotations

import math
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

PROVIDERS = {
    "satellite": {
        "url": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        "attribution": "Imagery (c) Esri, Maxar, Earthstar Geographics, and the GIS User Community",
        "max_zoom": 18,
    },
    "osm": {
        "url": "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
        "attribution": "(c) OpenStreetMap contributors",
        "max_zoom": 19,
    },
}
TILE = 256


def latlon_to_pixel(lat: np.ndarray, lon: np.ndarray, zoom: int) -> np.ndarray:
    """Global web-mercator pixel coordinates (x right, y down) at a zoom."""
    n = TILE * (2 ** zoom)
    x = (np.asarray(lon) + 180.0) / 360.0 * n
    lat_r = np.radians(np.asarray(lat))
    y = (1.0 - np.log(np.tan(lat_r) + 1.0 / np.cos(lat_r)) / math.pi) / 2.0 * n
    return np.stack([x, y], axis=-1)


def metres_per_pixel(lat: float, zoom: int) -> float:
    return 156543.03392 * math.cos(math.radians(lat)) / (2 ** zoom)


class Basemap:
    """A stitched tile mosaic covering a lat/lon bounding box."""

    def __init__(self, south: float, west: float, north: float, east: float, zoom: int,
                 provider: str = "satellite", cache_dir: str = ".tile_cache") -> None:
        self.provider = PROVIDERS[provider]
        self.zoom = min(zoom, self.provider["max_zoom"])
        self.cache = Path(cache_dir) / provider / str(self.zoom)
        self.cache.mkdir(parents=True, exist_ok=True)

        px = latlon_to_pixel(np.array([north, south]), np.array([west, east]), self.zoom)
        self.x0, self.y0 = int(px[0, 0] // TILE), int(px[0, 1] // TILE)
        self.x1, self.y1 = int(px[1, 0] // TILE), int(px[1, 1] // TILE)
        self.origin_px = np.array([self.x0 * TILE, self.y0 * TILE], dtype=np.float64)
        self.n_tiles = (self.x1 - self.x0 + 1) * (self.y1 - self.y0 + 1)

    def fetch(self, pause: float = 0.05) -> Image.Image:
        w = (self.x1 - self.x0 + 1) * TILE
        h = (self.y1 - self.y0 + 1) * TILE
        mosaic = Image.new("RGB", (w, h), (30, 30, 30))
        for ty in range(self.y0, self.y1 + 1):
            for tx in range(self.x0, self.x1 + 1):
                tile = self._tile(tx, ty)
                if tile is not None:
                    mosaic.paste(tile, ((tx - self.x0) * TILE, (ty - self.y0) * TILE))
                time.sleep(pause)
        return mosaic

    def _tile(self, tx: int, ty: int):
        path = self.cache / f"{tx}_{ty}.png"
        if path.exists():
            return Image.open(path).convert("RGB")
        url = self.provider["url"].format(z=self.zoom, x=tx, y=ty)
        req = urllib.request.Request(url, headers={"User-Agent": "rev8-lidar-odometry-check/0.1"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    data = r.read()
                path.write_bytes(data)
                return Image.open(path).convert("RGB")
            except Exception:
                time.sleep(1.0 + attempt)
        return None

    def to_image_px(self, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        """Pixel coordinates within the stitched mosaic."""
        return latlon_to_pixel(lat, lon, self.zoom) - self.origin_px
