#!/usr/bin/env python3
"""Draw geo-referenced trajectories (and optionally the coloured lidar map)
over a satellite or OpenStreetMap tile basemap.

Trajectories are given as NAME:TUM_PATH:TRANSFORM_JSON so each can carry its
own two-anchor georef transform; they then share one basemap for comparison.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from basemap import Basemap, metres_per_pixel  # noqa: E402
from georef import OdomToWorld  # noqa: E402
from trajectory_io import read_tum  # noqa: E402

COLOURS = [(0, 200, 255), (255, 80, 80), (255, 220, 0), (180, 120, 255), (0, 255, 120)]


def read_ply_chunks(path: str, chunk: int = 4_000_000):
    with open(path, "rb") as fh:
        header = b""
        while b"end_header" not in header:
            header += fh.readline()
        count = int([l for l in header.split(b"\n") if l.startswith(b"element vertex")][0].split()[-1])
        dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
        done = 0
        while done < count:
            n = min(chunk, count - done)
            arr = np.frombuffer(fh.read(n * dtype.itemsize), dtype=dtype, count=n)
            yield (np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(np.float64),
                   np.stack([arr["r"], arr["g"], arr["b"]], axis=1))
            done += n


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trajectory", action="append", required=True, metavar="NAME:TUM:TRANSFORM")
    p.add_argument("--ply", default=None, help="coloured map to paint under the trajectories")
    p.add_argument("--ply-transform", default=None, help="transform for the PLY (defaults to the first trajectory's)")
    p.add_argument("--provider", choices=["satellite", "osm"], default="satellite")
    p.add_argument("--zoom", type=int, default=17)
    p.add_argument("--map-alpha", type=float, default=0.85)
    p.add_argument("--margin", type=float, default=0.002, help="degrees of padding around the data")
    p.add_argument("--line-width", type=int, default=3)
    p.add_argument("-o", "--output", required=True)
    args = p.parse_args()

    tracks = []
    for spec in args.trajectory:
        name, tum, tf = spec.split(":")
        ts, poses = read_tum(tum)
        xyz = np.array([q[:3, 3] for q in poses])
        latlon = OdomToWorld(tf).to_latlon(xyz)
        tracks.append((name, latlon))
        print(f"{name}: {len(xyz)} poses")

    all_ll = np.concatenate([t[1] for t in tracks])
    south, west = all_ll.min(axis=0) - args.margin
    north, east = all_ll.max(axis=0) + args.margin
    bm = Basemap(south, west, north, east, args.zoom, provider=args.provider)
    print(f"basemap {args.provider} z{bm.zoom}: {bm.n_tiles} tiles, {metres_per_pixel((south + north) / 2, bm.zoom):.2f} m/px")
    img = bm.fetch()
    W, H = img.size

    if args.ply:
        world = OdomToWorld(args.ply_transform or args.trajectory[0].split(":")[2])
        zbuf = np.full((H, W), -np.inf, np.float32)
        layer = np.zeros((H, W, 3), np.uint8)
        painted = np.zeros((H, W), bool)
        total = 0
        for xyz, rgb in read_ply_chunks(args.ply):
            enu = world.to_enu(xyz)
            ll = world.frame.to_latlon(enu[:, :2])
            px = bm.to_image_px(ll[:, 0], ll[:, 1])
            ix, iy = np.floor(px[:, 0]).astype(np.int64), np.floor(px[:, 1]).astype(np.int64)
            ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
            ix, iy, z, c = ix[ok], iy[ok], enu[ok, 2].astype(np.float32), rgb[ok]
            order = np.argsort(z, kind="stable")
            ix, iy, z, c = ix[order], iy[order], z[order], c[order]
            better = z >= zbuf[iy, ix]
            zbuf[iy[better], ix[better]] = z[better]
            layer[iy[better], ix[better]] = c[better]
            painted[iy[better], ix[better]] = True
            total += int(ok.sum())
        base = np.asarray(img).astype(np.float32)
        a = args.map_alpha * painted[..., None]
        img = Image.fromarray((base * (1 - a) + layer.astype(np.float32) * a).astype(np.uint8))
        print(f"painted {total:,} lidar points onto {painted.sum():,} pixels")

    draw = ImageDraw.Draw(img)
    for i, (name, ll) in enumerate(tracks):
        px = bm.to_image_px(ll[:, 0], ll[:, 1])
        draw.line([tuple(q) for q in px], fill=COLOURS[i % len(COLOURS)], width=args.line_width, joint="curve")
        draw.ellipse([px[0, 0] - 7, px[0, 1] - 7, px[0, 0] + 7, px[0, 1] + 7], fill=(0, 255, 0), outline="white")
        draw.ellipse([px[-1, 0] - 7, px[-1, 1] - 7, px[-1, 0] + 7, px[-1, 1] + 7], fill=(255, 0, 0), outline="white")

    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    y = 12
    for i, (name, _) in enumerate(tracks):
        draw.rectangle([12, y, 52, y + 22], fill=COLOURS[i % len(COLOURS)])
        draw.text((60, y - 2), name, fill="white", font=font, stroke_width=2, stroke_fill="black")
        y += 30
    mpp = metres_per_pixel((south + north) / 2, bm.zoom)
    bar = int(500 / mpp)
    draw.rectangle([12, H - 40, 12 + bar, H - 32], fill="white", outline="black")
    draw.text((12, H - 70), "500 m", fill="white", font=font, stroke_width=2, stroke_fill="black")
    draw.text((12, H - 24), bm.provider["attribution"], fill="white", font=font, stroke_width=2, stroke_fill="black")
    img.save(args.output, quality=90)
    print(f"wrote {args.output} ({W}x{H})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
