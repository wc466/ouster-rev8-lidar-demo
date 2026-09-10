#!/usr/bin/env python3
"""Render a top-down orthographic image of a coloured PLY map.

A sharp render is the practical check on odometry quality: pose drift shows up
as doubled walls and smeared road markings long before it shows up in a
trajectory plot.
"""
from __future__ import annotations

import argparse

import numpy as np


def read_ply(path: str) -> tuple[np.ndarray, np.ndarray]:
    with open(path, "rb") as fh:
        header = b""
        while b"end_header" not in header:
            chunk = fh.readline()
            if not chunk:
                raise ValueError("no end_header found")
            header += chunk
        count = int([l for l in header.split(b"\n") if l.startswith(b"element vertex")][0].split()[-1])
        dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                          ("red", "u1"), ("green", "u1"), ("blue", "u1")])
        cloud = np.frombuffer(fh.read(count * dtype.itemsize), dtype=dtype, count=count)
    xyz = np.stack([cloud["x"], cloud["y"], cloud["z"]], axis=1)
    rgb = np.stack([cloud["red"], cloud["green"], cloud["blue"]], axis=1)
    return xyz, rgb


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ply")
    p.add_argument("-o", "--output", default="output/map_topdown.png")
    p.add_argument("--resolution", type=float, default=0.25, help="metres per pixel")
    p.add_argument("--max-z", type=float, default=None, help="drop points above this height")
    args = p.parse_args()

    xyz, rgb = read_ply(args.ply)
    print(f"{len(xyz):,} points")
    if args.max_z is not None:
        keep = xyz[:, 2] <= args.max_z
        xyz, rgb = xyz[keep], rgb[keep]

    mins = xyz[:, :2].min(axis=0)
    ij = np.floor((xyz[:, :2] - mins) / args.resolution).astype(np.int64)
    w, h = ij.max(axis=0) + 1
    print(f"extent {w * args.resolution:.0f} x {h * args.resolution:.0f} m -> {w} x {h} px")

    # Painter's algorithm: sort ascending by height so the topmost surface wins.
    order = np.argsort(xyz[:, 2], kind="stable")
    ij, rgb = ij[order], rgb[order]

    image = np.zeros((h, w, 3), dtype=np.uint8)
    image[ij[:, 1], ij[:, 0]] = rgb
    image = np.flipud(image)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(min(w / 100, 22), min(h / 100, 22)))
    ax.imshow(image, interpolation="nearest")
    ax.set_axis_off()
    fig.tight_layout(pad=0)
    fig.savefig(args.output, dpi=150, bbox_inches="tight", facecolor="black")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
