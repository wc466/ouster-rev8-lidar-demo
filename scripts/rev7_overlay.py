#!/usr/bin/env python3
"""Draw the GPS track and GPS-aligned trajectories (ENU, from rev7_evaluate /
rev7_landmark_nav) over satellite imagery of the San Francisco loop."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from basemap import Basemap, metres_per_pixel
from georef import LocalFrame
from trajectory_io import read_tum

COLOURS = [(0, 200, 255), (255, 80, 80), (255, 200, 0), (80, 255, 120), (200, 120, 255)]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gps", default="output/rev7/gps_track.csv"); p.add_argument("--gps-summary", default="output/rev7/gps_summary.json")
    p.add_argument("--track", action="append", default=[], metavar="NAME:TUM_IN_ENU")
    p.add_argument("--zoom", type=int, default=18); p.add_argument("--provider", default="satellite")
    p.add_argument("-o", "--output", default="output/rev7/overlay_satellite.jpg")
    args = p.parse_args()

    g = json.load(open(args.gps_summary)); frame = LocalFrame(g["lat0"], g["lon0"])
    gps = np.loadtxt(args.gps, delimiter=",", skiprows=1); gen = gps[:, 4:6]
    tracks = [("GPS (1 Hz DGPS)", gen)]
    for spec in args.track:
        name, path = spec.split(":", 1); _, poses = read_tum(path)
        tracks.append((name, np.array([q[:2, 3] for q in poses])))
    allxy = np.concatenate([t[1] for t in tracks]); ll = frame.to_latlon(allxy)
    south, west = ll.min(axis=0) - 0.0012; north, east = ll.max(axis=0) + 0.0012
    bm = Basemap(south, west, north, east, args.zoom, provider=args.provider)
    print(f"basemap z{bm.zoom}: {bm.n_tiles} tiles, {metres_per_pixel(g['lat0'], bm.zoom):.2f} m/px")
    img = bm.fetch(); draw = ImageDraw.Draw(img)
    try: font = ImageFont.truetype("DejaVuSans.ttf", 20)
    except OSError: font = ImageFont.load_default()
    y = 12
    for i, (name, xy) in enumerate(tracks):
        l = frame.to_latlon(xy); px = bm.to_image_px(l[:, 0], l[:, 1])
        col = (0, 0, 0) if i == 0 else COLOURS[(i - 1) % len(COLOURS)]
        draw.line([tuple(q) for q in px], fill=col, width=5 if i == 0 else 3, joint="curve")
        draw.rectangle([12, y, 52, y + 20], fill=col); draw.text((60, y - 2), name, fill="white", font=font, stroke_width=2, stroke_fill="black"); y += 28
    W, H = img.size; mpp = metres_per_pixel(g["lat0"], bm.zoom); bar = int(200 / mpp)
    draw.rectangle([12, H - 36, 12 + bar, H - 28], fill="white", outline="black"); draw.text((12, H - 64), "200 m", fill="white", font=font, stroke_width=2, stroke_fill="black")
    draw.text((12 + bar + 20, H - 40), bm.provider["attribution"], fill="white", font=font, stroke_width=2, stroke_fill="black")
    img.save(args.output, quality=90); print(f"wrote {args.output} ({W}x{H})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
