#!/usr/bin/env python3
"""Build a semantic traversability map from a Rev8 recording and its odometry.

Keyframes are segmented with CLIPSeg, labels are lifted onto the lidar points
by the sensor's native pixel/point alignment, and votes are fused in a voxel
map that is then flattened into a top-down traversability grid.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mapping import tonemap  # noqa: E402
from rev8_source import Rev8Source  # noqa: E402
from semantic import DEFAULT_CLASSES, PanoramaSegmenter  # noqa: E402
from trajectory_io import read_tum  # noqa: E402
from traversability import VoxelVoteMap, render_grids  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", help="OSF recording")
    p.add_argument("--trajectory", required=True, help="TUM poses from run_odometry")
    p.add_argument("-o", "--output-dir", default=None)
    p.add_argument("--stride", type=int, default=10, help="segment every Nth frame")
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--max-range", type=float, default=40.0,
                   help="lift labels only this far; the panorama is too coarse beyond")
    p.add_argument("--min-conf", type=float, default=0.35)
    p.add_argument("--voxel", type=float, default=0.3)
    p.add_argument("--cell", type=float, default=0.3, help="top-down grid cell, metres; keep >= --voxel or the grid gets lattice holes")
    p.add_argument("--exposure", type=float, default=None)
    args = p.parse_args()

    out = Path(args.output_dir or Path(args.trajectory).parent)
    out.mkdir(parents=True, exist_ok=True)

    source = Rev8Source(args.input, max_range=args.max_range, with_rgb=False)
    ts, poses = read_tum(args.trajectory)
    ts = np.asarray(ts)

    exposure = args.exposure
    summary_path = Path(args.trajectory).parent / "summary.json"
    if exposure is None and summary_path.exists():
        exposure = json.loads(summary_path.read_text()).get("hdr_exposure")
    if exposure is None:
        exposure = source.sample_exposure()
    print(f"hdr exposure {exposure:.2f}")

    seg = PanoramaSegmenter(source.sensor_info, DEFAULT_CLASSES)
    scores = seg.traversability
    sky = [i for i, c in enumerate(seg.classes) if not c.is_surface]
    vote_map = VoxelVoteMap(len(seg.classes), voxel_size=args.voxel)

    total = len(source) if args.max_frames is None else min(args.max_frames, len(source))
    indices = range(0, total, args.stride)
    class_pixels = np.zeros(len(seg.classes), np.int64)
    started = time.perf_counter()
    lifted = 0

    for i in tqdm(indices, unit="kf", desc="segment+lift"):
        frame = source.frame(i)
        # Match by timestamp: odometry may have skipped empty framesets.
        k = int(np.argmin(np.abs(ts - frame.ts)))
        if abs(ts[k] - frame.ts) > 0.06:
            continue
        pose = poses[k]

        image8 = (tonemap(source.destaggered_rgb(i), exposure) * 255).astype(np.uint8)
        cls_raw, conf_raw = seg.segment(image8)

        # Same valid mask the points were built with -> same ordering.
        rng = source._source[i].valid_frames()[0].field("RANGE")
        valid = (rng >= source.min_range * 1000) & (rng <= source.max_range * 1000)
        cls = cls_raw[valid].astype(np.int64)
        conf = conf_raw[valid].astype(np.float32)
        keep = (conf >= args.min_conf) & ~np.isin(cls, sky)

        world = frame.points[keep] @ pose[:3, :3].T + pose[:3, 3]
        vote_map.add(world, cls[keep], conf[keep])
        lifted += int(keep.sum())
        class_pixels += np.bincount(cls_raw.ravel().astype(np.int64), minlength=len(seg.classes))

    elapsed = time.perf_counter() - started
    print(f"\n{len(indices)} keyframes in {elapsed:.0f}s ({elapsed / max(len(indices), 1):.2f} s/kf), "
          f"{lifted:,} labelled points, {len(vote_map):,} voxels")

    vote_map.save(str(out / "vote_map.npz"))
    grid, origin, cell, cgrid = vote_map.topdown(scores, cell=args.cell)
    np.savez_compressed(out / "traversability_grid.npz", grid=grid, classes=cgrid,
                        origin_xy=origin, cell=cell,
                        class_names=np.array(seg.prompts))
    render_grids(grid, cgrid, seg.prompts, str(out / "traversability.png"), cell=cell)

    observed = ~np.isnan(grid)
    share = {c.prompt: round(float(n) / class_pixels.sum(), 4)
             for c, n in zip(seg.classes, class_pixels)}
    summary = {
        "keyframes": len(indices), "stride": args.stride, "seconds": round(elapsed, 1),
        "labelled_points": lifted, "voxels": len(vote_map),
        "grid_cells_observed": int(observed.sum()),
        "traversable_fraction": round(float((grid[observed] >= 0.85).mean()), 4),
        "blocked_fraction": round(float((grid[observed] == 0).mean()), 4),
        "pixel_class_share": share,
    }
    (out / "traversability.json").write_text(json.dumps(summary, indent=2))
    print(f"wrote {out}/traversability.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
