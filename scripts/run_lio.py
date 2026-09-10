#!/usr/bin/env python3
"""Lidar-inertial odometry with the Ouster SDK's built-in LIO SLAM engine.

Same outputs as run_odometry.py (TUM/KITTI trajectory, plot, summary) with the
same timestamp convention, so the two trajectories compare frame-for-frame.
Poses are taken at the middle column of each scan, matching KISS-ICP's
mid-scan deskew reference.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from ouster.sdk import open_source
from ouster.sdk import mapping
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from trajectory_io import write_kitti, write_tum  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input")
    p.add_argument("-o", "--output-dir", default="output_lio")
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--min-range", type=float, default=1.0)
    p.add_argument("--max-range", type=float, default=100.0)
    p.add_argument("--voxel-size", type=float, default=1.0)
    args = p.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    source = open_source(args.input)
    cfg = mapping.LIOSlamConfig()
    cfg.min_range, cfg.max_range, cfg.voxel_size = args.min_range, args.max_range, args.voxel_size
    engine = mapping.SlamEngine.create(source.sensor_info, cfg)

    total = len(source) if args.max_frames is None else min(args.max_frames, len(source))
    print(f"{args.input}\n  {total} frames, LIO voxel {cfg.voxel_size} m, range [{cfg.min_range}, {cfg.max_range}] m")

    poses, timestamps = [], []
    started = time.perf_counter()
    for i, frameset in enumerate(tqdm(source, total=total, unit="scan", desc="lio")):
        if i >= total:
            break
        frames = engine.update(frameset).valid_frames()
        if not frames:
            continue
        f = frames[0]
        per_col = np.asarray(f.pose)
        # Dropped columns (packet loss) carry a zero pose; use the valid column
        # nearest the scan middle, which matches KISS-ICP's mid-scan reference.
        valid = np.flatnonzero((np.asarray(f.timestamp) > 0) & (np.abs(per_col[:, 3, 3] - 1.0) < 1e-6))
        if len(valid) == 0:
            continue
        col = valid[np.argmin(np.abs(valid - per_col.shape[0] // 2))]
        poses.append(per_col[col].astype(np.float64).copy())
        col_ts = np.asarray(f.timestamp)
        timestamps.append(float(col_ts[col_ts > 0].min()) / 1e9)

    elapsed = time.perf_counter() - started
    n = len(poses)
    print(f"\nregistered {n} scans in {elapsed:.1f}s ({n / elapsed:.1f} Hz)")

    write_tum(out / "trajectory_tum.txt", poses, timestamps)
    write_kitti(out / "trajectory_kitti.txt", poses)
    xyz = np.array([q[:3, 3] for q in poses])
    length = float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum())
    print(f"path length {length:.1f} m, start-to-end {np.linalg.norm(xyz[-1] - xyz[0]):.1f} m")

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_odometry import plot_trajectory
    plot_trajectory(xyz, out / "trajectory.png")

    (out / "summary.json").write_text(json.dumps({
        "input": args.input, "method": "ouster-sdk LIO (lidar-inertial)", "frames": n,
        "seconds": round(elapsed, 2), "hz": round(n / elapsed, 2),
        "path_length_m": round(length, 2),
        "start_to_end_m": round(float(np.linalg.norm(xyz[-1] - xyz[0])), 2),
        "config": {"min_range": cfg.min_range, "max_range": cfg.max_range, "voxel_size": cfg.voxel_size},
    }, indent=2))
    print(f"wrote {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
