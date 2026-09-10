#!/usr/bin/env python3
"""Run KISS-ICP odometry over an Ouster Rev8 OSF recording.

Writes a TUM and KITTI trajectory, a trajectory plot, and optionally a coloured
metric point cloud suitable for seeding 3D Gaussian Splatting.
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

from mapping import VoxelColorMap, tonemap  # noqa: E402
from odometry import LidarOdometry  # noqa: E402
from rev8_source import Rev8Source  # noqa: E402
from trajectory_io import write_kitti, write_tum  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", help="OSF recording")
    p.add_argument("-o", "--output-dir", default="output")
    p.add_argument("--max-frames", type=int, default=None,
                   help="stop after N frames (for quick trials)")
    p.add_argument("--min-range", type=float, default=1.0)
    p.add_argument("--max-range", type=float, default=100.0)
    p.add_argument("--voxel-size", type=float, default=None,
                   help="ICP local map voxel size; defaults to max_range/100")
    p.add_argument("--no-deskew", action="store_true")
    p.add_argument("--no-map", action="store_true",
                   help="skip the coloured map (odometry only, much less memory)")
    p.add_argument("--map-voxel", type=float, default=0.15,
                   help="voxel size of the exported coloured cloud, in metres")
    p.add_argument("--map-stride", type=int, default=3,
                   help="add every Nth frame to the map")
    p.add_argument("--map-max-range", type=float, default=60.0,
                   help="drop distant returns from the map; they are sparse and noisy")
    p.add_argument("--exposure", type=float, default=None,
                   help="fixed HDR exposure divisor; sampled from the recording if unset")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    source = Rev8Source(
        args.input,
        min_range=args.min_range,
        max_range=args.max_range,
        with_rgb=not args.no_map,
    )
    odom = LidarOdometry(
        max_range=args.max_range,
        min_range=args.min_range,
        voxel_size=args.voxel_size,
        deskew=not args.no_deskew,
    )
    colour_map = None if args.no_map else VoxelColorMap(voxel_size=args.map_voxel)

    total = len(source) if args.max_frames is None else min(args.max_frames, len(source))
    print(f"{args.input}")
    print(f"  {source.height}x{source.width}, {len(source)} frames, processing {total}")
    print(f"  icp voxel {odom.config.mapping.voxel_size:.2f} m, "
          f"range [{args.min_range}, {args.max_range}] m, "
          f"deskew {not args.no_deskew}")

    exposure = None
    if colour_map is not None:
        exposure = args.exposure or source.sample_exposure()
        print(f"  hdr exposure divisor {exposure:.2f}")

    timestamps: list[float] = []
    started = time.perf_counter()

    for frame in tqdm(source, total=total, unit="scan", desc="odometry"):
        if args.max_frames is not None and frame.index >= args.max_frames:
            break

        pose = odom.process(frame.points, frame.timestamps)
        timestamps.append(frame.ts)

        if colour_map is not None and frame.index % args.map_stride == 0:
            near = np.linalg.norm(frame.points, axis=1) <= args.map_max_range
            pts = frame.points[near]
            if len(pts) == 0:
                continue
            world = pts @ pose[:3, :3].T + pose[:3, 3]
            colour_map.add(world, tonemap(frame.rgb[near], exposure))

    elapsed = time.perf_counter() - started
    n = len(odom.poses)
    print(f"\nregistered {n} scans in {elapsed:.1f}s ({n / elapsed:.1f} Hz)")

    write_tum(out / "trajectory_tum.txt", odom.poses, timestamps)
    write_kitti(out / "trajectory_kitti.txt", odom.poses)

    xyz = np.array([p[:3, 3] for p in odom.poses])
    length = odom.path_length()
    drift = float(np.linalg.norm(xyz[-1] - xyz[0]))
    print(f"path length {length:.1f} m, start-to-end distance {drift:.1f} m")

    plot_trajectory(xyz, out / "trajectory.png")

    summary = {
        "input": args.input,
        "frames": n,
        "seconds": round(elapsed, 2),
        "hz": round(n / elapsed, 2),
        "path_length_m": round(length, 2),
        "start_to_end_m": round(drift, 2),
        "config": {
            "min_range": args.min_range,
            "max_range": args.max_range,
            "icp_voxel_size": odom.config.mapping.voxel_size,
            "deskew": not args.no_deskew,
        },
    }

    if colour_map is not None:
        count = colour_map.write_ply(str(out / "map_colored.ply"))
        summary["map_points"] = count
        summary["map_voxel_m"] = args.map_voxel
        summary["hdr_exposure"] = round(exposure, 3)
        print(f"coloured map: {count:,} points -> {out / 'map_colored.ply'}")

    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"wrote {out}/")
    return 0


def plot_trajectory(xyz: np.ndarray, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    axes[0].plot(xyz[:, 0], xyz[:, 1], lw=1.2)
    axes[0].scatter([xyz[0, 0]], [xyz[0, 1]], c="tab:green", s=45, zorder=3, label="start")
    axes[0].scatter([xyz[-1, 0]], [xyz[-1, 1]], c="tab:red", s=45, zorder=3, label="end")
    axes[0].set_aspect("equal")
    axes[0].set_xlabel("x [m]")
    axes[0].set_ylabel("y [m]")
    axes[0].set_title("top-down trajectory")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(np.arange(len(xyz)), xyz[:, 2], lw=1.2, color="tab:purple")
    axes[1].set_xlabel("frame")
    axes[1].set_ylabel("z [m]")
    axes[1].set_title("height over time")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
