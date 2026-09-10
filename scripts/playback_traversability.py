#!/usr/bin/env python3
"""Frame-by-frame traversability playback as a video.

Each output frame shows the forward panorama, its CLIPSeg labels, and an
ego-centred, heading-aligned traversability window built *causally* from the
keyframes seen so far -- what the vehicle would know at that moment, not the
finished map.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mapping import tonemap  # noqa: E402
from ouster.sdk.core import destagger  # noqa: E402
from rev8_source import Rev8Source  # noqa: E402
from semantic import DEFAULT_CLASSES, PanoramaSegmenter  # noqa: E402
from trajectory_io import read_tum  # noqa: E402
from traversability import VoxelVoteMap  # noqa: E402


def forward_column(source: Rev8Source, poses, index: int, span: int = 10) -> int:
    """Panorama column that faces the direction of travel.

    The sensor's azimuth-zero is wherever it was bolted; the velocity vector
    expressed in the sensor frame says which way is forward.
    """
    a, b = max(index - span, 0), min(index + span, len(poses) - 1)
    v_world = poses[b][:3, 3] - poses[a][:3, 3]
    v_sensor = poses[index][:3, :3].T @ v_world
    az = np.arctan2(v_sensor[1], v_sensor[0])
    xyz = source.destaggered_xyz(index)
    mid = xyz[xyz.shape[0] // 3: 2 * xyz.shape[0] // 3]
    col_az = np.nanmedian(np.arctan2(mid[..., 1], mid[..., 0]), axis=0)
    diff = np.angle(np.exp(1j * (col_az - az)))
    return int(np.nanargmin(np.abs(diff)))


def heading_xy(poses, k: int, span: int = 5, fallback=None) -> np.ndarray:
    a, b = max(k - span, 0), min(k + span, len(poses) - 1)
    v = (poses[b][:2, 3] - poses[a][:2, 3])
    n = np.linalg.norm(v)
    if n < 0.5 and fallback is not None:
        return fallback
    return v / max(n, 1e-9)


def ego_window(grid, origin, cell, centre_xy, fwd, half: float, ahead_bias: float, res: float):
    """Resample a world grid into a heading-aligned ego window (forward = up)."""
    left = np.array([-fwd[1], fwd[0]])
    u = np.arange(half + ahead_bias, -half + ahead_bias, -res)     # forward, top row first
    v = np.arange(-half, half, res)                                  # left -> right
    U, V = np.meshgrid(u, v, indexing="ij")
    world = centre_xy + U[..., None] * fwd + V[..., None] * (-left)
    ij = np.floor((world - origin) / cell).astype(np.int64)
    h, w = grid.shape
    ok = (ij[..., 0] >= 0) & (ij[..., 0] < w) & (ij[..., 1] >= 0) & (ij[..., 1] < h)
    out = np.full(U.shape, np.nan, np.float32)
    out[ok] = grid[ij[..., 1][ok], ij[..., 0][ok]]
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input")
    p.add_argument("--trajectory", required=True)
    p.add_argument("-o", "--output", default=None, help="mp4 path")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=None)
    p.add_argument("--stride", type=int, default=5)
    p.add_argument("--fps", type=int, default=6)
    p.add_argument("--quality", type=int, default=5, help="imageio 0-10; 5 is ~100 MB for a 20 min drive")
    p.add_argument("--window", type=float, default=40.0, help="ego half-width, metres")
    p.add_argument("--max-range", type=float, default=40.0)
    p.add_argument("--min-conf", type=float, default=0.35)
    p.add_argument("--voxel", type=float, default=0.3)
    p.add_argument("--cell", type=float, default=0.3, help="keep >= --voxel or the ego window gets lattice holes")
    p.add_argument("--exposure", type=float, default=None)
    args = p.parse_args()

    traj = Path(args.trajectory)
    out = Path(args.output or traj.parent / "playback.mp4")
    source = Rev8Source(args.input, max_range=args.max_range, with_rgb=False)
    ts, poses = read_tum(str(traj))
    ts = np.asarray(ts)
    end = len(source) if args.end is None else min(args.end, len(source))

    exposure = args.exposure
    if exposure is None and (traj.parent / "summary.json").exists():
        exposure = json.loads((traj.parent / "summary.json").read_text()).get("hdr_exposure")
    if exposure is None:
        exposure = source.sample_exposure()

    seg = PanoramaSegmenter(source.sensor_info, DEFAULT_CLASSES)
    scores = seg.traversability
    sky = [i for i, c in enumerate(seg.classes) if not c.is_surface]
    vote_map = VoxelVoteMap(len(seg.classes), voxel_size=args.voxel)

    k0 = int(np.argmin(np.abs(ts - source.frame(args.start).ts)))
    fcol = forward_column(source, poses, k0)
    w = source.width
    shift = w // 2 - fcol
    crop = slice(w // 4, 3 * w // 4)
    print(f"forward column {fcol}; exposure {exposure:.2f}; frames {args.start}..{end} step {args.stride}")

    import imageio.v2 as imageio
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    tab = plt.get_cmap("tab10")
    class_cmap = ListedColormap([tab(i) for i in range(len(seg.classes))])
    trav_cmap = plt.get_cmap("RdYlGn").copy()
    trav_cmap.set_bad("black")

    fig = plt.figure(figsize=(16, 9), facecolor="black")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.55, 1], height_ratios=[1, 1], wspace=0.03, hspace=0.06,
                          left=0.01, right=0.99, top=0.95, bottom=0.02)
    ax_rgb, ax_seg, ax_map = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[:, 1])
    for ax in (ax_rgb, ax_seg, ax_map):
        ax.set_axis_off()
    blank = np.zeros((source.height, w // 2, 3), np.uint8)
    im_rgb = ax_rgb.imshow(blank, aspect="auto")
    im_seg = ax_seg.imshow(blank, aspect="auto")
    n_px = int(2 * args.window / args.cell)
    im_map = ax_map.imshow(np.full((n_px, n_px), np.nan), cmap=trav_cmap, vmin=0, vmax=1,
                           extent=(-args.window, args.window, -args.window + args.window / 2, args.window + args.window / 2),
                           interpolation="nearest")
    (path_line,) = ax_map.plot([], [], color="white", lw=1.2, alpha=0.8)
    ax_map.plot([0], [0], marker=(3, 0, 0), color="cyan", markersize=14)
    ax_map.set_xlim(-args.window, args.window)
    ax_map.set_ylim(-args.window / 2, 1.5 * args.window)
    title = fig.suptitle("", color="white", fontsize=12)
    ax_rgb.set_title("forward panorama", color="white", fontsize=10)
    legend = " ".join(f"{i}:{c.prompt}" for i, c in enumerate(seg.classes))
    ax_seg.set_title(legend, color="white", fontsize=8)
    ax_map.set_title(f"ego traversability, {2 * args.window:.0f} m window, forward up", color="white", fontsize=10)

    writer = imageio.get_writer(str(out), fps=args.fps, codec="libx264", quality=args.quality, macro_block_size=8)
    fwd = np.array([1.0, 0.0])
    history: list[np.ndarray] = []
    indices = range(args.start, end, args.stride)

    for i in tqdm(indices, unit="kf", desc="playback"):
        frame = source.frame(i)
        k = int(np.argmin(np.abs(ts - frame.ts)))
        if abs(ts[k] - frame.ts) > 0.06:
            continue
        pose = poses[k]

        rgb8 = (tonemap(source.destaggered_rgb(i), exposure) * 255).astype(np.uint8)
        cls_raw, conf_raw = seg.segment(rgb8)

        rng = source._source[i].valid_frames()[0].field("RANGE")
        valid = (rng >= source.min_range * 1000) & (rng <= source.max_range * 1000)
        cls = cls_raw[valid].astype(np.int64)
        conf = conf_raw[valid].astype(np.float32)
        keep = (conf >= args.min_conf) & ~np.isin(cls, sky)
        world = frame.points[keep] @ pose[:3, :3].T + pose[:3, 3]
        vote_map.add(world, cls[keep], conf[keep])
        xy = pose[:2, 3]
        if len(history) % 10 == 0:
            vote_map.prune(xy, 4 * args.window)

        fwd = heading_xy(poses, k, fallback=fwd)
        history.append(xy.copy())
        lo, hi = xy - 2 * args.window, xy + 2 * args.window
        grid, origin, cell, _ = vote_map.topdown(scores, cell=args.cell, bounds=(lo, hi))
        ego = ego_window(grid, origin, cell, xy, fwd, args.window, args.window / 2, args.cell)

        cls_img = destagger(source.sensor_info, cls_raw)
        rgb_v = np.roll(rgb8, shift, axis=1)[:, crop]
        seg_rgba = class_cmap(np.roll(cls_img, shift, axis=1)[:, crop].astype(np.int64))[..., :3]
        overlay = (0.45 * rgb_v / 255.0 + 0.55 * seg_rgba)

        im_rgb.set_data(rgb_v)
        im_seg.set_data(overlay)
        im_map.set_data(ego)
        left = np.array([-fwd[1], fwd[0]])
        hist = np.array(history[-400:]) - xy
        path_line.set_data(-(hist @ left), hist @ fwd)
        title.set_text(f"frame {i}   t = {frame.ts - ts[0]:6.1f} s   keyframes fused: {len(history)}")

        fig.canvas.draw()
        writer.append_data(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())

    writer.close()
    plt.close(fig)
    print(f"wrote {out} ({len(history)} frames at {args.fps} fps)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
