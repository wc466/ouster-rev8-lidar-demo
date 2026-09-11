#!/usr/bin/env python3
"""GPS-denied navigation with OSM building landmarks.

  1. Align lidar-inertial odometry to GPS using only the first N seconds of
     motion (position + heading). GPS is then switched off.
  2. Every `stride` frames, extract facade points from the odometry submap,
     predict the global pose from odometry, and correct it by matching the
     facades to OSM building outlines (2D point-to-line ICP).
  3. Online result: odometry with the running correction (a simple filter).
     Batch result: a 2D pose graph over odometry relative motion plus the
     accepted landmark matches as absolute constraints (a smoother).
"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from georef import LocalFrame
from landmark_match import FacadeMatcher, pose_graph_2d, rot2, wrap
from osm3d import BlockModel
from rev8_source import Rev8Source
from trajectory_io import read_tum, write_tum


def rigid_2d(src, dst):
    ms, md = src.mean(axis=0), dst.mean(axis=0)
    U, _, Vt = np.linalg.svd((src - ms).T @ (dst - md))
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1; R = Vt.T @ U.T
    return R, md - R @ ms


def compose(a, b):
    """SE(2) a ∘ b as (x, y, yaw) arrays."""
    R = rot2(a[2])
    return np.array([*(a[:2] + R @ b[:2]), wrap(a[2] + b[2])])


def inverse(a):
    R = rot2(-a[2])
    return np.array([*(-(R @ a[:2])), -a[2]])


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input"); p.add_argument("--odometry", required=True, help="TUM from run_lio / run_odometry")
    p.add_argument("--gps", default="output/rev7/gps_track.csv"); p.add_argument("--osm", default="output/rev7/osm_sf.json")
    p.add_argument("--gps-summary", default="output/rev7/gps_summary.json")
    p.add_argument("-o", "--output-dir", default="output/rev7/landmark")
    p.add_argument("--align-seconds", type=float, default=10.0)
    p.add_argument("--align-min-dist", type=float, default=150.0, help="extend the GPS window until this much travel; 1 Hz DGPS at 2-3 m needs ~150 m to fix heading to <1 deg")
    p.add_argument("--stride", type=int, default=20); p.add_argument("--window", type=int, default=20)
    p.add_argument("--frame-step", type=int, default=2, help="use every Nth frame inside a window")
    p.add_argument("--z-min", type=float, default=1.0); p.add_argument("--z-max", type=float, default=8.0)
    p.add_argument("--max-range", type=float, default=35.0); p.add_argument("--voxel", type=float, default=0.5)
    p.add_argument("--gain", type=float, default=1.0); p.add_argument("--max-rms", type=float, default=2.5, help="OSM outlines are 1-3 m digitisation; ~1.5 m rms is a good match")
    p.add_argument("--min-inliers", type=int, default=150); p.add_argument("--min-obs", type=float, default=0.1)
    p.add_argument("--gate-xy", type=float, nargs=2, default=(1.5, 0.05), metavar=("M", "FRAC"),
                   help="innovation gate on position: M + FRAC * distance travelled since the last accepted match")
    p.add_argument("--gate-yaw", type=float, nargs=2, default=(1.0, 2.0), metavar=("DEG", "DEG_PER_KM"),
                   help="innovation gate on yaw: DEG + DEG_PER_KM * km travelled since the last accepted match")
    p.add_argument("--min-motion", type=float, default=3.0, help="skip windows with less odometry motion than this since the last match (m)")
    args = p.parse_args()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)

    g = json.load(open(args.gps_summary)); frame = LocalFrame(g["lat0"], g["lon0"])
    model = BlockModel(args.osm, frame); print(model.summary())
    matcher = FacadeMatcher(model, min_inliers=args.min_inliers, prior_sigma_xy=6.0, prior_sigma_yaw=np.radians(4.0))

    ts, poses = read_tum(args.odometry); ts = np.asarray(ts); t = ts - ts[0]
    xyz = np.array([q[:3, 3] for q in poses]); yaw = np.array([np.arctan2(q[1, 0], q[0, 0]) for q in poses])
    odo2 = np.column_stack([xyz[:, :2], yaw])
    N = len(poses)

    gps = np.loadtxt(args.gps, delimiter=",", skiprows=1); gt, gen, spd = gps[:, 1], gps[:, 4:6], gps[:, 6]
    k_of_gps = np.clip(np.searchsorted(t, gt), 0, N - 1)          # odometry index at each GPS frame time
    moving = np.flatnonzero(spd > 1.0); t0 = gt[moving[0]]
    win = moving[gt[moving] <= t0 + args.align_seconds]
    travelled = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(gen[moving], axis=0), axis=1))])
    need = moving[travelled >= args.align_min_dist]
    if len(need) and need[0] > win[-1]:
        win = moving[moving <= need[0]]
    R0, tr0 = rigid_2d(odo2[k_of_gps[win], :2], gen[win]); th0 = np.arctan2(R0[1, 0], R0[0, 0])
    T0 = np.array([tr0[0], tr0[1], th0])
    first_free = int(k_of_gps[win[-1]]) + 1
    print(f"aligned on {len(win)} GPS frames (t={t0:.1f}..{gt[win[-1]]:.1f} s, >= {args.align_min_dist:.0f} m travelled); GPS off from frame {first_free}")

    source = Rev8Source(args.input, min_range=1.0, max_range=args.max_range, with_rgb=False)

    def facade_points(k):
        """Facade points from frames [k, k+window) expressed in odometry frame k (2D)."""
        base = odo2[k]; Rb = rot2(-base[2]); pts = []
        for i in range(k, min(k + args.window, N), args.frame_step):
            fr = source.frame(i); q = poses[i]
            pw = fr.points @ q[:3, :3].T + q[:3, 3]
            zrel = pw[:, 2] - q[2, 3]
            keep = (zrel >= args.z_min) & (zrel <= args.z_max)
            pts.append((pw[keep, :2] - base[:2]) @ Rb.T)
        if not pts:
            return np.zeros((0, 2))
        P = np.concatenate(pts)
        key = np.floor(P / args.voxel).astype(np.int64)
        _, idx = np.unique(key[:, 0] * 1_000_003 + key[:, 1], return_index=True)
        return P[idx]

    C = np.zeros(3)                       # running correction: global = C ∘ T0 ∘ odo
    online = np.zeros((N, 3)); absolute = []; abs_info = []; log = []
    odo_dist = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(odo2[:, :2], axis=0), axis=1))])
    last_accept_k = first_free
    started = time.perf_counter()
    for k in tqdm(range(0, N, args.stride), unit="win", desc="landmark"):
        pred_k = compose(C, compose(T0, odo2[k]))
        for i in range(k, min(k + args.stride, N)):
            online[i] = compose(C, compose(T0, odo2[i]))
        if k < first_free:
            continue
        since = odo_dist[k] - odo_dist[last_accept_k]
        if since < args.min_motion:
            continue   # stationary: the scene is unchanged, a new match adds no information
        local = facade_points(k)
        r = matcher.match(local, pred_k)
        # Odometry drift is a small fraction of distance travelled, so a
        # legitimate correction is bounded by how far we have gone unchecked.
        gate_ok = (np.hypot(r.delta[0], r.delta[1]) <= args.gate_xy[0] + args.gate_xy[1] * since
                   and abs(r.delta[2]) <= np.radians(args.gate_yaw[0] + args.gate_yaw[1] * since / 1000.0))
        accept = r.converged and r.rms <= args.max_rms and r.inliers >= args.min_inliers and r.observability >= args.min_obs and gate_ok
        log.append((k, float(t[k]), len(local), r.inliers, r.rms, r.observability, *r.delta, int(accept)))
        if accept:
            delta = r.delta * args.gain
            corrected = np.array([pred_k[0] + delta[0], pred_k[1] + delta[1], wrap(pred_k[2] + delta[2])])
            C = compose(corrected, inverse(compose(T0, odo2[k])))
            for i in range(k, min(k + args.stride, N)):
                online[i] = compose(C, compose(T0, odo2[i]))
            absolute.append((k, corrected, float(min(r.inliers / 400.0, 1.0))))
            abs_info.append(r.info)
            last_accept_k = k
    elapsed = time.perf_counter() - started
    acc = sum(l[-1] for l in log)
    print(f"{len(log)} windows, {acc} accepted matches ({100 * acc / max(len(log), 1):.0f}%), {elapsed:.0f}s")
    np.savetxt(out / "match_log.csv", np.array(log), delimiter=",", fmt="%.4f",
               header="frame,t_s,wall_pts,inliers,rms_m,observability,dx,dy,dyaw,accepted", comments="")

    np.savez_compressed(out / "constraints.npz", online=online, odo2=odo2, xyz=xyz, ts=ts, T0=T0,
                        abs_idx=np.array([a[0] for a in absolute], dtype=int), abs_pose=np.array([a[1] for a in absolute]),
                        abs_w=np.array([a[2] for a in absolute]), abs_info=np.array(abs_info))
    rel = []
    for i in range(N - 1):
        d = odo2[i + 1, :2] - odo2[i, :2]; Rl = rot2(-odo2[i, 2])
        rel.append((i, i + 1, np.array([*(Rl @ d), wrap(odo2[i + 1, 2] - odo2[i, 2])])))
    print("solving batch pose graph ...", end=" ", flush=True)
    t1 = time.perf_counter()
    batch = pose_graph_2d(rel, absolute, online.copy(), abs_info=abs_info)
    print(f"done in {time.perf_counter() - t1:.0f}s")

    def to_tum(path, P):
        out_poses = []
        for i in range(N):
            M = np.eye(4); M[:2, :2] = rot2(P[i, 2]); M[:2, 3] = P[i, :2]; M[2, 3] = xyz[i, 2]
            out_poses.append(M)
        write_tum(path, out_poses, ts.tolist())
    to_tum(out / "trajectory_online_tum.txt", online); to_tum(out / "trajectory_batch_tum.txt", batch)
    lio_aligned = np.array([compose(T0, o) for o in odo2]); to_tum(out / "trajectory_odometry_aligned_tum.txt", lio_aligned)

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    fig, ax = plt.subplots(figsize=(17, 8))
    ax.add_collection(PolyCollection([b.polygon for b in model.buildings], facecolors="#c9ccd4", edgecolors="none"))
    ax.plot(gen[:, 0], gen[:, 1], color="black", lw=2.4, label="GPS (1 Hz DGPS)")
    ax.plot(lio_aligned[:, 0], lio_aligned[:, 1], color="tab:blue", lw=1.3, label="odometry only (aligned on first 10 s)")
    ax.plot(online[:, 0], online[:, 1], color="tab:orange", lw=1.3, label="+ landmark matching (online filter)")
    ax.plot(batch[:, 0], batch[:, 1], color="tab:green", lw=1.6, label="+ landmark matching (batch pose graph)")
    ak = np.array([a[0] for a in absolute], dtype=int)
    if len(ak):
        ax.scatter(batch[ak, 0], batch[ak, 1], s=10, color="tab:green", zorder=5)
    ax.set_xlim(gen[:, 0].min() - 120, gen[:, 0].max() + 120); ax.set_ylim(gen[:, 1].min() - 120, gen[:, 1].max() + 120)
    ax.set_aspect("equal"); ax.legend(loc="upper right"); ax.set_xlabel("east [m]"); ax.set_ylabel("north [m]")
    ax.set_title("GPS-denied navigation with OSM building landmarks (San Francisco loop)")
    fig.tight_layout(); fig.savefig(out / "landmark_nav.png", dpi=120)
    json.dump({"windows": len(log), "accepted": int(acc), "align_seconds": args.align_seconds, "gps_off_from_frame": first_free,
               "params": vars(args)}, open(out / "summary.json", "w"), indent=2, default=str)
    print(f"wrote {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
