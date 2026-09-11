#!/usr/bin/env python3
"""Evaluate odometry trajectories against the GPS track.

Two alignments are reported:
  * GPS-denied scenario: align only on the first N seconds of *motion*
    (position + heading), then measure how error grows with distance.
  * Full-trajectory ATE after a rigid 2D alignment (evo-style), for reference.
Odometry is 3D; GPS is 2D, so errors are horizontal.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from trajectory_io import read_tum, write_tum

ALIGN_MIN_DIST_M = 150.0


def rigid_2d(src: np.ndarray, dst: np.ndarray):
    """Least-squares rotation+translation (no scale) taking src onto dst."""
    ms, md = src.mean(axis=0), dst.mean(axis=0)
    H = (src - ms).T @ (dst - md)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1; R = Vt.T @ U.T
    return R, md - R @ ms


def load_traj(path: str, gps_t: np.ndarray):
    ts, poses = read_tum(path)
    t = np.asarray(ts) - ts[0]
    xyz = np.array([p[:3, 3] for p in poses])
    # sample odometry at GPS frame times (both are per-frame at 10 Hz; match by nearest)
    k = np.clip(np.searchsorted(t, gps_t), 0, len(t) - 1)
    return xyz[k], t[k]


def evaluate(name: str, xy: np.ndarray, gps: np.ndarray, moving: np.ndarray, gps_t: np.ndarray, align_s: float,
             no_align: bool = False):
    # GPS-denied: align on the first align_s seconds of motion
    mv = np.flatnonzero(moving)
    t0 = gps_t[mv[0]]
    win = mv[gps_t[mv] <= t0 + align_s]
    # a 1 Hz GPS over a short, curved start cannot fix heading; extend until
    # the window spans enough travel to do so
    travelled = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(gps[mv], axis=0), axis=1))])
    need = mv[travelled >= ALIGN_MIN_DIST_M]
    if len(need) and need[0] > win[-1]:
        win = mv[mv <= need[0]]
    if no_align:
        al = xy.copy()
    else:
        R, tr = rigid_2d(xy[win], gps[win])
        al = xy @ R.T + tr
    err = np.linalg.norm(al - gps, axis=1)
    dist = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(gps, axis=0), axis=1))])
    end = err[-1]
    # drift per km: robust slope of error vs distance travelled, after the alignment window
    after = dist > dist[win[-1]] + 50
    slope = np.polyfit(dist[after], err[after], 1)[0] if after.sum() > 10 else np.nan
    # full ATE (rigid 2D alignment on everything)
    Rf, tf = rigid_2d(xy, gps); alf = xy @ Rf.T + tf
    ate = np.linalg.norm(alf - gps, axis=1)
    return {
        "name": name,
        "align_window_s": align_s, "align_frames": int(len(win)), "align_span_s": round(float(gps_t[win[-1]] - gps_t[win[0]]), 1),
        "gps_denied": {"end_error_m": round(float(end), 2), "max_error_m": round(float(err.max()), 2),
                       "median_error_m": round(float(np.median(err)), 2),
                       "drift_m_per_km": round(float(slope * 1000), 2)},
        "ate_full_alignment": {"rmse_m": round(float(np.sqrt(np.mean(ate ** 2))), 2),
                               "median_m": round(float(np.median(ate)), 2), "max_m": round(float(ate.max()), 2)},
    }, al, err, dist


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gps", default="output/rev7/gps_track.csv")
    p.add_argument("--run", action="append", required=True, metavar="NAME:TUM")
    p.add_argument("--align-seconds", type=float, default=10.0)
    p.add_argument("--no-align", action="store_true",
                   help="trajectories are already in the GPS ENU frame (e.g. from rev7_landmark_nav); score them as-is")
    p.add_argument("--gps-shift", type=float, default=-0.9,
                   help="seconds added to GPS timestamps; the sensor embeds the latest NMEA sentence, "
                        "which lags ~0.9 s on this recording (found by minimising ATE over the shift)")
    p.add_argument("-o", "--output-dir", default="output/rev7/eval")
    args = p.parse_args()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)

    g = np.loadtxt(args.gps, delimiter=",", skiprows=1)
    # score only at genuine fix epochs (positions are held between 1 Hz
    # updates) and undo the embedding latency
    new_fix = np.r_[True, (np.diff(g[:, 4:6], axis=0) != 0).any(axis=1)]
    g = g[new_fix]
    gps_t, gps_en, spd = g[:, 1] + args.gps_shift, g[:, 4:6], g[:, 6]
    moving = spd > 1.0
    print(f"{len(g)} GPS fix epochs, time shift {args.gps_shift:+.1f} s")

    results, curves = [], []
    for spec in args.run:
        name, tum = spec.split(":", 1)
        xyz, _ = load_traj(tum, gps_t)
        r, al, err, dist = evaluate(name, xyz[:, :2], gps_en, moving, gps_t, args.align_seconds, args.no_align)
        results.append(r); curves.append((name, al, err, dist))
        # GPS-denied-aligned trajectory in ENU, for overlays
        aligned = []
        for i in range(len(al)):
            M = np.eye(4); M[:2, 3] = al[i]; M[2, 3] = xyz[i, 2]; aligned.append(M)
        slug = "".join(ch if ch.isalnum() else "_" for ch in name.lower()).strip("_")
        write_tum(out / f"aligned_{slug}_tum.txt", aligned, gps_t.tolist())
        gd, at = r["gps_denied"], r["ate_full_alignment"]
        print(f"{name:34s} GPS-denied: end {gd['end_error_m']:6.2f} m  max {gd['max_error_m']:6.2f} m  median {gd['median_error_m']:5.2f} m  "
              f"drift {gd['drift_m_per_km']:6.2f} m/km | ATE rmse {at['rmse_m']:5.2f} m max {at['max_m']:5.2f} m")
    (out / "evaluation.json").write_text(json.dumps(results, indent=2))

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(18, 8), gridspec_kw={"width_ratios": [1.3, 1]})
    axes[0].plot(gps_en[:, 0], gps_en[:, 1], color="black", lw=2.2, label="GPS (1 Hz DGPS)", zorder=1)
    cols = ["tab:blue", "tab:red", "tab:green", "tab:purple"]
    for (name, al, err, dist), c in zip(curves, cols):
        axes[0].plot(al[:, 0], al[:, 1], color=c, lw=1.3, label=name, alpha=0.9)
        axes[1].plot(dist, err, color=c, lw=1.3, label=name)
    axes[0].set_aspect("equal"); axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[0].set_title("trajectories scored in their own GPS-primed frame" if args.no_align else
                      f"GPS prime: first {results[0]['align_span_s']:.0f} s / ~{ALIGN_MIN_DIST_M:.0f} m of motion, GPS-denied after")
    axes[0].set_xlabel("east [m]"); axes[0].set_ylabel("north [m]")
    axes[1].set_xlabel("distance travelled [m]"); axes[1].set_ylabel("horizontal error vs GPS [m]"); axes[1].grid(alpha=0.3); axes[1].legend()
    axes[1].set_title(f"horizontal error vs 1 Hz DGPS (latency {args.gps_shift:+.1f} s corrected; GPS itself ~2 m)")
    fig.tight_layout(); fig.savefig(out / "evaluation.png", dpi=120)
    print(f"wrote {out}/evaluation.png, evaluation.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
