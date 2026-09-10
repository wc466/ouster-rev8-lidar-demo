#!/usr/bin/env python3
"""Compare two odometry runs of the same recording (e.g. lidar-only vs
lidar-inertial): frame-for-frame separation, per-segment road residuals,
elevation profiles, and a summary table.

Each run needs its own georeference outputs (georef_transform.json and
dist_to_road.npy from georeference.py) so both are pinned to the same anchors.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from georef import OdomToWorld  # noqa: E402
from trajectory_io import read_tum  # noqa: E402


def load(spec: str):
    name, d = spec.split(":")
    d = Path(d)
    ts, poses = read_tum(str(d / "trajectory_tum.txt"))
    xyz = np.array([q[:3, 3] for q in poses])
    world = OdomToWorld(str(d / "georef_transform.json"))
    enu = world.to_enu(xyz)
    dist = np.load(d / "dist_to_road.npy") if (d / "dist_to_road.npy").exists() else None
    georef = json.loads((d / "georeference.json").read_text()) if (d / "georeference.json").exists() else {}
    summary = json.loads((d / "summary.json").read_text()) if (d / "summary.json").exists() else {}
    return {"name": name, "t": np.asarray(ts) - ts[0], "xyz": xyz, "enu": enu, "dist": dist,
            "georef": georef, "summary": summary}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", action="append", required=True, metavar="NAME:DIR", help="exactly two")
    p.add_argument("-o", "--output-dir", required=True)
    args = p.parse_args()
    if len(args.run) != 2:
        p.error("give exactly two --run")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    a, b = (load(s) for s in args.run)
    n = min(len(a["t"]), len(b["t"]))
    if not np.allclose(a["t"][:n], b["t"][:n], atol=0.02):
        print("warning: timestamps differ; comparing by index")

    # In the shared geo frame both are pinned at the anchors; the separation
    # in between is the sum of their independent drifts.
    sep_xy = np.linalg.norm(a["enu"][:n, :2] - b["enu"][:n, :2], axis=1)
    sep_z = (a["enu"][:n, 2] - a["enu"][0, 2]) - (b["enu"][:n, 2] - b["enu"][0, 2])

    rows = []
    for r in (a, b):
        g = r["georef"]
        rows.append({
            "run": r["name"],
            "hz": r["summary"].get("hz"),
            "path_length_m": r["summary"].get("path_length_m"),
            "span_ratio": g.get("span_ratio"),
            "levelling_tilt_deg": g.get("levelling_tilt_deg"),
            "road_median_m": (g.get("dist_to_nearest_road_m") or {}).get("median"),
            "road_p90_m": (g.get("dist_to_nearest_road_m") or {}).get("p90"),
            "road_max_m": (g.get("dist_to_nearest_road_m") or {}).get("max"),
            "dem_residual_rms_m": (g.get("dem") or {}).get("residual_rms_m"),
            "odom_net_z_m": (g.get("dem") or {}).get("odom_net_change_m"),
        })
    comparison = {
        "frames_compared": int(n),
        "xy_separation_m": {"mean": round(float(sep_xy.mean()), 2), "p90": round(float(np.percentile(sep_xy, 90)), 2),
                            "max": round(float(sep_xy.max()), 2), "at_frame": int(sep_xy.argmax())},
        "z_separation_m": {"max_abs": round(float(np.abs(sep_z).max()), 2), "end": round(float(sep_z[n - 1]), 2)},
        "runs": rows,
    }
    (out / "comparison.json").write_text(json.dumps(comparison, indent=2))

    print(f"{'run':28s} {'Hz':>5s} {'path m':>8s} {'span':>7s} {'tilt°':>6s} {'road med':>9s} {'road p90':>9s} {'road max':>9s} {'DEM rms':>8s} {'net z':>7s}")
    for r in rows:
        f = lambda v, w=".2f": ("-" if v is None else format(v, w))
        print(f"{r['run']:28s} {f(r['hz'], '.1f'):>5s} {f(r['path_length_m'], '.0f'):>8s} {f(r['span_ratio'], '.4f'):>7s} "
              f"{f(r['levelling_tilt_deg']):>6s} {f(r['road_median_m']):>9s} {f(r['road_p90_m']):>9s} {f(r['road_max_m']):>9s} "
              f"{f(r['dem_residual_rms_m']):>8s} {f(r['odom_net_z_m'], '+.1f'):>7s}")
    print(f"\nxy separation between runs (both anchored): mean {sep_xy.mean():.2f} m, p90 {np.percentile(sep_xy, 90):.2f} m, "
          f"max {sep_xy.max():.2f} m at frame {sep_xy.argmax()}")
    print(f"z separation: max |{np.abs(sep_z).max():.2f}| m, end {sep_z[n - 1]:+.2f} m")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(15, 12))
    t = a["t"][:n]
    axes[0].plot(t, sep_xy, color="tab:purple", lw=1.2)
    axes[0].set_ylabel("xy separation [m]")
    axes[0].set_title(f"{a['name']} vs {b['name']}: horizontal separation (both pinned at the anchors)")
    axes[0].grid(alpha=0.3)

    if a["dist"] is not None and b["dist"] is not None:
        win = 300
        for r, c in ((a, "tab:blue"), (b, "tab:red")):
            d = r["dist"]
            roll = np.convolve(d, np.ones(win) / win, mode="same")
            axes[1].plot(r["t"][:len(roll)], roll, color=c, lw=1.4, label=f"{r['name']} (30 s mean)")
        axes[1].set_ylabel("distance to nearest road [m]")
        axes[1].set_title("nearest drivable OSM road (centerline; lane offset + digitisation ~ a few metres)")
        axes[1].legend()
        axes[1].grid(alpha=0.3)

    for r, c in ((a, "tab:blue"), (b, "tab:red")):
        z = r["enu"][:, 2] - r["enu"][0, 2]
        axes[2].plot(r["t"], z, color=c, lw=1.4, label=r["name"])
    axes[2].set_ylabel("z relative to start [m]")
    axes[2].set_xlabel("time [s]")
    axes[2].set_title("elevation (SRTM says the valley floor descends ~12-25 m westbound)")
    axes[2].legend()
    axes[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=120)
    print(f"wrote {out}/comparison.png, comparison.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
