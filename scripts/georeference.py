#!/usr/bin/env python3
"""Geo-reference an odometry trajectory from two lat/lon anchors and compare
it against OpenStreetMap roads and a public DEM.

Anchors are given as LAT,LON,SECONDS where SECONDS is playback time from the
first frame. Output is a *reference* check, not ground truth: OSM centerlines
and SRTM are metre-level.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from georef import (LocalFrame, align_two_anchors, distance_to_roads,  # noqa: E402
                    fetch_elevation, gravity_align, load_osm_roads)
from trajectory_io import read_tum  # noqa: E402


def parse_anchor(text: str) -> tuple[float, float, float]:
    lat, lon, sec = (float(v) for v in text.split(","))
    return lat, lon, sec


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trajectory", help="TUM trajectory")
    p.add_argument("--anchor", action="append", required=True, metavar="LAT,LON,SEC",
                   help="two required, e.g. 37.7397,-119.5643,0")
    p.add_argument("--osm", default=None, help="Overpass JSON with 'out geom' ways")
    p.add_argument("--no-dem", action="store_true", help="skip the elevation API")
    p.add_argument("-o", "--output-dir", default=None, help="defaults next to the trajectory")
    args = p.parse_args()
    if len(args.anchor) != 2:
        p.error("exactly two --anchor values are required")

    out = Path(args.output_dir or Path(args.trajectory).parent)
    out.mkdir(parents=True, exist_ok=True)

    timestamps, poses = read_tum(args.trajectory)
    t = np.array(timestamps) - timestamps[0]

    # Level the trajectory before projecting; the odometry frame is the tilted
    # sensor frame at t=0.
    G = gravity_align(poses)
    xyz = np.array([G @ pose[:3, 3] for pose in poses])
    tilt = np.degrees(np.arccos(np.clip(G[2, 2], -1, 1)))
    print(f"{len(poses)} poses over {t[-1]:.1f} s; levelled by {tilt:.2f} deg")

    (lat_a, lon_a, sec_a), (lat_b, lon_b, sec_b) = (parse_anchor(a) for a in args.anchor)
    ia, ib = int(np.argmin(np.abs(t - sec_a))), int(np.argmin(np.abs(t - sec_b)))
    print(f"anchor A -> frame {ia} (t={t[ia]:.1f}s), anchor B -> frame {ib} (t={t[ib]:.1f}s)")

    frame = LocalFrame(lat_a, lon_a)
    enu_a = frame.to_enu(lat_a, lon_a)
    enu_b = frame.to_enu(lat_b, lon_b)
    al = align_two_anchors(xyz[ia, :2], xyz[ib, :2], enu_a, enu_b)
    print(f"heading {np.degrees(al.yaw):.2f} deg")
    print(f"anchor span: odometry {al.odom_span_m:.1f} m vs geodesic {al.anchor_span_m:.1f} m "
          f"-> ratio {al.scale_ratio:.4f} ({(al.scale_ratio - 1) * 100:+.2f}% over the span)")

    enu = al.apply(xyz[:, :2])
    latlon = frame.to_latlon(enu)

    summary = {
        "poses": len(poses),
        "duration_s": round(float(t[-1]), 1),
        "levelling_tilt_deg": round(float(tilt), 3),
        "heading_deg": round(float(np.degrees(al.yaw)), 3),
        "anchor_frames": [ia, ib],
        "odom_span_m": round(al.odom_span_m, 1),
        "geodesic_span_m": round(al.anchor_span_m, 1),
        "span_ratio": round(al.scale_ratio, 5),
    }

    with open(out / "trajectory_latlon.csv", "w") as fh:
        fh.write("t_s,lat,lon,east_m,north_m,z_m\n")
        for i in range(len(poses)):
            fh.write(f"{t[i]:.3f},{latlon[i, 0]:.7f},{latlon[i, 1]:.7f},"
                     f"{enu[i, 0]:.2f},{enu[i, 1]:.2f},{xyz[i, 2]:.2f}\n")
    geojson = {"type": "Feature", "properties": {"source": "kiss-icp, 2-anchor geo-ref"},
               "geometry": {"type": "LineString",
                            "coordinates": [[float(lo), float(la)] for la, lo in latlon[::5]]}}
    (out / "trajectory.geojson").write_text(json.dumps(geojson))

    roads = None
    if args.osm:
        roads = load_osm_roads(args.osm, frame)
        d = distance_to_roads(enu, roads)
        summary["dist_to_nearest_road_m"] = {
            "median": round(float(np.median(d)), 2),
            "p90": round(float(np.percentile(d, 90)), 2),
            "max": round(float(d.max()), 2),
        }
        print(f"distance to nearest drivable OSM road: median {np.median(d):.1f} m, "
              f"p90 {np.percentile(d, 90):.1f} m, max {d.max():.1f} m")
        np.save(out / "dist_to_road.npy", d)

    dem = None
    if not args.no_dem:
        # ~1 sample per 100 m of path is plenty for SRTM's 30 m cells.
        step = max(1, len(poses) // 120)
        idx = np.arange(0, len(poses), step)
        dem = fetch_elevation(latlon[idx])
        odom_z = xyz[idx, 2] - xyz[ia, 2] + dem[0]
        resid = odom_z - dem
        summary["dem"] = {
            "dem_start_m": float(dem[0]), "dem_end_m": float(dem[-1]),
            "dem_net_change_m": round(float(dem[-1] - dem[0]), 1),
            "odom_net_change_m": round(float(xyz[idx[-1], 2] - xyz[ia, 2]), 1),
            "residual_rms_m": round(float(np.sqrt(np.mean(resid ** 2))), 2),
            "residual_max_m": round(float(np.abs(resid).max()), 2),
        }
        print(f"elevation: DEM {dem[0]:.0f} -> {dem[-1]:.0f} m ({dem[-1] - dem[0]:+.1f}), "
              f"odometry {xyz[idx[-1], 2] - xyz[ia, 2]:+.1f} m; residual rms {summary['dem']['residual_rms_m']} m")

    plot(out / "georeference.png", enu, roads, enu_a, enu_b, ia, ib,
         t[idx] if dem is not None else None, dem, odom_z if dem is not None else None)
    (out / "georeference.json").write_text(json.dumps(summary, indent=2))
    # Persist the odometry->WGS84 transform so other outputs (maps, other
    # trajectories) can be placed on the same basemap.
    (out / "georef_transform.json").write_text(json.dumps({
        "lat0": lat_a, "lon0": lon_a,
        "gravity_R": G.tolist(), "yaw": al.yaw, "translation": al.translation.tolist(),
        "anchor_frames": [ia, ib], "trajectory": str(args.trajectory),
    }, indent=2))
    print(f"wrote {out}/georeference.png, trajectory_latlon.csv, trajectory.geojson")
    return 0


def plot(path, enu, roads, enu_a, enu_b, ia, ib, t_dem, dem, odom_z):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(15, 9))
    ax = fig.add_subplot(2, 1, 1)
    if roads:
        for r in roads:
            ax.plot(r["enu"][:, 0], r["enu"][:, 1], color="0.75", lw=1.0, zorder=1)
    ax.plot(enu[:, 0], enu[:, 1], color="tab:blue", lw=1.6, zorder=2, label="lidar odometry")
    ax.scatter(*enu_a, c="tab:green", s=80, zorder=4, label="anchor A")
    ax.scatter(*enu_b, c="tab:red", s=80, zorder=4, label="anchor B")
    ax.scatter(*enu[ib], facecolors="none", edgecolors="tab:red", s=140, lw=1.8, zorder=4,
               label="odometry at anchor B time")
    pad = 300
    ax.set_xlim(min(enu[:, 0].min(), enu_b[0]) - pad, max(enu[:, 0].max(), enu_a[0]) + pad)
    ax.set_ylim(min(enu[:, 1].min(), enu_b[1]) - pad, max(enu[:, 1].max(), enu_a[1]) + pad)
    ax.set_aspect("equal")
    ax.set_xlabel("east [m]")
    ax.set_ylabel("north [m]")
    ax.set_title("trajectory over OSM drivable roads (grey)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)

    if dem is not None:
        ax2 = fig.add_subplot(2, 1, 2)
        ax2.plot(t_dem, dem, color="0.4", lw=1.5, label="SRTM DEM along path")
        ax2.plot(t_dem, odom_z, color="tab:purple", lw=1.5, label="odometry z (offset to DEM at A)")
        ax2.set_xlabel("time [s]")
        ax2.set_ylabel("elevation [m]")
        ax2.set_title("elevation profile")
        ax2.legend()
        ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
