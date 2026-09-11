#!/usr/bin/env python3
"""Extract the GPS track from a Rev7 OSF, fetch OSM roads and buildings for
its bounding box, and estimate GPS accuracy from distance to road centerlines
(a car can only be on the street)."""
import json, sys, urllib.parse, urllib.request
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from ouster.sdk import open_source
from georef import LocalFrame, distance_to_roads, load_osm_roads

path, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
src = open_source(path); n = len(src)
rows = []
for i in range(n):
    f = src[i].valid_frames()[0]
    ts = f.timestamp; t = float(ts[ts > 0].min()) / 1e9
    ll = f.field("POSITION_LAT_LONG"); ok = ~np.isnan(ll).any(axis=1)
    s = f.field("POSITION_STRING")[0].decode(errors="ignore").strip("\x00")
    spd = hdg = np.nan
    if s.startswith("$GPRMC"):
        p = s.split(",")
        try: spd = float(p[7]) * 0.514444; hdg = float(p[8])
        except ValueError: pass
    rows.append((i, t, *(ll[ok][0] if ok.any() else (np.nan, np.nan)), spd, hdg))
a = np.array(rows, dtype=float); t = a[:, 1] - a[0, 1]; lat, lon = a[:, 2], a[:, 3]; good = ~np.isnan(lat)
print(f"frames {n}, with fix {int(good.sum())}")
idx = np.arange(n); lat = np.interp(idx, idx[good], lat[good]); lon = np.interp(idx, idx[good], lon[good])
changes = int((np.diff(np.c_[lat, lon], axis=0) != 0).any(axis=1).sum())
print(f"GPS position updates: {changes} over {t[-1]:.0f} s -> {changes / t[-1]:.2f} Hz")
frame = LocalFrame(lat[0], lon[0]); en = frame.to_enu(lat, lon)
length = float(np.linalg.norm(np.diff(en, axis=0), axis=1).sum())
print(f"GPS track length {length:.0f} m, start-to-end {np.linalg.norm(en[-1] - en[0]):.1f} m, bbox {np.ptp(en[:, 0]):.0f} x {np.ptp(en[:, 1]):.0f} m")
spd = a[:, 4]
print(f"RMC speed: max {np.nanmax(spd):.1f} m/s, mean while moving {np.nanmean(spd[spd > 0.5]):.1f} m/s, stationary frames {int((spd < 0.3).sum())}")
np.savetxt(out / "gps_track.csv", np.c_[a[:, 0], t, lat, lon, en, spd, a[:, 5]], delimiter=",",
           header="frame,t_s,lat,lon,east_m,north_m,speed_mps,heading_deg", comments="", fmt="%.7f")

S, W, N, E = lat.min() - 0.003, lon.min() - 0.003, lat.max() + 0.003, lon.max() + 0.003
q = f'[out:json][timeout:120];( way["highway"]({S},{W},{N},{E}); way["building"]({S},{W},{N},{E}); );out geom;'
req = urllib.request.Request("https://overpass-api.de/api/interpreter", data=urllib.parse.urlencode({"data": q}).encode(),
                             headers={"User-Agent": "rev7-gps-check"})
d = json.load(urllib.request.urlopen(req, timeout=180)); json.dump(d, open(out / "osm_sf.json", "w"))
ways = [w for w in d["elements"] if w["type"] == "way"]
nb = sum("building" in w.get("tags", {}) for w in ways); nh = sum("highway" in w.get("tags", {}) for w in ways)
hts = sum(("height" in w["tags"] or "building:levels" in w["tags"]) for w in ways if "building" in w.get("tags", {}))
print(f"OSM: {nh} roads, {nb} buildings ({hts} with height/levels)")

roads = load_osm_roads(str(out / "osm_sf.json"), frame)
dr = distance_to_roads(en, roads); np.save(out / "gps_dist_to_road.npy", dr)
moving = spd > 1.0
print(f"GPS distance to nearest drivable road: all -> median {np.median(dr):.2f} m, p90 {np.percentile(dr, 90):.2f} m, max {dr.max():.2f} m"
      f" | moving -> median {np.median(dr[moving]):.2f}, p90 {np.percentile(dr[moving], 90):.2f}, max {dr[moving].max():.2f}")
summary = {"frames": n, "duration_s": round(float(t[-1]), 1), "gps_hz": round(changes / float(t[-1]), 2),
           "track_length_m": round(length, 1), "start_to_end_m": round(float(np.linalg.norm(en[-1] - en[0])), 2),
           "bbox": [S, W, N, E], "lat0": float(lat[0]), "lon0": float(lon[0]),
           "osm": {"roads": nh, "buildings": nb, "buildings_with_height": hts},
           "gps_dist_to_road_m": {"median": round(float(np.median(dr)), 2), "p90": round(float(np.percentile(dr, 90)), 2),
                                  "max": round(float(dr.max()), 2), "moving_median": round(float(np.median(dr[moving])), 2),
                                  "moving_p90": round(float(np.percentile(dr[moving], 90)), 2)}}
(out / "gps_summary.json").write_text(json.dumps(summary, indent=2))
