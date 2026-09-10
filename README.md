# Rev8 lidar odometry, geo-referencing and semantic traversability

Lidar odometry on an Ouster Rev8 colour lidar through Yosemite Valley (10 km,
12,141 scans), pinned to the world with two GPS anchors and checked against
OpenStreetMap roads, an SRTM DEM and satellite imagery; lidar-only (KISS-ICP)
compared with lidar-inertial (Ouster SDK LIO); and zero-shot language-driven
segmentation (CLIPSeg) lifted onto the point cloud to build a traversability
map with a frame-by-frame playback.

**Showcase with all figures and the playback video:** https://wc466.github.io/ouster-rev8-lidar-demo/

| | KISS-ICP (lidar only) | Ouster LIO (lidar+IMU) |
|---|---|---|
| Speed (laptop, RTX 4050) | 3.4 Hz | **16.2 Hz** |
| Distance to nearest OSM road, median / p90 / max | 11.3 / 20.5 / 25.7 m | **7.0 / 13.3 / 18.4 m** |
| Net elevation (DEM ≈ −25 m) | −38.6 m, +45 m bow | **−22.7 m** |

Everything runs on a laptop with 6 GB of GPU memory; the 62 GB recording is
read lazily through the Ouster SDK index.

---

## Pipeline details

## Setup

`python3 -m venv` does not work on this machine — Ubuntu splits out `ensurepip`
and `python3.10-venv` is not installed. `uv` bootstraps its own, so no `sudo`
is needed:

```bash
pip install --user uv
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

## Run

```bash
.venv/bin/python scripts/run_odometry.py rev8_data/*.osf -o output
```

Useful flags:

| Flag | Meaning |
|---|---|
| `--max-frames N` | stop early, for quick trials |
| `--max-range` / `--min-range` | working range in metres (default 1–100) |
| `--voxel-size` | ICP local map voxel; defaults to `max_range/100` |
| `--no-map` | odometry only — much lower memory |
| `--map-voxel` | exported cloud resolution (default 0.15 m) |
| `--map-stride` | add every Nth frame to the map (default 3) |
| `--exposure` | fixed HDR divisor; sampled from the recording if unset |

Then render a top-down check image:

```bash
.venv/bin/python scripts/render_map.py output/map_colored.ply
```

### Geo-reference against OSM and a DEM

Two lat/lon anchors (`LAT,LON,SECONDS` of playback) fix heading and position.
Roads come from an Overpass `out geom` query saved as JSON; elevation from the
public open-elevation API.

```bash
.venv/bin/python scripts/georeference.py output/yosemite/trajectory_tum.txt \
  --anchor 37.739747,-119.564262,0 --anchor 37.721997,-119.649880,1205 \
  --osm output/yosemite/osm_roads.json
```

This is a **reference, not ground truth**: OSM centerlines and SRTM are
metre-level. It validates shape, scale, heading, and grade -- not per-frame
pose error. Real ground truth needs a GNSS receiver on the sensor's NMEA input
(the `POSITION_*` fields are already in the stream, just empty).

### Lidar-inertial odometry (IMU)

The Ouster SDK ships a native lidar-inertial SLAM engine (`LIOSlamConfig`,
`SlamEngine`) that uses the sensor's built-in IMU for deskewing and motion
prediction. It runs ~16 Hz on this laptop -- faster than real time -- and
writes the same trajectory formats with identical timestamps, so it compares
frame-for-frame with the KISS-ICP run.

```bash
.venv/bin/python scripts/run_lio.py rev8_data/yosemite_valley_rgb16_slam.osf -o output/yosemite_lio
```

Scans with dropped columns (packet loss) carry a zero per-column pose; the
driver picks the valid column nearest the scan middle.

### With vs without IMU (Yosemite, 10 km, same two anchors)

| | KISS-ICP (lidar only) | Ouster LIO (lidar+IMU) |
|---|---|---|
| Speed on this laptop | 3.4 Hz | 16.2 Hz |
| Path length | 10,054 m | 10,017 m |
| Anchor span ratio | 1.0000 | 1.0006 |
| Distance to nearest road, median / p90 / max | 11.3 / 20.5 / 25.7 m | **7.0 / 13.3 / 18.4 m** |
| Net elevation change (DEM: about -25 m) | -38.6 m, with a +45 m bow mid-route | **-22.7 m** |
| Elevation residual vs SRTM, rms | 23.0 m | **11.5 m** |

The two tracks separate by up to 16 m mid-route and re-converge at the
anchors. The IMU's biggest win is pitch: lidar-only ICP on a tree-lined road
drifts in pitch, which shows up as a bowed elevation profile; the accelerometer
pins roll/pitch to gravity. Run `scripts/compare_trajectories.py` to regenerate.

Dropped-column frames: a scan with column 0 missing has timestamp 0 there.
`rev8_source.py` and `run_lio.py` now take the first valid column, and
`scripts/repair_timestamps.py` fixes already-written TUM files (1 of 12,141
frames in this recording).

### Basemap overlay

Draw one or more geo-referenced trajectories, and optionally the coloured
lidar map, over Esri World Imagery (satellite) or OpenStreetMap tiles. Google
Maps is not available as tiles under its terms; satellite imagery is the
better check against the physical road anyway. Tiles are cached in
`.tile_cache/`.

```bash
.venv/bin/python scripts/overlay_basemap.py \
  --trajectory "KISS-ICP:output/yosemite/trajectory_tum.txt:output/yosemite/georef_transform.json" \
  --trajectory "LIO:output/yosemite_lio/trajectory_tum.txt:output/yosemite_lio/georef_transform.json" \
  --ply output/yosemite/map_colored.ply --zoom 17 -o output/yosemite/overlay_satellite.jpg
```

`georef_transform.json` is written by `georeference.py`; each trajectory gets
its own two-anchor transform so both are pinned to the same anchors and the
difference between them is what happens in between.

### Semantic traversability

CLIPSeg labels every keyframe panorama against a list of text prompts; labels
land on lidar points through the sensor's native pixel/point alignment; votes
fuse in a voxel map and flatten to a top-down grid with a geometric obstacle
band (`clearance` to `vehicle_height` above local ground).

```bash
.venv/bin/python scripts/run_traversability.py rev8_data/yosemite_valley_rgb16_slam.osf \
  --trajectory output/yosemite/trajectory_tum.txt
```

Classes and their traversability priors live in `src/semantic.py` and are
plain strings -- edit the list to change what the map understands. The fused
vote map is saved as `vote_map.npz`, so `VoxelVoteMap.load(...).topdown(...)`
can regenerate the grid with different cell size or obstacle band without
re-running CLIPSeg.

### Frame-by-frame playback

Causal video: forward panorama, CLIPSeg overlay, and an ego-centred,
heading-aligned traversability window built only from keyframes seen so far.

```bash
.venv/bin/python scripts/playback_traversability.py rev8_data/yosemite_valley_rgb16_slam.osf \
  --trajectory output/yosemite/trajectory_tum.txt --stride 10 --fps 6
```

`--start/--end` select a frame range; stride 10 at 6 fps plays at 6x real
time. Keep `--cell` >= `--voxel` or the ego window gets lattice holes. The
vote map is pruned to 4x the window behind the vehicle every 10 keyframes,
which keeps memory and per-frame cost flat over a long drive.

## Memory on a 16 GB machine

Two things bit during the 10 km run and are now handled, but worth knowing:

- Rendering a 0.25 m grid over a 7 x 4 km extent through matplotlib expands
  every cell to float64 RGBA and was OOM-killed. `render_grids()` downsamples
  first and writes via PIL; `scripts/render_traversability.py` renders a saved
  `traversability_grid.npz` on its own.
- A causal map that keeps every voxel and re-compacts per keyframe is
  quadratic in drive length. `VoxelVoteMap.prune()` fixes that for ego views.

## Outputs

- `trajectory_tum.txt` — `timestamp tx ty tz qx qy qz qw`, readable by `evo`
- `trajectory_kitti.txt` — flattened 3x4 pose per line
- `trajectory.png` — top-down path and height profile
- `map_colored.ply` — binary PLY, voxel-downsampled, RGB per point
- `summary.json` — timings and configuration

## Layout

| File | Role |
|---|---|
| `src/rev8_source.py` | streams OSF frames, projects RANGE to XYZ, samples HDR exposure |
| `src/odometry.py` | KISS-ICP wrapper, accumulates world poses |
| `src/mapping.py` | incremental voxel colour map, PLY writer, tonemapping |
| `src/trajectory_io.py` | TUM/KITTI read and write, quaternion conversion |
| `scripts/run_odometry.py` | driver |
| `scripts/render_map.py` | top-down orthographic render |
| `scripts/inspect_osf.py` | dump sensor metadata and field layout |
| `src/georef.py` | two-anchor alignment, gravity levelling, OSM/DEM comparison |
| `scripts/georeference.py` | driver: lat/lon CSV + GeoJSON, road residuals, elevation profile |
| `src/semantic.py` | CLIPSeg panoramic segmenter, re-staggered to raw layout |
| `src/traversability.py` | voxel vote map and top-down traversability grid |
| `scripts/run_traversability.py` | driver: keyframes -> labels -> lifted votes -> grid |
| `scripts/playback_traversability.py` | causal per-keyframe video with ego traversability window |
| `scripts/run_lio.py` | Ouster SDK lidar-inertial odometry, same outputs as run_odometry |
| `src/basemap.py` | web-mercator tile fetch/stitch (Esri satellite, OSM) with cache |
| `scripts/overlay_basemap.py` | trajectories + lidar map painted over a basemap |
| `scripts/render_traversability.py` | memory-safe render of a saved traversability grid |
| `scripts/compare_trajectories.py` | two runs: separation, road residual, elevation, summary table |
| `scripts/repair_timestamps.py` | interpolate zero scan stamps in existing TUM files |

## Recordings

`yosemite_valley_rgb16_slam.osf`: 12,141 scans, 20:14, ~10 km westbound
through Yosemite Valley. Anchors: (37.739747, -119.564262) at 0:00 and
(37.721997, -119.649880), quoted at 17:21 but reached at 20:05 per the
odometry: at 17:21 the odometry span is 20% short of the geodesic, at 20:05 it
matches to 0.0%, and the nearest-road residual drops from 25 m to 11 m median.
`georeference.py` is run with `--anchor ...,1205`.

`OS-1-256-RGB_..._142550_rgb16_slam.osf` (the short drive):

802 scans at 256x2048, 10 Hz — 80 s and roughly 970 m of driving on a forest
road. There is no `POSE` field and `POSITION_LAT_LONG` is all NaN, so there is
no GPS and no ground truth in the file; odometry runs from scratch.

Scene brightness swings about 4x between open sun and forest shade. Exposure is
therefore sampled across the whole recording rather than taken from the first
frame, which otherwise blows out the middle third of the map. A single global
value is used on purpose — per-frame auto-exposure would give the same surface a
different brightness in each frame that saw it, which blotches the map.

## Known limits

- **No loop closure.** KISS-ICP is pure frame-to-map odometry, so drift only
  accumulates. On this route the trajectory never revisits itself, so there is
  nothing to close; on a looping route, expect a visible gap.
- **Unvalidated absolute accuracy.** The map is self-consistent and sharp, which
  rules out gross failure, but with no ground truth the ~12 m of climb over the
  route cannot be separated from accumulated pitch drift.
- **IMU is unused.** `IMU_ACC` and `IMU_GYRO` are present at ~640 Hz. Feeding
  them to a lidar-inertial system (FAST-LIO2, GLIM, Gaussian-LIC2) is the main
  accuracy upgrade available.
- **~4.4 Hz on this laptop**, against a 10 Hz sensor rate. Offline this is fine;
  real-time would need subsampling or the C++ pipeline.
