"""Probe the Rev8 OSF file: sensor metadata, available fields, frame count."""
import sys
from ouster.sdk import open_source

path = sys.argv[1] if len(sys.argv) > 1 else "rev8_data/OS-1-256-RGB_17baaf33725077dc07fa1c694c0cfcdef97eba9d_2048x10_20260427_142550_rgb16_slam.osf"

src = open_source(path)
print("scan source :", type(src).__name__)
print("sensor count:", len(src.sensor_info))

si = src.sensor_info[0]
print("\n--- sensor_info[0] ---")
for attr in ("prod_line", "sn", "fw_rev", "format", "lidar_mode", "udp_profile_lidar", "init_id"):
    if hasattr(si, attr):
        print(f"  {attr:20s} {getattr(si, attr)}")
print(f"  {'h x w':20s} {si.format.pixels_per_column} x {si.format.columns_per_frame}")
print(f"  {'beam_to_lidar':20s} {getattr(si, 'beam_to_lidar_transform', None) is not None}")

try:
    print("\nscans in file:", len(src))
except Exception as e:
    print("\nlen() unavailable:", e)

print("\n--- first scan ---")
scan = next(iter(src))
if isinstance(scan, list):
    scan = scan[0]
print("  type:", type(scan).__name__)
print("  h x w:", scan.h, "x", scan.w)
print("  frame_id:", scan.frame_id)
print("  fields:")
for f in scan.fields:
    arr = scan.field(f)
    print(f"    {str(f):18s} {str(arr.dtype):10s} {arr.shape}")
ts = scan.timestamp
print("  timestamp ns: first=%d last=%d span=%.4f s" % (ts[0], ts[-1], (int(ts[-1]) - int(ts[0])) / 1e9))
