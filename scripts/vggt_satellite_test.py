#!/usr/bin/env python3
"""Does a feed-forward 3D reconstruction model (VGGT) recover useful 3D
structure from a single orthorectified satellite tile? Expected answer: no --
one nadir view has no parallax and is far outside the training distribution.
This script produces the evidence rather than the assertion."""
import argparse, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from basemap import Basemap, metres_per_pixel

p = argparse.ArgumentParser(); p.add_argument("--lat", type=float, required=True); p.add_argument("--lon", type=float, required=True)
p.add_argument("--zoom", type=int, default=19); p.add_argument("--device", default="cuda"); p.add_argument("-o", "--output-dir", default="output/rev7/vggt"); a = p.parse_args()
out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)

d = 0.0015
bm = Basemap(a.lat - d, a.lon - d, a.lat + d, a.lon + d, a.zoom)
tile = bm.fetch(); tile.save(out / "satellite_input.jpg", quality=92)
print(f"tile {tile.size} at {metres_per_pixel(a.lat, bm.zoom):.2f} m/px")

from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
dev = a.device; dtype = torch.float32 if dev == "cpu" else (torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16)
t0 = time.perf_counter(); model = VGGT.from_pretrained("facebook/VGGT-1B").to(dev).eval(); print(f"model loaded in {time.perf_counter()-t0:.0f}s")
images = load_and_preprocess_images([str(out / "satellite_input.jpg")]).to(dev)
with torch.no_grad():
    if dev == "cpu":
        pred = model(images)
    else:
        with torch.autocast("cuda", dtype=dtype):
            pred = model(images)
depth = pred["depth"][0, 0, ..., 0].float().cpu().numpy(); conf = pred["depth_conf"][0, 0].float().cpu().numpy()
print("depth map", depth.shape, "range %.3f-%.3f (relative units), conf median %.2f" % (depth.min(), depth.max(), np.median(conf)))
print("vram peak %.2f GB" % (torch.cuda.max_memory_allocated() / 1e9) if dev != "cpu" else "ran on cpu")
np.savez_compressed(out / "vggt_pred.npz", depth=depth, conf=conf)

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
img = np.asarray(Image.open(out / "satellite_input.jpg").convert("RGB").resize(depth.shape[::-1]))
fig, ax = plt.subplots(1, 3, figsize=(18, 6))
ax[0].imshow(img); ax[0].set_title("satellite tile (single nadir view)"); 
im = ax[1].imshow(depth, cmap="viridis"); ax[1].set_title("VGGT predicted depth"); fig.colorbar(im, ax=ax[1], fraction=0.046)
im2 = ax[2].imshow(conf, cmap="magma"); ax[2].set_title("VGGT depth confidence"); fig.colorbar(im2, ax=ax[2], fraction=0.046)
for x in ax: x.set_axis_off()
fig.tight_layout(); fig.savefig(out / "vggt_satellite_depth.png", dpi=110)
print(f"wrote {out}/vggt_satellite_depth.png")
