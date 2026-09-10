#!/usr/bin/env python3
"""Render a saved traversability grid (traversability_grid.npz) to PNG and
recompute its summary -- for large maps where rendering must be done
separately from mapping."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from traversability import render_grids  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("npz")
    p.add_argument("-o", "--output", default=None)
    p.add_argument("--max-px", type=int, default=8000, help="longest image side")
    args = p.parse_args()

    d = np.load(args.npz, allow_pickle=False)
    grid, cgrid, names, cell = d["grid"], d["classes"], [str(n) for n in d["class_names"]], float(d["cell"])
    out = Path(args.output or Path(args.npz).with_name("traversability.png"))
    print(f"grid {grid.shape[1]} x {grid.shape[0]} cells at {cell} m "
          f"({grid.shape[1] * cell / 1000:.1f} x {grid.shape[0] * cell / 1000:.1f} km)")

    factor = render_grids(grid, cgrid, names, str(out), max_px=args.max_px, cell=cell)
    observed = ~np.isnan(grid)
    summary = {
        "grid_cells_observed": int(observed.sum()),
        "observed_area_m2": round(float(observed.sum() * cell * cell), 1),
        "traversable_fraction": round(float((grid[observed] >= 0.85).mean()), 4),
        "marginal_fraction": round(float(((grid[observed] > 0) & (grid[observed] < 0.85)).mean()), 4),
        "blocked_fraction": round(float((grid[observed] == 0).mean()), 4),
        "render_reduction": factor,
    }
    Path(str(out.with_name("traversability_render.json"))).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"wrote {out} (reduced x{factor})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
