#!/usr/bin/env python3
"""Repair TUM trajectories whose scan timestamps read 0 (dropped column 0).
The sensor runs at a fixed rate, so a bad stamp is replaced by interpolating
its neighbours; poses are untouched."""
import sys
import numpy as np
sys.path.insert(0, __file__.rsplit("/scripts/", 1)[0] + "/src")
from trajectory_io import read_tum, write_tum

for path in sys.argv[1:]:
    ts, poses = read_tum(path)
    t = np.asarray(ts)
    good = t > 1.0
    idx = np.arange(len(t))
    fixed = np.interp(idx, idx[good], t[good])
    n_bad = int((~good).sum())
    write_tum(path, poses, fixed.tolist())
    print(f"{path}: {n_bad} of {len(t)} stamps repaired")
