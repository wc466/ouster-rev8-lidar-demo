"""Semantic + geometric traversability map.

Every world-frame lidar point arrives with a semantic class vote. Votes are
accumulated per voxel, then a top-down grid is derived per (x, y) cell:

  ground     = lowest voxel in the cell
  semantics  = vote-weighted class of the voxels within `clearance` of ground
  obstacle   = any voxel in the band [clearance, vehicle_height) above ground

Overhanging canopy above vehicle height is ignored, which is why a simple
"anything above the ground" test would fail on a forest road. The semantic
score handles the cases geometry cannot -- grass and a rock are both flat.
"""
from __future__ import annotations

import numpy as np


class VoxelVoteMap:
    """Per-voxel class vote counts plus a running mean height."""

    def __init__(self, n_classes: int, voxel_size: float = 0.3,
                 compact_every: int = 2_000_000) -> None:
        self.n_classes = n_classes
        self.voxel_size = voxel_size
        self.compact_every = compact_every
        self._keys: np.ndarray | None = None      # (M, 3) int64 voxel index
        self._votes: np.ndarray | None = None     # (M, K) float32
        self._zsum: np.ndarray | None = None      # (M,) float64
        self._n: np.ndarray | None = None         # (M,) float32
        self._buf: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self._buffered = 0

    def add(self, points: np.ndarray, cls: np.ndarray, weight: np.ndarray | None = None) -> None:
        w = np.ones(len(points), np.float32) if weight is None else weight.astype(np.float32)
        self._buf.append((points.astype(np.float32, copy=False), cls.astype(np.int64, copy=False), w))
        self._buffered += len(points)
        if self._buffered >= self.compact_every:
            self.compact()

    def compact(self) -> None:
        if not self._buf:
            return
        pts = np.concatenate([b[0] for b in self._buf])
        cls = np.concatenate([b[1] for b in self._buf])
        w = np.concatenate([b[2] for b in self._buf])
        self._buf.clear()
        self._buffered = 0

        keys = np.floor(pts / self.voxel_size).astype(np.int64)
        votes = np.zeros((len(pts), self.n_classes), np.float32)
        votes[np.arange(len(pts)), cls] = w
        zsum = pts[:, 2].astype(np.float64) * w
        n = w

        if self._keys is not None:
            keys = np.concatenate([self._keys, keys])
            votes = np.concatenate([self._votes, votes])
            zsum = np.concatenate([self._zsum, zsum])
            n = np.concatenate([self._n, n])

        origin = keys.min(axis=0)
        rel = keys - origin
        dims = rel.max(axis=0) + 1
        linear = rel[:, 0] + dims[0] * (rel[:, 1] + dims[1] * rel[:, 2])
        uniq, inverse = np.unique(linear, return_inverse=True)
        inverse = inverse.ravel()
        m = len(uniq)

        new_votes = np.zeros((m, self.n_classes), np.float32)
        np.add.at(new_votes, inverse, votes)
        self._votes = new_votes
        self._zsum = np.bincount(inverse, weights=zsum, minlength=m)
        self._n = np.bincount(inverse, weights=n, minlength=m).astype(np.float32)
        # Recover integer voxel keys from the linear index.
        ix = uniq % dims[0]
        iy = (uniq // dims[0]) % dims[1]
        iz = uniq // (dims[0] * dims[1])
        self._keys = np.stack([ix, iy, iz], axis=1) + origin

    def __len__(self) -> int:
        self.compact()
        return 0 if self._keys is None else len(self._keys)
    def prune(self, centre_xy: np.ndarray, radius: float) -> int:
        """Drop voxels farther than `radius` from `centre_xy`; returns how many.

        For a causal/ego view only the neighbourhood matters. Without pruning
        the per-keyframe compaction scans the whole drive and grows without
        bound -- quadratic time and eventually out of memory.
        """
        self.compact()
        if self._keys is None:
            return 0
        centres = (self._keys[:, :2] + 0.5) * self.voxel_size
        keep = np.linalg.norm(centres - centre_xy, axis=1) <= radius
        dropped = int((~keep).sum())
        if dropped:
            self._keys, self._votes = self._keys[keep], self._votes[keep]
            self._zsum, self._n = self._zsum[keep], self._n[keep]
        return dropped

    def save(self, path: str) -> None:
        """Persist the compacted vote map so topdown() can be re-run offline."""
        self.compact()
        np.savez_compressed(path, keys=self._keys, votes=self._votes, zsum=self._zsum,
                            n=self._n, voxel_size=self.voxel_size)

    @classmethod
    def load(cls, path: str) -> "VoxelVoteMap":
        d = np.load(path)
        m = cls(d["votes"].shape[1], voxel_size=float(d["voxel_size"]))
        m._keys, m._votes, m._zsum, m._n = d["keys"], d["votes"], d["zsum"], d["n"]
        return m


    def topdown(self, class_scores: np.ndarray, cell: float = 0.25, clearance: float = 0.4,
                vehicle_height: float = 2.5, min_votes: float = 2.0,
                bounds: tuple[np.ndarray, np.ndarray] | None = None):
        """Traversability grid in [0, 1]; NaN where unobserved.

        Returns (grid, origin_xy, cell, class_grid) with class_grid holding the
        winning near-ground class index (-1 unobserved). `bounds` = (min_xy,
        max_xy) restricts the grid to a window, for per-frame local views.
        """
        self.compact()
        centres = (self._keys + 0.5) * self.voxel_size
        z = self._zsum / np.maximum(self._n, 1e-6)
        votes_all, n_all = self._votes, self._n
        if bounds is not None:
            lo, hi = bounds
            inside = np.all((centres[:, :2] >= lo) & (centres[:, :2] <= hi), axis=1)
            if not inside.any():
                return np.full((1, 1), np.nan, np.float32), np.asarray(lo, float), cell, np.full((1, 1), -1, np.int16)
            centres, z = centres[inside], z[inside]
            votes_all, n_all = votes_all[inside], n_all[inside]

        ij = np.floor(centres[:, :2] / cell).astype(np.int64)
        origin = ij.min(axis=0)
        ij -= origin
        w_, h_ = ij.max(axis=0) + 1
        cell_id = ij[:, 1] * w_ + ij[:, 0]

        order = np.argsort(cell_id, kind="stable")
        cell_id, z, votes, n = cell_id[order], z[order], votes_all[order], n_all[order]
        uniq, first = np.unique(cell_id, return_index=True)
        ground = np.minimum.reduceat(z, first)
        cell_of = np.repeat(np.arange(len(uniq)), np.diff(np.append(first, len(z))))
        rel = z - ground[cell_of]

        near = rel < clearance
        band = (rel >= clearance) & (rel < vehicle_height) & (n >= min_votes)

        cell_votes = np.zeros((len(uniq), self.n_classes), np.float32)
        np.add.at(cell_votes, cell_of[near], votes[near])
        has_sem = cell_votes.sum(axis=1) > 0
        winner = cell_votes.argmax(axis=1)
        sem = np.where(has_sem, class_scores[winner], np.nan)

        blocked = np.zeros(len(uniq), bool)
        np.logical_or.at(blocked, cell_of[band], True)
        score = np.where(blocked, 0.0, sem)

        grid = np.full((h_, w_), np.nan, np.float32)
        cgrid = np.full((h_, w_), -1, np.int16)
        grid[uniq // w_, uniq % w_] = score
        cgrid[uniq // w_, uniq % w_] = np.where(has_sem, winner, -1)
        return grid, origin * cell, cell, cgrid


def block_reduce_nanmax(grid: np.ndarray, factor: int) -> np.ndarray:
    """Downsample by taking the max over factor x factor blocks, ignoring NaN.

    Max is the right reduction for a traversability overview: a cell that is
    partly driveable reads as driveable, and NaN holes from voxel/cell
    mismatch disappear.
    """
    if factor <= 1:
        return grid
    h, w = grid.shape
    H, W = (h // factor) * factor, (w // factor) * factor
    g = grid[:H, :W].reshape(H // factor, factor, W // factor, factor)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN blocks are expected
        return np.nanmax(g, axis=(1, 3))


def block_reduce_mode(cgrid: np.ndarray, factor: int) -> np.ndarray:
    """Downsample a class-index grid by the most frequent observed class per block."""
    if factor <= 1:
        return cgrid
    h, w = cgrid.shape
    H, W = (h // factor) * factor, (w // factor) * factor
    g = cgrid[:H, :W].reshape(H // factor, factor, W // factor, factor).transpose(0, 2, 1, 3)
    g = g.reshape(H // factor, W // factor, factor * factor)
    n_cls = int(cgrid.max()) + 1
    counts = np.stack([(g == c).sum(axis=2) for c in range(n_cls)], axis=-1)
    mode = counts.argmax(axis=-1).astype(np.int16)
    mode[counts.sum(axis=-1) == 0] = -1
    return mode


def render_grids(grid: np.ndarray, cgrid: np.ndarray, names, path: str,
                 max_px: int = 8000, cell: float | None = None) -> int:
    """Write a two-panel PNG (traversability, near-ground class) via PIL.

    Downsamples first so memory stays around 3 bytes per output pixel; the
    matplotlib route expands every cell to float64 RGBA and cannot survive a
    city-scale grid on a laptop. Returns the reduction factor used.
    """
    from PIL import Image, ImageDraw

    factor = max(1, int(np.ceil(max(grid.shape) / max_px)))
    g = block_reduce_nanmax(grid, factor)
    c = block_reduce_mode(cgrid, factor)

    # RdYlGn-like LUT: red (0) -> yellow (0.5) -> green (1); black for NaN.
    lut = np.zeros((257, 3), np.uint8)
    x = np.linspace(0, 1, 256)
    lut[:256, 0] = np.clip(np.where(x < 0.5, 215, 215 - (x - 0.5) * 2 * 190), 0, 255)
    lut[:256, 1] = np.clip(np.where(x < 0.5, 48 + x * 2 * 170, 218 - (x - 0.5) * 2 * 60), 0, 255)
    lut[:256, 2] = np.clip(np.where(x < 0.5, 39 + x * 2 * 40, 79 - (x - 0.5) * 2 * 20), 0, 255)
    idx = np.where(np.isnan(g), 256, np.clip(np.nan_to_num(g) * 255, 0, 255)).astype(np.int64)
    top = lut[idx][::-1]

    tab10 = np.array([[31, 119, 180], [255, 127, 14], [44, 160, 44], [214, 39, 40], [148, 103, 189],
                      [140, 86, 75], [227, 119, 194], [127, 127, 127], [188, 189, 34], [23, 190, 207]], np.uint8)
    palette = np.vstack([np.zeros((1, 3), np.uint8), tab10[:len(names)]])
    bottom = palette[np.clip(c, -1, len(names) - 1) + 1][::-1]

    gap = 24
    canvas = np.zeros((top.shape[0] + bottom.shape[0] + gap, top.shape[1], 3), np.uint8)
    canvas[:top.shape[0]] = top
    canvas[top.shape[0] + gap:] = bottom
    img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(img)
    scale = f"{factor * cell:.2g} m/px" if cell else f"x{factor}"
    draw.text((8, 4), f"traversability  green=drive  yellow=marginal  red=blocked  black=unobserved  ({scale})", fill=(255, 255, 255))
    draw.text((8, top.shape[0] + 4), "near-ground class: " + "  ".join(f"{i}={n}" for i, n in enumerate(names)), fill=(255, 255, 255))
    img.save(path, optimize=True)
    return factor
