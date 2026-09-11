"""Landmark matching against an OSM LOD1 block model.

A vertical wall projects onto its footprint line, so matching ground-lidar
facade points to building outlines is a 2D point-to-line ICP: for each wall
point find the nearest footprint segment, then solve a small least-squares
problem for (dx, dy, dyaw). A weak prior toward the odometry prediction fills
directions the local geometry cannot observe (a long uniform facade fixes
lateral offset and heading but not progress along the street).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from osm3d import BlockModel


def rot2(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def wrap(a: float) -> float:
    return (a + np.pi) % (2 * np.pi) - np.pi


@dataclass
class MatchResult:
    pose: np.ndarray          # (x, y, yaw) corrected
    delta: np.ndarray         # (dx, dy, dyaw) applied to the prediction
    inliers: int
    rms: float
    converged: bool
    observability: float      # smallest/largest eigenvalue of the translation block
    info: np.ndarray | None = None   # 3x3 ICP information matrix (J^T W J), no prior


class FacadeMatcher:
    def __init__(self, model: BlockModel, max_corr: float = 3.0, huber_k: float = 0.7,
                 iters: int = 25, min_inliers: int = 150, search_radius: float = 80.0,
                 prior_sigma_xy: float = 4.0, prior_sigma_yaw: float = np.radians(4.0),
                 coarse_schedule=(8.0, 4.0)) -> None:
        self.model = model
        self.max_corr = max_corr
        self.coarse_schedule = tuple(coarse_schedule)
        self.huber_k = huber_k
        self.iters = iters
        self.min_inliers = min_inliers
        self.search_radius = search_radius
        self.w_prior_xy = 1.0 / prior_sigma_xy ** 2
        self.w_prior_yaw = 1.0 / prior_sigma_yaw ** 2

    def match(self, pts_local: np.ndarray, pred: np.ndarray) -> MatchResult:
        """pts_local: (N, 2) facade points in the frame of the predicted pose
        (x forward, y left). pred: (x, y, yaw) predicted global pose."""
        x, y, yaw = pred
        subset = self.model.segments_near(pred[:2], self.search_radius)
        if len(subset) == 0 or len(pts_local) < self.min_inliers:
            return MatchResult(pred.copy(), np.zeros(3), 0, np.inf, False, 0.0)

        d = np.zeros(3)   # correction about the predicted pose: p' = R(dyaw) (p - c) + c + [dx, dy]
        c = pred[:2].copy()
        # coarse-to-fine: wide correspondences first so several degrees of
        # heading error still pull in, then tighten
        schedule = [(mc, 6) for mc in self.coarse_schedule] + [(self.max_corr, self.iters)]
        for max_corr, iters in schedule:
          for _ in range(iters):
            R = rot2(yaw + d[2])
            pw = pts_local @ R.T + c + d[:2]
            seg, r, cp, dist = self.model.nearest_segments(pw, subset)
            ok = dist <= max_corr
            if ok.sum() < self.min_inliers:
                return MatchResult(pred.copy(), np.zeros(3), int(ok.sum()), np.inf, False, 0.0)
            n = self.model.seg_normal[seg[ok]]
            q = pw[ok] - (c + d[:2])
            J = np.column_stack([n[:, 0], n[:, 1], n[:, 0] * (-q[:, 1]) + n[:, 1] * q[:, 0]])
            res = r[ok]
            w = np.where(np.abs(res) <= self.huber_k, 1.0, self.huber_k / np.abs(res))
            JtW = J.T * w
            A = JtW @ J
            b = -JtW @ res
            # weak prior toward the odometry prediction (d -> 0)
            A += np.diag([self.w_prior_xy, self.w_prior_xy, self.w_prior_yaw])
            b += -np.array([self.w_prior_xy, self.w_prior_xy, self.w_prior_yaw]) * d
            step = np.linalg.solve(A, b)
            d += step
            if np.linalg.norm(step[:2]) < 1e-3 and abs(step[2]) < 1e-4:
                break

        R = rot2(yaw + d[2]); pw = pts_local @ R.T + c + d[:2]
        seg, r, cp, dist = self.model.nearest_segments(pw, subset)
        ok = dist <= self.max_corr
        n = self.model.seg_normal[seg[ok]]
        q = pw[ok] - (c + d[:2])
        J = np.column_stack([n[:, 0], n[:, 1], n[:, 0] * (-q[:, 1]) + n[:, 1] * q[:, 0]])
        w = np.where(np.abs(r[ok]) <= self.huber_k, 1.0, self.huber_k / np.abs(r[ok]))
        info = (J.T * w) @ J
        ev = np.linalg.eigvalsh(info[:2, :2])
        obs = float(ev.min() / max(ev.max(), 1e-9))
        rms = float(np.sqrt(np.mean(r[ok] ** 2)))
        pose = np.array([c[0] + d[0], c[1] + d[1], wrap(yaw + d[2])])
        return MatchResult(pose, d.copy(), int(ok.sum()), rms, True, obs, info)


def pose_graph_2d(rel: list[tuple[int, int, np.ndarray]], absolute: list[tuple[int, np.ndarray, float]],
                  init: np.ndarray, w_rel_xy: float = 1.0 / 0.05 ** 2, w_rel_yaw: float = 1.0 / np.radians(0.05) ** 2,
                  w_abs_xy: float = 1.0 / 1.0 ** 2, w_abs_yaw: float = 1.0 / np.radians(1.0) ** 2,
                  huber_abs: float = 2.0, abs_info: list[np.ndarray] | None = None,
                  info_scale: float = 1.0 / 0.3 ** 2) -> np.ndarray:
    """Batch 2D pose graph: odometry relative constraints + landmark absolute
    constraints, solved with sparse Levenberg-Marquardt-style least squares.

    rel: (i, j, (dx, dy, dyaw)) in frame i. absolute: (i, (x, y, yaw), weight).
    init: (N, 3) initial poses. Returns optimised (N, 3).
    """
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix

    N = len(init)
    if len(absolute) == 0:
        return init.copy()   # nothing to correct with; odometry as-is
    ri = np.array([r[0] for r in rel]); rj = np.array([r[1] for r in rel]); rd = np.array([r[2] for r in rel])
    ai = np.array([a[0] for a in absolute], dtype=int); ap = np.array([a[1] for a in absolute]); aw = np.array([a[2] for a in absolute])
    s_rel_xy, s_rel_yaw = np.sqrt(w_rel_xy), np.sqrt(w_rel_yaw)
    s_abs_xy, s_abs_yaw = np.sqrt(w_abs_xy * aw), np.sqrt(w_abs_yaw * aw)
    # Anisotropic absolutes: whiten each (x, y, yaw) residual by the square root
    # of the match's own information matrix. A match against one long facade
    # then constrains lateral offset and heading but not progress along it.
    L_abs = None
    if abs_info is not None and len(abs_info):
        # Information = J^T W J / sigma_point^2, capped so one dense match can
        # never outweigh the odometry chain around it (as if `cap_points`
        # independent wall points at sigma_point).
        sigma_point, cap_points = 0.3, 60.0
        L_abs = []
        for M, wgt in zip(abs_info, aw):
            M = np.asarray(M, dtype=float) * wgt / sigma_point ** 2
            tr = np.trace(M[:2, :2]) / 2.0
            cap = cap_points / sigma_point ** 2
            if tr > cap:
                M = M * (cap / tr)
            ev, V = np.linalg.eigh(M)
            L_abs.append(V @ np.diag(np.sqrt(np.clip(ev, 0.0, None))) @ V.T)
        L_abs = np.array(L_abs)

    def residuals(v):
        P = v.reshape(N, 3)
        pi, pj = P[ri], P[rj]
        c, s = np.cos(pi[:, 2]), np.sin(pi[:, 2])
        dx = pj[:, 0] - pi[:, 0]; dy = pj[:, 1] - pi[:, 1]
        lx = c * dx + s * dy; ly = -s * dx + c * dy
        dth = (pj[:, 2] - pi[:, 2] - rd[:, 2] + np.pi) % (2 * np.pi) - np.pi
        r_rel = np.concatenate([(lx - rd[:, 0]) * s_rel_xy, (ly - rd[:, 1]) * s_rel_xy, dth * s_rel_yaw])
        pa = P[ai]
        ath = (pa[:, 2] - ap[:, 2] + np.pi) % (2 * np.pi) - np.pi
        if L_abs is not None:
            e = np.column_stack([pa[:, 0] - ap[:, 0], pa[:, 1] - ap[:, 1], ath])
            wr = np.einsum("kij,kj->ki", L_abs, e)
            r_abs = np.concatenate([wr[:, 0], wr[:, 1], wr[:, 2]])
        else:
            r_abs = np.concatenate([(pa[:, 0] - ap[:, 0]) * s_abs_xy, (pa[:, 1] - ap[:, 1]) * s_abs_xy, ath * s_abs_yaw])
        # anchor the first pose to its initial value (gauge freedom)
        r_g = (P[0] - init[0]) * np.array([1.0 / 0.5, 1.0 / 0.5, 1.0 / np.radians(0.5)])
        return np.concatenate([r_rel, r_abs, r_g])

    m = 3 * len(rel) + 3 * len(absolute) + 3
    S = lil_matrix((m, 3 * N), dtype=np.int8)
    R_ = len(rel); A_ = len(absolute)
    for k in range(R_):
        for blk in range(3):
            row = blk * R_ + k
            for v in range(3):
                S[row, 3 * ri[k] + v] = 1; S[row, 3 * rj[k] + v] = 1
    for k in range(A_):
        for blk in range(3):
            row = 3 * R_ + blk * A_ + k
            for v in range(3):
                S[row, 3 * ai[k] + v] = 1
    for v in range(3):
        S[3 * R_ + 3 * A_ + v, v] = 1

    # Huber only on the absolute part is awkward in scipy; use 'soft_l1' globally
    # with a scale that leaves the tight odometry residuals effectively quadratic.
    # Plain least squares: outlier matches are gated before they get here, and
    # a robust loss on whitened residuals would reject exactly the large,
    # correct corrections this graph exists to apply.
    sol = least_squares(residuals, init.reshape(-1), jac_sparsity=S, method="trf",
                        loss="linear", max_nfev=200, verbose=0, x_scale="jac")
    return sol.x.reshape(N, 3)
