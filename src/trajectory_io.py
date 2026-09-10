"""Trajectory serialisation in the two formats evaluation tools expect."""
from __future__ import annotations

from typing import List, Sequence

import numpy as np


def rotation_to_quaternion(R: np.ndarray) -> np.ndarray:
    """Rotation matrix to (qx, qy, qz, qw), via Shepperd's branch-free-ish method.

    Branching on the largest diagonal term keeps the square root away from zero,
    which a naive trace-only formula does not.
    """
    trace = R[0, 0] + R[1, 1] + R[2, 2]
    if trace > 0.0:
        s = 0.5 / np.sqrt(trace + 1.0)
        return np.array([
            (R[2, 1] - R[1, 2]) * s,
            (R[0, 2] - R[2, 0]) * s,
            (R[1, 0] - R[0, 1]) * s,
            0.25 / s,
        ])
    if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        return np.array([
            0.25 * s,
            (R[0, 1] + R[1, 0]) / s,
            (R[0, 2] + R[2, 0]) / s,
            (R[2, 1] - R[1, 2]) / s,
        ])
    if R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        return np.array([
            (R[0, 1] + R[1, 0]) / s,
            0.25 * s,
            (R[1, 2] + R[2, 1]) / s,
            (R[0, 2] - R[2, 0]) / s,
        ])
    s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
    return np.array([
        (R[0, 2] + R[2, 0]) / s,
        (R[1, 2] + R[2, 1]) / s,
        0.25 * s,
        (R[1, 0] - R[0, 1]) / s,
    ])


def write_tum(path: str, poses: Sequence[np.ndarray], timestamps: Sequence[float]) -> None:
    """TUM format: timestamp tx ty tz qx qy qz qw. Read by evo and most SLAM tools."""
    with open(path, "w") as fh:
        for pose, ts in zip(poses, timestamps):
            t = pose[:3, 3]
            q = rotation_to_quaternion(pose[:3, :3])
            fh.write(
                f"{ts:.9f} {t[0]:.7f} {t[1]:.7f} {t[2]:.7f} "
                f"{q[0]:.7f} {q[1]:.7f} {q[2]:.7f} {q[3]:.7f}\n"
            )


def write_kitti(path: str, poses: Sequence[np.ndarray]) -> None:
    """KITTI format: the 3x4 pose flattened row-major, one line per frame."""
    with open(path, "w") as fh:
        for pose in poses:
            fh.write(" ".join(f"{v:.9e}" for v in pose[:3, :4].reshape(-1)) + "\n")


def read_tum(path: str) -> tuple[List[float], List[np.ndarray]]:
    """Inverse of write_tum, for downstream consumers."""
    timestamps: List[float] = []
    poses: List[np.ndarray] = []
    with open(path) as fh:
        for line in fh:
            if not line.strip() or line.startswith("#"):
                continue
            vals = [float(v) for v in line.split()]
            ts, tx, ty, tz, qx, qy, qz, qw = vals
            n = np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
            qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
            R = np.array([
                [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
            ])
            pose = np.eye(4)
            pose[:3, :3] = R
            pose[:3, 3] = (tx, ty, tz)
            timestamps.append(ts)
            poses.append(pose)
    return timestamps, poses
