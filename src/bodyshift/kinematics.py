"""From global bone orientations to link features.

Pipeline (the same steps used on OptiTrack/Motive data in the thesis):

1. relative link quaternion   q_rel = inv(q_parent) * q_child
2. sign-continuity correction along time (q and -q are the same rotation)
3. SO(3) log map to rotation vectors (rx, ry, rz)
4. zero-phase Butterworth low-pass in the tangent space
5. optional: angular speed per link, |d(rotvec)/dt|

Quaternions use SciPy order [x, y, z, w]. No z-scoring or normalisation is applied.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

from .skeleton import Skeleton


def relative_quaternions(parent_q: np.ndarray, child_q: np.ndarray) -> np.ndarray:
    """q_rel = inv(q_parent) * q_child for aligned (n, 4) arrays."""
    parent_q = np.asarray(parent_q, dtype=float)
    child_q = np.asarray(child_q, dtype=float)
    if parent_q.shape != child_q.shape or parent_q.ndim != 2 or parent_q.shape[1] != 4:
        raise ValueError("parent_q and child_q must both have shape (n, 4)")
    return (Rotation.from_quat(parent_q).inv() * Rotation.from_quat(child_q)).as_quat()


def sign_continuity(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Flip quaternions whose sign jumps relative to the previous frame.

    Returns the corrected array and a boolean mask of flipped frames.
    """
    q = np.asarray(q, dtype=float)
    if q.ndim != 2 or q.shape[1] != 4:
        raise ValueError("q must have shape (n, 4)")
    out = q.copy()
    flipped = np.zeros(len(q), dtype=bool)
    for i in range(1, len(q)):
        if float(np.dot(out[i], out[i - 1])) < 0.0:
            out[i] = -out[i]
            flipped[i] = True
    return out, flipped


def to_rotvec(q: np.ndarray) -> np.ndarray:
    """Quaternions [x, y, z, w] to rotation vectors (radians)."""
    return Rotation.from_quat(np.asarray(q, dtype=float)).as_rotvec()


def lowpass(x: np.ndarray, fs: float, cutoff_hz: float = 10.0, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth low-pass applied column-wise.

    Only contiguous finite stretches long enough for ``sosfiltfilt`` are filtered;
    everything else is returned as NaN so gaps are never silently bridged.
    """
    x = np.asarray(x, dtype=float)
    squeeze = x.ndim == 1
    if squeeze:
        x = x[:, None]
    sos = butter(order, cutoff_hz / (fs / 2.0), btype="low", output="sos")
    ntaps = 2 * sos.shape[0] + 1 - min((sos[:, 2] == 0).sum(), (sos[:, 5] == 0).sum())
    min_len = 3 * int(ntaps) + 1

    out = np.full_like(x, np.nan)
    finite = np.all(np.isfinite(x), axis=1)
    start = None
    for i in range(len(finite) + 1):
        ok = finite[i] if i < len(finite) else False
        if ok and start is None:
            start = i
        elif not ok and start is not None:
            if i - start >= min_len:
                out[start:i] = sosfiltfilt(sos, x[start:i], axis=0)
            start = None
    return out[:, 0] if squeeze else out


def link_rotvecs(
    global_q: dict[str, np.ndarray],
    skeleton: Skeleton,
    fs: float,
    cutoff_hz: float | None = 10.0,
) -> pd.DataFrame:
    """Filtered parent-child rotation vectors for every link.

    ``global_q`` maps bone name -> (n_frames, 4) global quaternions.
    Returns a DataFrame with columns ``<link>_rx``, ``<link>_ry``, ``<link>_rz``.
    """
    cols: dict[str, np.ndarray] = {}
    for parent, child in skeleton.links:
        q_rel, _ = sign_continuity(relative_quaternions(global_q[parent], global_q[child]))
        rv = to_rotvec(q_rel)
        if cutoff_hz is not None:
            rv = lowpass(rv, fs, cutoff_hz)
        for k, axis in enumerate(("rx", "ry", "rz")):
            cols[f"{child}_{axis}"] = rv[:, k]
    return pd.DataFrame(cols)


def angular_speed(rotvec_df: pd.DataFrame, fs: float) -> pd.DataFrame:
    """Per-link angular speed |d(rotvec)/dt| in rad/s (one column per link)."""
    links = sorted({c[:-3] for c in rotvec_df.columns if c.endswith(("_rx", "_ry", "_rz"))},
                   key=lambda name: list(rotvec_df.columns).index(f"{name}_rx"))
    out = {}
    for link in links:
        rv = rotvec_df[[f"{link}_rx", f"{link}_ry", f"{link}_rz"]].to_numpy()
        d = np.gradient(rv, axis=0) * fs
        out[link] = np.linalg.norm(d, axis=1)
    return pd.DataFrame(out)


def forward_kinematics(global_q: dict[str, np.ndarray], skeleton: Skeleton,
                       root_position: np.ndarray | None = None) -> np.ndarray:
    """Joint positions (n_frames, n_bones, 3) from global orientations and rest offsets."""
    n = len(next(iter(global_q.values())))
    pos = np.zeros((n, len(skeleton.bones), 3))
    for i, (bone, parent) in enumerate(zip(skeleton.bones, skeleton.parents)):
        if parent < 0:
            pos[:, i] = skeleton.offsets[i] if root_position is None else root_position
            continue
        r_parent = Rotation.from_quat(global_q[skeleton.bones[parent]])
        pos[:, i] = pos[:, parent] + r_parent.apply(skeleton.offsets[i])
    return pos
