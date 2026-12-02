"""Quality control for marker or link time series before analysis.

Gaps (runs of NaN frames) are reported, never filled. Downstream code should
analyse only the frames this module marks usable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def find_gaps(track: np.ndarray, fs: float) -> pd.DataFrame:
    """Runs of missing frames in one track (any NaN in a row counts as missing)."""
    t = np.asarray(track, dtype=float)
    missing = ~np.all(np.isfinite(t.reshape(len(t), -1)), axis=1)
    rows, start = [], None
    for i, m in enumerate(np.append(missing, False)):
        if m and start is None:
            start = i
        elif not m and start is not None:
            rows.append({"start_frame": start, "end_frame": i - 1, "n_frames": i - start,
                         "seconds": (i - start) / fs,
                         "touches_edge": start == 0 or i == len(t)})
            start = None
    return pd.DataFrame(rows, columns=["start_frame", "end_frame", "n_frames", "seconds", "touches_edge"])


def gap_report(tracks: dict[str, np.ndarray], fs: float, max_gap_s: float = 0.25) -> pd.DataFrame:
    """Per-track coverage, longest gap and a usable / review / exclude label."""
    rows = []
    for name, tr in tracks.items():
        g = find_gaps(tr, fs)
        n = len(tr)
        missing = int(g["n_frames"].sum()) if len(g) else 0
        longest = float(g["seconds"].max()) if len(g) else 0.0
        coverage = 1.0 - missing / n
        status = "usable" if longest <= max_gap_s and coverage >= 0.98 else \
                 "review" if coverage >= 0.90 else "exclude"
        rows.append({"track": name, "coverage": coverage, "n_gaps": len(g),
                     "longest_gap_s": longest, "status": status})
    return pd.DataFrame(rows)


def usable_mask(df: pd.DataFrame) -> np.ndarray:
    """Frames where every column is finite."""
    return np.all(np.isfinite(df.to_numpy(dtype=float)), axis=1)
