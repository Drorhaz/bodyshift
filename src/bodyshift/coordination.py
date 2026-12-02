"""Coordination metrics that compare a later session with a person's own baseline.

* ``vaf``                  variance of B captured by A's frozen PCA basis
* ``participation_ratio``  effective number of dimensions used
* ``jcvpca``               which body links gained or lost weight in the shared
                           movement patterns (joint-contribution-variation PCA)
* ``divergence_vs_floor``  is a cross-session change larger than the person's own
                           same-day repeat variability?

Every function takes plain (n_frames, n_features) data, so it works on rotation
vectors, angular speeds or any other per-frame feature matrix.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

AXES = ("rx", "ry", "rz")


def _as_array(x) -> np.ndarray:
    arr = x.to_numpy(dtype=float) if isinstance(x, pd.DataFrame) else np.asarray(x, dtype=float)
    if arr.ndim != 2:
        raise ValueError("expected a 2-D (frames x features) array")
    if not np.all(np.isfinite(arr)):
        raise ValueError("data contains NaN/inf; drop or mask gap frames first")
    return arr


def n_components_for(A, threshold: float = 0.90) -> int:
    """Smallest number of PCs of A whose cumulative explained variance reaches ``threshold``."""
    a = _as_array(A)
    pca = PCA(n_components=min(a.shape)).fit(a - a.mean(axis=0))
    m = int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), threshold) + 1)
    return min(m, min(a.shape))


def vaf(A, B, threshold: float = 0.90, n_components: int | None = None) -> float:
    """Fraction of B's variance explained by A's top PCs (A's basis is frozen).

    1.0 means B moves entirely within the coordination space A used.
    Lower values mean B explores directions A did not use.
    """
    a, b = _as_array(A), _as_array(B)
    m = n_components or n_components_for(a, threshold)
    basis = PCA(n_components=m).fit(a - a.mean(axis=0)).components_      # (m, p)
    bc = b - b.mean(axis=0)
    total = float(np.sum(bc ** 2))
    if total == 0.0:
        raise ValueError("B has zero variance")
    return float(np.sum((bc @ basis.T) ** 2) / total)


def participation_ratio(X) -> float:
    """(sum of eigenvalues)^2 / sum of squared eigenvalues of the covariance.

    Ranges from 1 (one dominant pattern) to n_features (all directions equal).
    """
    x = _as_array(X)
    eig = np.clip(np.linalg.eigvalsh(np.cov(x, rowvar=False)), 0.0, None)
    return float(eig.sum() ** 2 / np.sum(eig ** 2))


# --- jcvPCA -----------------------------------------------------------------
# Order of operations follows the published method: centre A; PCA on A; centre B
# independently; project B into A's space; PCA on the projected B; re-express
# B's components in feature space; compare absolute loadings.

def jcvpca(A: pd.DataFrame, B: pd.DataFrame, threshold: float = 0.90,
           n_components: int | None = None) -> dict:
    """Axis-level joint-contribution change of B relative to reference A."""
    features = list(A.columns)
    if list(B.columns) != features:
        raise ValueError("A and B must have identical columns in the same order")
    a, b = _as_array(A), _as_array(B)
    m = n_components or n_components_for(a, threshold)

    pca_a = PCA(n_components=m).fit(a - a.mean(axis=0))
    frame_a = pca_a.components_                                    # (m, p)
    b_proj = (b - b.mean(axis=0)) @ frame_a.T                      # (n, m)
    pca_b = PCA(n_components=m).fit(b_proj)
    b_reproj = pca_b.components_ @ frame_a                          # (m, p)

    abs_a, abs_b = np.abs(frame_a), np.abs(b_reproj)
    return {
        "features": features,
        "n_components": m,
        "explained_variance_A": pca_a.explained_variance_ratio_,
        "abs_loadings_A": abs_a,
        "abs_loadings_B": abs_b,
        "delta_axis": abs_b - abs_a,
    }


def jcvpca_links(result: dict, weighted: bool = True) -> pd.DataFrame:
    """Collapse axis-level jcvPCA to one value per link.

    Per PC, a link's weight is the root-sum-square of its rx/ry/rz loadings; the
    link change is weight_B - weight_A. With ``weighted=True`` the per-PC changes
    are averaged using A's explained-variance ratios.
    """
    feats = result["features"]
    links = list(dict.fromkeys(f[:-3] for f in feats))
    idx = {f: i for i, f in enumerate(feats)}
    evr = result["explained_variance_A"]
    w = evr / evr.sum() if weighted else np.full(len(evr), 1.0 / len(evr))
    rows = []
    for link in links:
        cols = [idx[f"{link}_{ax}"] for ax in AXES]
        rss_a = np.sqrt(np.sum(result["abs_loadings_A"][:, cols] ** 2, axis=1))
        rss_b = np.sqrt(np.sum(result["abs_loadings_B"][:, cols] ** 2, axis=1))
        rows.append({"link": link, "weight_A": float(w @ rss_a),
                     "weight_B": float(w @ rss_b), "change": float(w @ (rss_b - rss_a))})
    return pd.DataFrame(rows)


def link_variance_shift(A: pd.DataFrame, B: pd.DataFrame) -> pd.DataFrame:
    """Each link's share of total movement variance in A and B, and the change.

    A simple, model-free complement to jcvPCA: jcvPCA describes how weights move
    *within* the baseline's coordination space, while this shows where new
    variance appears, including directions the baseline did not use.
    """
    def shares(df: pd.DataFrame) -> pd.Series:
        var = df.var()
        per_link = var.groupby([c[:-3] if c.endswith(tuple(f"_{a}" for a in AXES)) else c
                                for c in df.columns], sort=False).sum()
        return per_link / per_link.sum()

    a, b = shares(A), shares(B)
    return pd.DataFrame({"link": a.index, "share_A": a.to_numpy(), "share_B": b[a.index].to_numpy(),
                         "change": (b[a.index] - a).to_numpy()})


# --- meaningful change -----------------------------------------------------

@dataclass
class Divergence:
    divergence: float      # 1 - VAF(baseline -> later)
    noise_floor: float     # 1 - VAF(baseline repeat 1 -> repeat 2), same day
    exceeds_floor: bool

    @property
    def ratio(self) -> float:
        return self.divergence / self.noise_floor if self.noise_floor > 0 else np.inf


def divergence_vs_floor(baseline_r1, baseline_r2, later, threshold: float = 0.90) -> Divergence:
    """Compare a later session with a person's own same-day repeat variability.

    A change counts as larger than noise only if the later session diverges from
    the baseline basis more than the baseline's own second repetition does.
    Day-to-day variability (sleep, mood, stress) is not captured by this floor.
    """
    floor = 1.0 - vaf(baseline_r1, baseline_r2, threshold)
    div = 1.0 - vaf(baseline_r1, later, threshold)
    return Divergence(div, floor, div > floor)
