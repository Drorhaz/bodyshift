"""JcvPCA: joint contribution variation based on PCA, read against natural variability.

Method: Dubois, Roby-Brami, Parry & Jarrassé (2025). *JcvPCA and JsvCRP: a set of
metrics to evaluate changes in joint coordination strategies.* PLOS ONE 20(8):
e0325792. https://doi.org/10.1371/journal.pone.0325792

Order of operations (paper section 2.1):
  1. centre the reference dataset A (no scaling) and run PCA on it
  2. centre B independently and project it into A's PCA frame
  3. run PCA on the projected B
  4. re-express B's components in joint space (Joint Reprojection Weight, JRW)
  5. JcvPCA = |JRW_B| - |JRW_A|: positive means the joint is used more in B
  6. optionally weight each PC by A's explained variance

The paper suggests m = p + 1 PCs, where p is the number of degrees of freedom the
task needs; when p is unknown, ``select_m`` picks m from a cumulative-variance threshold.

Each body link has three rotation-vector axes (rx, ry, rz); a link's weight in a PC
is the root-sum-square of its three axis loadings.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

AXES = ("rx", "ry", "rz")


def _check(df: pd.DataFrame) -> np.ndarray:
    x = df.to_numpy(dtype=float)
    if not np.all(np.isfinite(x)):
        raise ValueError("data contains NaN/inf; drop or mask gap frames first")
    return x


def select_m(A: pd.DataFrame, variance_threshold: float = 0.80) -> int:
    """Smallest number of PCs of A (centred, unscaled) reaching the cumulative variance threshold."""
    a = _check(A)
    pca = PCA(n_components=min(a.shape)).fit(a - a.mean(axis=0))
    m = int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), variance_threshold) + 1)
    return min(m, min(a.shape))


def jcvpca(A: pd.DataFrame, B: pd.DataFrame, variance_threshold: float = 0.80,
           m: int | None = None) -> dict:
    """Axis-level JcvPCA of B relative to the reference A."""
    if list(A.columns) != list(B.columns):
        raise ValueError("A and B must have identical columns in the same order")
    a, b = _check(A), _check(B)
    m = m or select_m(A, variance_threshold)

    pca_a = PCA(n_components=m).fit(a - a.mean(axis=0))
    frame_a = pca_a.components_                              # (m, features)
    b_proj = (b - b.mean(axis=0)) @ frame_a.T                # B in A's frame
    pca_b = PCA(n_components=m).fit(b_proj)
    jrw_b = pca_b.components_ @ frame_a                      # B's PCs in joint space

    return {
        "features": list(A.columns),
        "m": m,
        "variance_threshold": variance_threshold,
        "evr_A": pca_a.explained_variance_ratio_,
        "jrw_A": np.abs(frame_a),
        "jrw_B": np.abs(jrw_b),
        "jcvpca_axis": np.abs(jrw_b) - np.abs(frame_a),
    }


def link_table(result: dict) -> pd.DataFrame:
    """Per-PC, per-link JRW (root-sum-square over rx/ry/rz) and the JcvPCA change."""
    feats = result["features"]
    idx = {f: i for i, f in enumerate(feats)}
    links = list(dict.fromkeys(f[:-3] for f in feats))
    rows = []
    for pc in range(result["m"]):
        for link in links:
            cols = [idx[f"{link}_{ax}"] for ax in AXES]
            a = float(np.sqrt(np.sum(result["jrw_A"][pc, cols] ** 2)))
            b = float(np.sqrt(np.sum(result["jrw_B"][pc, cols] ** 2)))
            evr = float(result["evr_A"][pc])
            rows.append({"pc": pc + 1, "link": link, "JRW_A": a, "JRW_B": b,
                         "jcvpca": b - a, "evr_A": evr, "weighted_jcvpca": (b - a) * evr})
    return pd.DataFrame(rows)


def link_signed(table: pd.DataFrame, pcs: range | None = None, weighted: bool = True) -> pd.Series:
    """One signed value per link: the (explained-variance-weighted) sum across PCs.

    Sign is kept on purpose: a link can gain contribution (+) or lose it (-).
    ``pcs`` restricts the sum, e.g. ``range(1, p + 1)`` for the functional space.
    """
    t = table if pcs is None else table[table["pc"].isin(list(pcs))]
    col = "weighted_jcvpca" if weighted else "jcvpca"
    return t.groupby("link", sort=False)[col].sum()


def functional_null(table: pd.DataFrame, p: int, weighted: bool = True) -> pd.DataFrame:
    """Split link changes into the functional space (PC1..p) and the null space (PCp+1..m)."""
    m = int(table["pc"].max())
    return pd.DataFrame({"functional": link_signed(table, range(1, p + 1), weighted),
                         "null": link_signed(table, range(p + 1, m + 1), weighted)})


def region_rollup(signed: pd.Series, regions: dict[str, str]) -> pd.Series:
    """Mean signed link change per body region."""
    return signed.groupby(signed.index.map(regions)).mean()


# --- natural variability (paper, section 2.4) ---------------------------------

def null_draws(A: pd.DataFrame, n_splits: int = 15, n_blocks: int = 10,
               variance_threshold: float = 0.80, seed: int = 0) -> pd.DataFrame:
    """Signed JcvPCA change between random halves of the reference condition.

    Following the paper, the reference dataset is shuffled and split in two, JcvPCA is
    computed between the halves, and this is repeated (15 times in the paper). The
    paper splits repetitions of the task; with one continuous recording, contiguous
    blocks play the role of repetitions, which keeps the temporal autocorrelation of
    movement inside each half. Returns one column per split, one row per link.
    """
    rng = np.random.default_rng(seed)
    blocks = np.array_split(np.arange(len(A)), n_blocks)
    vals = []
    for _ in range(n_splits):
        order = rng.permutation(n_blocks)
        h1 = np.concatenate([blocks[i] for i in sorted(order[: n_blocks // 2])])
        h2 = np.concatenate([blocks[i] for i in sorted(order[n_blocks // 2:])])
        vals.append(link_signed(link_table(jcvpca(A.iloc[h1], A.iloc[h2], variance_threshold))))
    return pd.concat(vals, axis=1, ignore_index=True)


def natural_variability(A: pd.DataFrame, n_splits: int = 15, n_blocks: int = 10,
                        variance_threshold: float = 0.80, seed: int = 0) -> pd.DataFrame:
    """Per link: mean, standard error and standard deviation of the split-half changes."""
    v = null_draws(A, n_splits, n_blocks, variance_threshold, seed)
    sd = v.std(axis=1, ddof=1)
    return pd.DataFrame({"mean": v.mean(axis=1), "se": sd / np.sqrt(n_splits), "sd": sd})


def compare(A: pd.DataFrame, B: pd.DataFrame, variance_threshold: float = 0.80,
            n_splits: int = 15, seed: int = 0) -> pd.DataFrame:
    """Per-link JcvPCA change of B relative to A, read against A's natural variability.

    ``beyond_se``  the paper's rule: outside mean +/- standard error of the splits
    ``beyond_2sd`` a more conservative reading of the same distribution: outside
                   mean +/- 2 standard deviations
    """
    nv = natural_variability(A, n_splits=n_splits, variance_threshold=variance_threshold, seed=seed)
    change = link_signed(link_table(jcvpca(A, B, variance_threshold)))
    out = pd.concat([change.rename("change"), nv], axis=1)
    dev = (out["change"] - out["mean"]).abs()
    out["beyond_se"] = dev > out["se"]
    out["beyond_2sd"] = dev > 2 * out["sd"]
    return out
