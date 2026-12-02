"""JcvPCA: joint contribution variation based on PCA, with a natural-variability floor.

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


# --- natural variability -----------------------------------------------------

TIERS = {
    "S0": "within natural variability",
    "S1": "exceeds the floor, but direction depends on which baseline repetition is the reference",
    "S2": "exceeds the floor, and direction is stable under both baseline references",
}


def nv_profile(t1_r1: pd.DataFrame, t1_r2: pd.DataFrame, later: pd.DataFrame,
               variance_threshold: float = 0.80, eps: float = 1e-6) -> pd.DataFrame:
    """Compare a later session with the same-day repetition floor, link by link.

    * floor        JcvPCA(T1_R1 -> T1_R2): what changes between two repetitions of the
                   same task on the same day
    * change       JcvPCA(T1_R1 -> later)
    * change_rev   JcvPCA(T1_R2 -> later): the same comparison anchored on the other
                   repetition, used to check that the direction does not depend on
                   which repetition was chosen as the reference

    Tier S0: |change| <= |floor|. S1: exceeds but direction unstable. S2: exceeds and stable.
    """
    nv = link_signed(link_table(jcvpca(t1_r1, t1_r2, variance_threshold)))
    ch = link_signed(link_table(jcvpca(t1_r1, later, variance_threshold)))
    rev = link_signed(link_table(jcvpca(t1_r2, later, variance_threshold)))
    out = pd.DataFrame({"floor": nv, "change": ch, "change_rev": rev})
    exceed = out["change"].abs() > out["floor"].abs()
    stable = (np.sign(out["change"]) == np.sign(out["change_rev"])) & (out["change"] != 0)
    out["tier"] = np.where(~exceed, "S0", np.where(stable, "S2", "S1"))
    out["floor_unstable"] = out["floor"].abs() < eps
    out["ratio"] = out["change"].abs() / (out["floor"].abs() + eps)
    return out


def split_half_floor(A: pd.DataFrame, n_splits: int = 15, n_blocks: int = 10,
                     variance_threshold: float = 0.80, seed: int = 0) -> pd.DataFrame:
    """Natural-variability threshold from repeated random splits of one condition.

    The paper shuffles the repetitions of the reference condition, splits them in two,
    computes JcvPCA between the halves and repeats this 15 times. With one continuous
    recording, contiguous blocks play the role of repetitions. Returns per-link mean
    and standard error of the signed change; a later change outside mean +/- SE can be
    read as a change in coordination strategy.
    """
    rng = np.random.default_rng(seed)
    blocks = np.array_split(np.arange(len(A)), n_blocks)
    vals = []
    for _ in range(n_splits):
        order = rng.permutation(n_blocks)
        h1 = np.concatenate([blocks[i] for i in sorted(order[: n_blocks // 2])])
        h2 = np.concatenate([blocks[i] for i in sorted(order[n_blocks // 2:])])
        vals.append(link_signed(link_table(jcvpca(A.iloc[h1], A.iloc[h2], variance_threshold))))
    v = pd.concat(vals, axis=1)
    return pd.DataFrame({"mean": v.mean(axis=1), "se": v.std(axis=1, ddof=1) / np.sqrt(n_splits)})


# --- diagnostic --------------------------------------------------------------

def subspace_coverage(A: pd.DataFrame, B: pd.DataFrame, variance_threshold: float = 0.80) -> dict:
    """How much of B lives in A's retained PCA subspace.

    JcvPCA describes re-weighting *inside* A's subspace. If B uses directions A did not
    (low coverage), those changes are invisible to JcvPCA, so every result should be read
    together with its coverage band (adequate >= 0.75, limited >= 0.50, else severe).
    """
    a, b = _check(A), _check(B)
    m = select_m(A, variance_threshold)
    frame = PCA(n_components=m).fit(a - a.mean(axis=0)).components_
    bc = b - b.mean(axis=0)
    cov_abs = 1.0 - float(np.sum((bc - bc @ frame.T @ frame) ** 2)) / float(np.sum(bc ** 2))
    b_top = float(np.cumsum(PCA(n_components=m).fit(bc).explained_variance_ratio_)[m - 1])
    rel = cov_abs / b_top
    band = "adequate" if rel >= 0.75 else "limited" if rel >= 0.50 else "severe"
    return {"m": m, "coverage_abs": cov_abs, "coverage_rel": rel, "band": band}
