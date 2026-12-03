"""Calibrated per-person inference and between-person heterogeneity for JcvPCA.

Why this module exists
----------------------
``compare`` reproduces the paper's reading: a link has changed when the later session
falls outside mean +/- SE of the split-half changes. The standard error describes how
precisely the *mean* of the splits is known, and it shrinks as more splits are drawn.
A single later session is one new observation, so the question is whether it lies
outside the *spread* of the reference condition. That calls for a prediction interval,

    z = (change - mean) / (sd * sqrt(1 + 1/n)),     t-distributed with n - 1 df,

which does not shrink with n. On top of that, 18 links per person are 18 tests, so
p-values are corrected with Benjamini-Hochberg, and a single omnibus test asks whether
the person changed at all.

The second question is about a group. When people change in different directions,
an average over people can be zero although every person changed. ``heterogeneity``
treats each person as a study and runs a random-effects meta-analysis per link
(DerSimonian & Laird, 1986): the pooled change, the between-person spread tau, and
I^2, the share of the observed spread that is real disagreement between people rather
than measurement noise (Higgins & Thompson, 2002).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .coordination import jcvpca, link_signed, link_table, null_draws


def bh_fdr(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values)."""
    p = np.asarray(p, dtype=float)
    n = len(p)
    order = np.argsort(p)
    q = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(q, 0, 1)
    return out


def person_test(A: pd.DataFrame, B: pd.DataFrame, n_splits: int = 200, n_blocks: int = 12,
                variance_threshold: float = 0.80, alpha: float = 0.05,
                seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """Did this person's coordination change from A to B, and in which links?

    Returns a per-link table (change, null mean/sd, prediction z, p, BH q, significant)
    and a summary dict with the omnibus test: the sum of squared z across links,
    compared with the same statistic computed for every split-half draw, so the
    correlation between links is respected without assuming it away.
    """
    draws = null_draws(A, n_splits, n_blocks, variance_threshold, seed)
    n = draws.shape[1]
    change = link_signed(link_table(jcvpca(A, B, variance_threshold))).reindex(draws.index)
    mu, sd = draws.mean(axis=1), draws.std(axis=1, ddof=1)
    scale = sd * np.sqrt(1 + 1 / n)

    z = (change - mu) / scale
    p = pd.Series(2 * stats.t.sf(np.abs(z), df=n - 1), index=z.index)
    q = bh_fdr(p.to_numpy())

    z_null = draws.sub(mu, axis=0).div(scale, axis=0)
    t_obs = float((z ** 2).sum())
    t_null = (z_null ** 2).sum(axis=0).to_numpy()
    p_omni = (1 + np.sum(t_null >= t_obs)) / (n + 1)

    table = pd.DataFrame({"change": change, "null_mean": mu, "null_sd": sd, "z": z,
                          "p": p, "q": q, "significant": q < alpha})
    summary = {"omnibus_stat": t_obs, "omnibus_p": p_omni, "n_significant": int((q < alpha).sum()),
               "n_links": len(table), "n_splits": n}
    return table, summary


def heterogeneity(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Random-effects meta-analysis across people, one row per link.

    Each person contributes y = change - null_mean with variance v = null_sd^2 (1 + 1/n):
    their own measurement noise. Columns:

    ``pooled``     random-effects mean change across people
    ``ci_low/high`` its 95% confidence interval
    ``p_pooled``   test of a shared group-level change
    ``tau``        between-person standard deviation of the true change
    ``I2``         share of the observed spread due to real between-person differences
    ``p_Q``        Cochran's Q test of heterogeneity
    """
    names = list(tables)
    links = tables[names[0]].index
    rows = []
    for link in links:
        y = np.array([tables[k].at[link, "change"] - tables[k].at[link, "null_mean"] for k in names])
        v = np.array([tables[k].at[link, "null_sd"] ** 2 for k in names])
        w = 1 / v
        y_fe = np.sum(w * y) / np.sum(w)
        Q = float(np.sum(w * (y - y_fe) ** 2))
        df = len(y) - 1
        c = np.sum(w) - np.sum(w ** 2) / np.sum(w)
        tau2 = max(0.0, (Q - df) / c)
        w_re = 1 / (v + tau2)
        mu = np.sum(w_re * y) / np.sum(w_re)
        se = np.sqrt(1 / np.sum(w_re))
        rows.append({"link": link, "pooled": mu, "ci_low": mu - 1.96 * se, "ci_high": mu + 1.96 * se,
                     "p_pooled": 2 * stats.norm.sf(abs(mu / se)), "tau": np.sqrt(tau2),
                     "I2": max(0.0, (Q - df) / Q) if Q > 0 else 0.0, "Q": Q,
                     "p_Q": stats.chi2.sf(Q, df)})
    return pd.DataFrame(rows).set_index("link")
