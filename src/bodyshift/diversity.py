"""Motor Diversity Index (MDI).

Session-level kinematic features (one row per participant x session) are
z-scored and projected onto a shared PCA. A participant's MDI is the
variance-weighted distance their scores move between two sessions, using the
first ``k`` components:

    MDI = sqrt( sum_i w_i * (score_last_i - score_first_i)^2 ),  w_i = EVR_i / sum(EVR_1..k)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def motor_diversity_index(features: pd.DataFrame, participant: str = "participant",
                          session: str = "session", first: str = "first", last: str = "last",
                          k: int = 3) -> pd.DataFrame:
    """Return one row per participant with the MDI and per-PC deltas."""
    feat_cols = [c for c in features.columns if c not in (participant, session)]
    x = StandardScaler().fit_transform(features[feat_cols].to_numpy(dtype=float))
    k = max(1, min(k, *x.shape))
    pca = PCA(n_components=k).fit(x)
    scores = pd.DataFrame(pca.transform(x), columns=[f"PC{i + 1}" for i in range(k)])
    scores[participant] = features[participant].to_numpy()
    scores[session] = features[session].to_numpy()

    evr = pca.explained_variance_ratio_
    w = evr / evr.sum()
    a = scores[scores[session] == first].set_index(participant)
    b = scores[scores[session] == last].set_index(participant)
    rows = []
    for pid in sorted(set(a.index) & set(b.index)):
        d = b.loc[pid, [f"PC{i + 1}" for i in range(k)]].to_numpy(float) - \
            a.loc[pid, [f"PC{i + 1}" for i in range(k)]].to_numpy(float)
        row = {participant: pid, "MDI": float(np.sqrt(np.sum(w * d ** 2)))}
        row.update({f"delta_PC{i + 1}": float(d[i]) for i in range(k)})
        rows.append(row)
    return pd.DataFrame(rows)
