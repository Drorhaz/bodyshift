"""From exploratory reading to calibrated inference. Regenerates docs/img/calibration.png
and docs/img/heterogeneity.png and prints the numbers quoted in the README.

    python examples/inference_demo.py      # about 4 minutes
"""

from pathlib import Path

import numpy as np
import pandas as pd

from bodyshift import bh_fdr, compare, default_skeleton, heterogeneity, link_rotvecs, person_test
from bodyshift.synthetic import make_person, reweight, simulate
from bodyshift.viz import plot_calibration, plot_heterogeneity

FS = 60.0
OUT = Path(__file__).resolve().parents[1] / "docs" / "img"
SK = default_skeleton()
REGIONS = ["trunk", "head", "left_arm", "right_arm", "left_leg", "right_leg"]


def sessions(person, later):
    t1 = link_rotvecs(simulate(person, 180, FS, seed=1), SK, FS).dropna()
    t3 = link_rotvecs(simulate(later, 90, FS, seed=3), SK, FS).dropna()
    return t1, t3


def run(people):
    """people: list of (base, later). Returns per-person tables, summaries, paper-rule results."""
    tables, summaries, paper = {}, [], []
    for i, (base, later) in enumerate(people):
        t1, t3 = sessions(base, later)
        tab, s = person_test(t1, t3, seed=i)
        tables[f"P{i + 1:02d}"] = tab
        summaries.append(s)
        paper.append(compare(t1, t3, n_splits=15, seed=i))
    return tables, pd.DataFrame(summaries), paper


rng = np.random.default_rng(2025)
N = 16

# 1. Calibration: people who do not change.
null_people = [(p, p) for p in (make_person(f"n{i}", 100 + i) for i in range(N))]
null_tab, null_sum, null_paper = run(null_people)

# 2. A heterogeneous cohort: each person re-weights two random regions up and two down.
het_people = []
for i in range(N):
    up, down = np.split(rng.permutation(REGIONS)[:4], 2)
    gains = {**{r: 2.0 for r in up}, **{r: 0.5 for r in down}}
    base = make_person(f"h{i}", 200 + i)
    het_people.append((base, reweight(base, gains)))
het_tab, het_sum, het_paper = run(het_people)

# 3. A homogeneous cohort: everyone moves from the arms to the legs.
hom_gains = {"left_leg": 2.0, "right_leg": 2.0, "left_arm": 0.5, "right_arm": 0.5}
hom_people = [(b, reweight(b, hom_gains)) for b in (make_person(f"g{i}", 300 + i) for i in range(N))]
hom_tab, hom_sum, hom_paper = run(hom_people)


def rates(tables, summaries, paper):
    return {
        "paper rule: mean ± SE": np.mean([r["beyond_se"].mean() for r in paper]),
        "mean ± 2 SD": np.mean([r["beyond_2sd"].mean() for r in paper]),
        "prediction interval: p < .05": np.mean([(t["p"] < 0.05).mean() for t in tables.values()]),
        "prediction interval + FDR": np.mean([t["significant"].mean() for t in tables.values()]),
        "omnibus test (people)": np.mean(summaries["omnibus_p"] < 0.05),
    }


cal = pd.DataFrame({"No change (false positives)": rates(null_tab, null_sum, null_paper),
                    "Heterogeneous change": rates(het_tab, het_sum, het_paper),
                    "Shared change": rates(hom_tab, hom_sum, hom_paper)})
print("Share of links (or people, for the omnibus row) flagged as changed:\n")
print((100 * cal).round(1).to_string())

meta_het, meta_hom = heterogeneity(het_tab), heterogeneity(hom_tab)
for name, m in [("heterogeneous", meta_het), ("shared", meta_hom)]:
    n_sig = int((bh_fdr(m["p_pooled"].to_numpy()) < 0.05).sum())
    print(f"\n{name} cohort: {n_sig}/{len(m)} links with a pooled change (FDR q < .05), "
          f"median I2 = {m['I2'].median():.2f}")
    print(m[["pooled", "ci_low", "ci_high", "p_pooled", "tau", "I2"]].round(3).to_string())

plot_calibration(cal, OUT / "calibration.png")
plot_heterogeneity({"Heterogeneous cohort": (het_tab, meta_het),
                    "Shared change (arms to legs)": (hom_tab, meta_hom)},
                   SK.link_names, OUT / "heterogeneity.png")
print(f"\nFigures written to {OUT}")
