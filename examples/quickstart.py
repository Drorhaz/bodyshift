"""End-to-end demo on synthetic people. Regenerates every figure in docs/img/.

    python examples/quickstart.py
"""

from pathlib import Path

import pandas as pd

from bodyshift import compare, default_skeleton, forward_kinematics, link_rotvecs, select_m
from bodyshift.synthetic import make_person, reweight, simulate
from bodyshift.viz import animate_skeletons, plot_comparisons

FS = 60.0
OUT = Path(__file__).resolve().parents[1] / "docs" / "img"
OUT.mkdir(parents=True, exist_ok=True)
sk = default_skeleton()

# Three simulated people: a reference session (T1) and a later session (T3).
people = {
    "Person A: starts using the legs": ({"left_leg": 2.5, "right_leg": 2.5,
                                         "left_arm": 0.5, "right_arm": 0.5}, 10),
    "Person B: shifts from right to left": ({"left_arm": 1.8, "left_leg": 1.8,
                                             "right_arm": 0.5, "right_leg": 0.5}, 11),
    "Person C: no change": ({}, 12),
}

results, summary, gif = {}, [], []
for title, (gains, seed) in people.items():
    base = make_person(title, seed)
    later = reweight(base, gains) if gains else base
    q_t1 = simulate(base, 180, FS, seed=1)
    q_t3 = simulate(later, 90, FS, seed=3)
    t1 = link_rotvecs(q_t1, sk, FS).dropna()
    t3 = link_rotvecs(q_t3, sk, FS).dropna()

    res = compare(t1, t3, variance_threshold=0.80, n_splits=15)
    results[title] = res
    summary.append({"person": title, "m": select_m(t1, 0.80),
                    "beyond_SE (paper)": int(res["beyond_se"].sum()),
                    "beyond_2SD": int(res["beyond_2sd"].sum()), "links": len(res)})
    if title.startswith(("Person A", "Person B")):
        gif += [forward_kinematics(q_t1, sk), forward_kinematics(q_t3, sk)]

plot_comparisons(results, sk.link_names, OUT / "comparisons.png")
animate_skeletons(gif, sk, OUT / "skeletons.gif", titles=["A · T1", "A · T3", "B · T1", "B · T3"],
                  fs=FS, step=2)
print(pd.DataFrame(summary).to_string(index=False))
print(f"\nFigures written to {OUT}")
