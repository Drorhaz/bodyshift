"""End-to-end demo on synthetic people. Regenerates every figure in docs/img/.

    python examples/quickstart.py
"""

from pathlib import Path

import pandas as pd

from bodyshift import (default_skeleton, forward_kinematics, link_rotvecs, nv_profile, select_m,
                       subspace_coverage)
from bodyshift.synthetic import make_person, reweight, simulate
from bodyshift.viz import animate_skeletons, plot_nv_profiles

FS, SECONDS = 60.0, 90
OUT = Path(__file__).resolve().parents[1] / "docs" / "img"
OUT.mkdir(parents=True, exist_ok=True)
sk = default_skeleton()

# Three simulated people. T1 has two same-day repetitions (R1, R2); T3 is later.
people = {
    "Person A: starts using the legs": ({"left_leg": 2.5, "right_leg": 2.5,
                                         "left_arm": 0.5, "right_arm": 0.5}, 10),
    "Person B: shifts from right to left": ({"left_arm": 1.8, "left_leg": 1.8,
                                             "right_arm": 0.5, "right_leg": 0.5}, 11),
    "Person C: no change": ({}, 12),
}

profiles, summary, gif = {}, [], []
for title, (gains, seed) in people.items():
    base = make_person(title, seed)
    later = reweight(base, gains) if gains else base
    q_r1 = simulate(base, SECONDS, FS, seed=1)
    q_t3 = simulate(later, SECONDS, FS, seed=3)
    r1 = link_rotvecs(q_r1, sk, FS).dropna()
    r2 = link_rotvecs(simulate(base, SECONDS, FS, seed=2), sk, FS).dropna()
    t3 = link_rotvecs(q_t3, sk, FS).dropna()

    prof = nv_profile(r1, r2, t3, variance_threshold=0.80)
    cov = subspace_coverage(r1, t3, variance_threshold=0.80)
    profiles[title] = (prof, cov["band"])
    summary.append({"person": title, "m": select_m(r1, 0.80),
                    **prof["tier"].value_counts().reindex(["S0", "S1", "S2"], fill_value=0).to_dict(),
                    "coverage_rel": round(cov["coverage_rel"], 2), "coverage": cov["band"]})
    if title.startswith(("Person A", "Person B")):
        gif += [forward_kinematics(q_r1, sk), forward_kinematics(q_t3, sk)]

plot_nv_profiles(profiles, sk.link_names, OUT / "nv_profiles.png")
animate_skeletons(gif, sk, OUT / "skeletons.gif", titles=["A · T1", "A · T3", "B · T1", "B · T3"], fs=FS,
                  step=2)
print(pd.DataFrame(summary).to_string(index=False))
print(f"\nFigures written to {OUT}")
