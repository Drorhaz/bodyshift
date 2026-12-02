"""End-to-end demo on synthetic people. Regenerates every figure in docs/img/.

    python examples/quickstart.py
"""

from pathlib import Path

import pandas as pd

from bodyshift import (angular_speed, default_skeleton, divergence_vs_floor, forward_kinematics,
                       link_rotvecs, link_variance_shift,
                       participation_ratio)
from bodyshift.synthetic import make_person, reorganize, simulate
from bodyshift.viz import animate_skeletons, plot_divergence, plot_link_changes

FS = 120.0
OUT = Path(__file__).resolve().parents[1] / "docs" / "img"
OUT.mkdir(parents=True, exist_ok=True)
sk = default_skeleton()


def features(person, seed):
    q = simulate(person, seconds=30, fs=FS, seed=seed)
    rv = link_rotvecs(q, sk, FS).dropna()
    return q, rv, angular_speed(rv, FS)


# Three people. Each reorganizes differently over the course:
#   A recruits the legs, B recruits the trunk and head, C barely changes.
plans = {
    "Person A": ("left_leg", "right_leg"),
    "Person B": ("trunk", "head"),
    "Person C": (),
}

rows, link_tables, gif_positions = [], {}, []
for k, (name, regions) in enumerate(plans.items()):
    base = make_person(name, seed=10 + k)
    mid = reorganize(base, regions, strength=0.25, seed=100 + k) if regions else base
    late = reorganize(base, regions, strength=0.5, seed=100 + k) if regions else base

    q_r1, rv_r1, sp_r1 = features(base, seed=1)       # T1, repetition 1
    _, rv_r2, sp_r2 = features(base, seed=2)          # T1, repetition 2 (same day)
    _, rv_t2, sp_t2 = features(mid, seed=3)           # after 4 classes
    q_t3, rv_t3, sp_t3 = features(late, seed=4)       # after 10 classes

    for visit, sp in (("T2", sp_t2), ("T3", sp_t3)):
        d = divergence_vs_floor(sp_r1, sp_r2, sp, threshold=0.90)
        rows.append({"person": name, "visit": visit, "divergence": d.divergence,
                     "noise_floor": d.noise_floor, "exceeds_floor": d.exceeds_floor,
                     "PR_T1": participation_ratio(sp_r1), "PR_visit": participation_ratio(sp)})

    link_tables[name] = link_variance_shift(rv_r1, rv_t3)
    if name in ("Person A", "Person B"):
        gif_positions += [forward_kinematics(q_r1, sk), forward_kinematics(q_t3, sk)]

table = pd.DataFrame(rows)
baseline = pd.DataFrame({"person": table["person"].unique(), "visit": "T1", "divergence": 0.0})
baseline["noise_floor"] = table.groupby("person", sort=False)["noise_floor"].first().to_numpy()
plot_divergence(pd.concat([baseline, table[baseline.columns]]), OUT / "divergence.png")
plot_link_changes(link_tables["Person A"], OUT / "links_person_a.png",
                  "Person A, T1 to T3: legs take a larger share")
plot_link_changes(link_tables["Person B"], OUT / "links_person_b.png",
                  "Person B, T1 to T3: trunk and head take a larger share")
animate_skeletons(gif_positions, sk, OUT / "skeletons.gif",
                  titles=["A · T1", "A · T3", "B · T1", "B · T3"], fs=FS)

print(table.round(3).to_string(index=False))
print(f"\nFigures written to {OUT}")
