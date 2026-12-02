# bodyshift

**Measure how each person's whole-body movement coordination shifts from their own baseline.**

<p align="center">
  <img src="docs/img/skeletons.gif" width="100%" alt="Two simulated people at baseline (T1, blue) and after practice (T3, orange)">
</p>

Most movement studies ask whether a group changes in the same direction. In improvised
practice there is no single correct movement, and people change in their own ways: one
person starts to use the legs, another the trunk. `bodyshift` compares every person with
**themselves**, and only calls a change real when it is larger than that person's own
same-day variability.

It grew out of my M.Sc. thesis at the Sagol School of Neuroscience, Tel Aviv University
(supervisors: Prof. Jason Friedman and Prof. Yossi Yovel), which studies coordination
changes during Gaga movement practice with full-body motion capture.

> All data in this repository is **synthetic**. Participant recordings are never published.

---

## What it measures

<p align="center">
  <img src="docs/img/divergence.png" width="92%" alt="Divergence from own baseline at T2 and T3 against each person's noise floor">
</p>

**Divergence from own baseline.** Each person's T1 session defines a frozen PCA
coordination space. Later sessions are scored by how much of their variance falls
*outside* it (1 − VAF). The grey band is the person's own noise floor: how far their
second same-day repetition already drifts. Persons A and B clearly exceed it; Person C
does not, so C's change is not interpreted.

<p align="center">
  <img src="docs/img/links_person_a.png" width="45%" alt="Person A: legs take a larger share">
  <img src="docs/img/links_person_b.png" width="45%" alt="Person B: trunk and head take a larger share">
</p>

**Where the change happens.** The same overall divergence can come from very different
bodies. Person A shifts movement into the legs; Person B into the trunk and head.

## Methods included

| Module | What it does |
|---|---|
| `kinematics` | Global bone quaternions → parent-child relative quaternions → sign continuity → rotation vectors → zero-phase Butterworth low-pass → per-link angular speed. Gaps are never bridged. |
| `coordination.vaf` | Variance of a later session captured by the baseline's frozen PCA basis (components chosen to reach 90% of baseline variance). |
| `coordination.participation_ratio` | Effective number of coordination dimensions in use, (Σλ)² / Σλ². |
| `coordination.jcvpca` | Joint-contribution-variation PCA: which links gain or lose weight in the baseline's shared movement patterns. |
| `coordination.link_variance_shift` | Model-free view of where new variance appears, including directions the baseline never used. |
| `coordination.divergence_vs_floor` | Change versus the person's same-day repeat variability. |
| `diversity.motor_diversity_index` | Variance-weighted PCA distance between first and last session (from my earlier course project, n = 7). |
| `qc` | Gap detection and per-track coverage labels before any analysis. |
| `synthetic` | Simulated people with individual coordination styles, for demos and tests. |

## Quick start

```bash
git clone https://github.com/Drorhaz/bodyshift.git
cd bodyshift
pip install -e ".[dev]"
python examples/quickstart.py   # regenerates every figure above
pytest                          # 7 tests
```

```python
from bodyshift import default_skeleton, link_rotvecs, angular_speed, divergence_vs_floor
from bodyshift.synthetic import make_person, reorganize, simulate

sk, fs = default_skeleton(), 120.0
person = make_person("A", seed=1)
later = reorganize(person, regions=("left_leg", "right_leg"))

speeds = lambda p, seed: angular_speed(link_rotvecs(simulate(p, fs=fs, seed=seed), sk, fs).dropna(), fs)
result = divergence_vs_floor(speeds(person, 1), speeds(person, 2), speeds(later, 3))
print(result)   # Divergence(divergence=..., noise_floor=..., exceeds_floor=True)
```

## Limitations

- The same-day noise floor does not capture day-to-day variability (sleep, mood, stress).
  Without a control group, cross-day changes need that caveat.
- With small samples, results are reported per person rather than as group statistics.

## Poster

Hazan, D., Friedman, J., & Yovel, Y. (2026). *Quantifying changes in coordination
strategies during Gaga practice in a blind psilocybin study.* 19th Karniel Computational
Motor Control Workshop, Tel Aviv University.

## Author

**Dror Hazan** · M.Sc. Cognitive Neuroscience, Tel Aviv University · previously 9 years
building and field-testing autonomous-vehicle sensing systems at Mobileye.
[LinkedIn](https://www.linkedin.com/in/dror-hazan-74510942)

MIT License.
