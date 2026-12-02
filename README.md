# bodyshift

**Per-person change in joint coordination strategy from full-body motion capture, measured with JcvPCA against a natural-variability floor.**

<p align="center">
  <img src="docs/img/skeletons.gif" width="100%" alt="Two simulated people at baseline (T1, blue) and at a later session (T3, orange)">
</p>

In improvised movement practice there is no correct movement to converge on, and people
change in their own ways. `bodyshift` asks, for one person at a time: **which body links
take a larger or smaller part in that person's own coordination patterns at a later
session, and is the change larger than what already differs between two repetitions on
the same day?**

It packages the analysis core of my M.Sc. thesis (Sagol School of Neuroscience, Tel Aviv
University; supervisors Prof. Jason Friedman and Prof. Yossi Yovel), where it is being
piloted on Gaga movement sessions recorded with OptiTrack.

> All data in this repository is **synthetic**. Participant recordings are never published.

---

## The method

**JcvPCA** (Joint Contribution Variation based on PCA) comes from
[Dubois, Roby-Brami, Parry & Jarrassé (2025), *PLOS ONE*](https://doi.org/10.1371/journal.pone.0325792).

1. **Features.** For every parent-child body link: relative quaternion `inv(q_parent) * q_child`,
   sign continuity, rotation vector (rx, ry, rz), zero-phase Butterworth low-pass. No z-scoring.
2. **Reference PCA.** Centre the baseline session A and run PCA on it. Keep the smallest
   number of PCs *m* reaching 80% of A's variance.
3. **Project and re-fit.** Centre the later session B on its own mean, project it into A's
   PCA frame, and run PCA again on the projection.
4. **Joint Reprojection Weights.** Express B's components back in joint space and compare
   absolute loadings: `JcvPCA = |JRW_B| - |JRW_A|`. Positive means the link is used more.
5. **Per link.** A link's weight in each PC is the root-sum-square of its three axes; the
   link's change is the explained-variance-weighted signed sum across the *m* PCs. Changes
   can also be split into the functional space (PC1..p) and the null space (PCp+1..m).

**Natural-variability floor.** JcvPCA always returns *some* change, so every comparison is
read against the person's own repetition noise:

| Comparison | Role |
|---|---|
| `T1_R1 → T1_R2` | the floor: what changes between two repetitions on the same day |
| `T1_R1 → T3_R1` | the change of interest |
| `T1_R2 → T3_R1` | the same change anchored on the other repetition, to check direction |

Each link is then classed **S0** (within the floor), **S1** (exceeds the floor, but its
direction flips with the choice of reference repetition) or **S2** (exceeds the floor and
the direction is stable). The paper's alternative floor, JcvPCA between random halves of
the baseline repeated 15 times (mean ± SE), is available as `split_half_floor`.

**Coverage.** JcvPCA describes re-weighting *inside* the baseline's PCA subspace. If a later
session moves in directions the baseline never used, JcvPCA cannot see them, so every
result is reported with its subspace coverage (adequate ≥ 0.75, limited ≥ 0.50).

## What it shows

<p align="center">
  <img src="docs/img/nv_profiles.png" width="100%" alt="Signed JcvPCA change per link with the same-day floor for three simulated people">
</p>

Three simulated people, each compared with their own baseline. Coloured bars pass tier S2
(orange: link used more, blue: used less); grey bars stay within the floor (black ticks).

- **Person C** does not change: 17 of 18 links stay within the floor.
- **Person B** shifts movement from the right side to the left: the left shoulder gains and
  the right shoulder loses contribution, with adequate coverage.
- **Person A** starts moving the legs much more. Many links pass the floor, but coverage is
  only *limited*: part of the new movement lies outside the baseline subspace, so these
  JcvPCA results need that caveat.

## Quick start

```bash
git clone https://github.com/Drorhaz/bodyshift.git
cd bodyshift
pip install -e ".[dev]"
python examples/quickstart.py   # regenerates the figures above
pytest                          # 9 tests, including the paper's two-joint example
```

```python
from bodyshift import default_skeleton, link_rotvecs, nv_profile, subspace_coverage
from bodyshift.synthetic import make_person, reweight, simulate

sk, fs = default_skeleton(), 60.0
person = make_person("B", seed=11)
later = reweight(person, {"left_arm": 1.8, "left_leg": 1.8, "right_arm": 0.5, "right_leg": 0.5})

rv = lambda p, seed: link_rotvecs(simulate(p, 90, fs, seed=seed), sk, fs).dropna()
t1_r1, t1_r2, t3 = rv(person, 1), rv(person, 2), rv(later, 3)

profile = nv_profile(t1_r1, t1_r2, t3, variance_threshold=0.80)   # floor, change, tier per link
print(profile[profile.tier == "S2"])
print(subspace_coverage(t1_r1, t3))
```

## Limitations

- Two repetitions give one floor value per link, a descriptive baseline rather than a
  distribution. Bootstrap or split-half floors need more clean data.
- The same-day floor does not include day-to-day variability (sleep, mood, stress).
  Without a control group, cross-day changes carry that caveat.
- Results are per person. With small samples there is no population inference.
- Changes outside the baseline subspace are invisible to JcvPCA (see coverage).

## Poster

Hazan, D., Friedman, J., & Yovel, Y. (2026). *Quantifying changes in coordination
strategies during Gaga practice in a blind psilocybin study.* 19th Karniel Computational
Motor Control Workshop, Tel Aviv University.

## Author

**Dror Hazan** · M.Sc. Cognitive Neuroscience, Tel Aviv University · previously 9 years
building and field-testing autonomous-vehicle sensing systems at Mobileye.
[LinkedIn](https://www.linkedin.com/in/dror-hazan-74510942)

MIT License.
