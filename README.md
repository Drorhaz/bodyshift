# bodyshift

**Per-person change in joint coordination strategy from full-body motion capture, measured with JcvPCA and read against the reference session's own natural variability.**

<p align="center">
  <img src="docs/img/skeletons.gif" width="100%" alt="Two simulated people at baseline (T1, blue) and at a later session (T3, orange)">
</p>

In improvised movement practice there is no correct movement to converge on, and people
change in their own ways. `bodyshift` asks, for one person at a time: **which body links
take a larger or smaller part in that person's own coordination patterns at a later
session, and is the change larger than what already varies within the reference
session?**

It started as a course project on pilot recordings of Gaga improvisation captured with a
[Nansense](https://www.nansense.com/) inertial motion-capture suit. It is related to my
M.Sc. research on movement, but separate from it: the thesis uses different data, a
different tracking system and different questions, and its code will be released on its own.

> All data in this repository is **synthetic**. Participant recordings are never published.

---

## The method

**JcvPCA** (Joint Contribution Variation based on PCA) comes from
[Dubois, Roby-Brami, Parry & Jarrassé (2025), *PLOS ONE*](https://doi.org/10.1371/journal.pone.0325792).

1. **Features.** For every parent-child body link: relative quaternion `inv(q_parent) * q_child`,
   sign continuity, rotation vector (rx, ry, rz), zero-phase Butterworth low-pass. No z-scoring.
2. **Reference PCA.** Centre the baseline session A and run PCA on it. Keep *m* PCs: the paper
   suggests m = p + 1 (task degrees of freedom + 1); otherwise the smallest m reaching 80%
   of A's variance.
3. **Project and re-fit.** Centre the later session B on its own mean, project it into A's
   PCA frame, and run PCA again on the projection.
4. **Joint Reprojection Weights.** Express B's components back in joint space and compare
   absolute loadings: `JcvPCA = |JRW_B| - |JRW_A|`. Positive means the link is used more.
5. **Per link.** A link's weight in each PC is the root-sum-square of its three axes; the
   link's change is the explained-variance-weighted signed sum across the *m* PCs. Changes
   can also be split into the functional space (PC1..p) and the null space (PCp+1..m).

**Natural variability (paper, section 2.4).** JcvPCA always returns *some* change, so the
reference session is split into two halves at random, JcvPCA is computed between the
halves, and this is repeated 15 times. The spread of these values is the change you get
from the reference condition alone. `compare()` reports, for each link, whether the later
session falls outside **mean ± SE** (the paper's rule) and outside **mean ± 2 SD** of the
same distribution.

## What it shows

<p align="center">
  <img src="docs/img/comparisons.png" width="100%" alt="Signed JcvPCA change per link against the split-half natural variability for three simulated people">
</p>

Three simulated people, each compared with their own reference session. The light band is
mean ± 2 SD of the split-half distribution; bars outside it are coloured (orange: link used
more, blue: used less).

- **Person C** does not change, and only 1 of 18 links leaves the band, about what chance
  predicts at 2 SD.
- **Person A** moves the arms less and the legs more; the arm links show the clearest loss
  of contribution.
- **Person B** shifts from the right side to the left; the right shoulder and the head
  lose contribution beyond the band.

**What I learned:** in these simulations the paper's mean ± SE rule flags 15 to 17 of 18
links for every person, including the one who does not change. The standard error shrinks
as splits are added, and halves of a single session miss the variability between
sessions. A threshold built from the spread of the splits (± 2 SD) separates the cases far
better, and an estimate of day-to-day variability would be better still.

## Quick start

```bash
git clone https://github.com/Drorhaz/bodyshift.git
cd bodyshift
pip install -e ".[dev]"
python examples/quickstart.py   # regenerates the figures above
pytest                          # 10 tests, including the paper's two-joint example
```

```python
from bodyshift import compare, default_skeleton, link_rotvecs
from bodyshift.synthetic import make_person, reweight, simulate

sk, fs = default_skeleton(), 60.0
person = make_person("B", seed=11)
later = reweight(person, {"left_arm": 1.8, "left_leg": 1.8, "right_arm": 0.5, "right_leg": 0.5})

t1 = link_rotvecs(simulate(person, 180, fs, seed=1), sk, fs).dropna()   # reference session
t3 = link_rotvecs(simulate(later, 90, fs, seed=3), sk, fs).dropna()     # later session

result = compare(t1, t3, variance_threshold=0.80, n_splits=15)
print(result[result.beyond_2sd])
```

## Limitations

- Splitting one session estimates within-session variability only; day-to-day variability
  (sleep, mood, stress) needs repeated baseline sessions or a control group.
- Results are per person; there is no population inference.
- JcvPCA describes re-weighting inside the reference session's PCA subspace. Movement in
  directions the reference never used is not captured.

## Author

**Dror Hazan** · M.Sc. Cognitive Neuroscience, Tel Aviv University · previously 9 years
building and field-testing autonomous-vehicle sensing systems at Mobileye.
[LinkedIn](https://www.linkedin.com/in/dror-hazan-74510942)

MIT License.
