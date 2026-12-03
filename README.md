# bodyshift

**Per-person change in joint coordination strategy from full-body motion capture, measured with JcvPCA, tested against each person's own natural variability, and modelled across people as heterogeneity rather than noise.**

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

## Remarks on the pilot result, and a better model

On the pilot recordings, the analysis above was exploratory, and the result was
**heterogeneous**: participants changed in different links, sometimes in opposite
directions. That raises two questions the exploratory reading cannot answer.

**1. Is a single person's change real?** The paper's rule compares the later session
with mean ± SE of the split-half changes. The SE measures how well the *mean* of the
splits is known, and it shrinks as more splits are drawn. A later session is one new
observation, so the right question is whether it falls outside the *spread* of the
reference condition, a prediction interval rather than a confidence interval:

```
z = (change − mean) / (SD · √(1 + 1/n)),   t-distributed with n − 1 df
```

`person_test()` computes this for every link from 200 block-wise splits, corrects the
18 links with Benjamini–Hochberg FDR, and adds one **omnibus test** per person (Σz² across
links against the same statistic in every split), so the correlation between links is
kept rather than assumed away.

**2. What can be said about a group whose members change differently?** Averaging
people who change in opposite directions gives zero even when every one of them
changed. `heterogeneity()` treats each person as a study, with their own natural
variability as the measurement error, and fits a **random-effects meta-analysis** per
link (DerSimonian & Laird, 1986). It returns the pooled change and also the
between-person spread τ and **I²**, the share of the observed spread that is real
disagreement between people rather than noise (Higgins & Thompson, 2002).
Heterogeneity becomes something to estimate rather than noise to average away.

### Calibration

To check the decision rules, 48 simulated people were analysed: 16 who do not change,
16 who each re-weight two random body regions up and two down, and 16 who all make
the same change (arms to legs).

<p align="center">
  <img src="docs/img/calibration.png" width="100%" alt="Share of links flagged as changed under each decision rule, for unchanged, heterogeneous and shared-change cohorts">
</p>

- The paper's ± SE rule flags **68% of links in people who did not change**. It cannot
  tell real change from noise.
- The prediction interval keeps false positives under the nominal 5% (0.7%; 0.3% after
  FDR). The omnibus test flagged none of the 16 unchanged people.
- It is conservative: the null compares two *halves* of the reference, which are noisier
  than the full reference against a later session. Its power to detect change is
  therefore modest (38 to 44% of changed people with these short 90 s later sessions).
  That cost is the right trade-off when n is small and claims are made about individuals.

### Heterogeneity

<p align="center">
  <img src="docs/img/heterogeneity.png" width="100%" alt="Per-person z maps and random-effects pooled change with I² for a heterogeneous and a shared-change cohort">
</p>

- **Heterogeneous cohort.** 9 of 16 people have significant link changes, but the group
  model finds **no** link with a pooled change (0/18 after FDR), and median I² is
  0.86. A group-average analysis would report "no effect" in a cohort where most
  people changed.
- **Shared change.** Even when every simulated person makes the *same* physical change,
  I² stays high (median 0.67), and only the trend appears (legs up, arms down). JcvPCA
  is computed in each person's own PCA frame, so the same re-weighting leaves a
  different link signature depending on how that person moved at baseline.

**Takeaway.** With JcvPCA the person is the unit of analysis. The model that fits the
data is (i) calibrated per-person inference, followed by (ii) an explicit model of
between-person heterogeneity, not a group-mean test on raw JcvPCA values.

### Next steps

- **Day-to-day variability.** Two or more baseline sessions per person would let the
  null include between-session variance, which split halves of one session cannot see.
- **Partial pooling.** A hierarchical Bayesian model (person-level change drawn from a
  population distribution) shrinks noisy individual estimates toward the group only as
  much as the data support.
- **Change phenotypes.** With a larger cohort, clustering the per-person z-profiles can
  test whether people fall into a few distinct ways of reorganising rather than a
  continuum.

## Quick start

```bash
git clone https://github.com/Drorhaz/bodyshift.git
cd bodyshift
pip install -e ".[dev]"
python examples/quickstart.py   # regenerates the figures above
python examples/inference_demo.py   # calibration and heterogeneity figures (~1.5 min)
pytest                          # 13 tests, including the paper's two-joint example
```

```python
from bodyshift import compare, default_skeleton, link_rotvecs, person_test
from bodyshift.synthetic import make_person, reweight, simulate

sk, fs = default_skeleton(), 60.0
person = make_person("B", seed=11)
later = reweight(person, {"left_arm": 1.8, "left_leg": 1.8, "right_arm": 0.5, "right_leg": 0.5})

t1 = link_rotvecs(simulate(person, 180, fs, seed=1), sk, fs).dropna()   # reference session
t3 = link_rotvecs(simulate(later, 90, fs, seed=3), sk, fs).dropna()     # later session

result = compare(t1, t3, variance_threshold=0.80, n_splits=15)   # paper's reading
table, summary = person_test(t1, t3)                               # calibrated test
print(summary["omnibus_p"], table[table.significant])
```

## Limitations

- Splitting one session estimates within-session variability only; day-to-day variability
  (sleep, mood, stress) needs repeated baseline sessions or a control group.
- All numbers above come from simulation, where the truth is known. They show how the
  rules behave, not what happens in any real cohort.
- Results are per person; there is no population inference.
- JcvPCA describes re-weighting inside the reference session's PCA subspace. Movement in
  directions the reference never used is not captured.

## Author

**Dror Hazan** · M.Sc. Cognitive Neuroscience, Tel Aviv University · previously 9 years
building and field-testing autonomous-vehicle sensing systems at Mobileye.
[LinkedIn](https://www.linkedin.com/in/dror-hazan-74510942)

MIT License.
