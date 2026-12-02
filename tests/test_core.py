import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

from bodyshift import (default_skeleton, divergence_vs_floor, jcvpca, jcvpca_links,
                       link_rotvecs, link_variance_shift, motor_diversity_index, participation_ratio, vaf)
from bodyshift.kinematics import relative_quaternions, sign_continuity
from bodyshift.qc import find_gaps, gap_report
from bodyshift.synthetic import make_person, reorganize, simulate

FS = 120.0


def test_relative_quaternion_recovers_local_rotation():
    rng = np.random.default_rng(0)
    parent = Rotation.random(50, random_state=1)
    local = Rotation.from_rotvec(rng.normal(0, 0.4, (50, 3)))
    child = parent * local
    rel = relative_quaternions(parent.as_quat(), child.as_quat())
    assert np.allclose(Rotation.from_quat(rel).as_rotvec(), local.as_rotvec(), atol=1e-9)


def test_sign_continuity_removes_flips():
    q = np.tile([0.0, 0.0, 0.0, 1.0], (10, 1))
    q[5:] *= -1
    fixed, flipped = sign_continuity(q)
    assert flipped.sum() == 5
    assert np.all(fixed[:, 3] > 0)


def test_vaf_is_one_for_same_subspace_and_lower_for_new_directions():
    rng = np.random.default_rng(0)
    basis = rng.normal(size=(2, 6))
    a = rng.normal(size=(500, 2)) @ basis
    b_same = rng.normal(size=(500, 2)) @ basis
    b_new = b_same + rng.normal(size=(500, 6)) * 2.0
    assert vaf(a, b_same, n_components=2) == pytest.approx(1.0, abs=1e-9)
    assert vaf(a, b_new, n_components=2) < 0.6


def test_participation_ratio_bounds():
    rng = np.random.default_rng(0)
    iso = rng.normal(size=(5000, 8))
    one = np.outer(rng.normal(size=5000), np.ones(8)) + 1e-6 * rng.normal(size=(5000, 8))
    assert participation_ratio(iso) == pytest.approx(8, rel=0.05)
    assert participation_ratio(one) == pytest.approx(1, abs=0.01)


def test_pipeline_detects_reorganized_person():
    sk = default_skeleton()
    base = make_person("p", seed=3)
    late = reorganize(base, ("left_leg", "right_leg"), strength=0.5)
    r1 = link_rotvecs(simulate(base, 20, FS, seed=1), sk, FS).dropna()
    r2 = link_rotvecs(simulate(base, 20, FS, seed=2), sk, FS).dropna()
    t3 = link_rotvecs(simulate(late, 20, FS, seed=3), sk, FS).dropna()
    assert divergence_vs_floor(r1, r2, t3).exceeds_floor

    shift = link_variance_shift(r1, t3).set_index("link")["change"]
    assert shift[["LThigh", "LShin", "RThigh", "RShin"]].min() > 0
    assert shift[["LUArm", "LFArm", "RUArm", "RFArm"]].max() < 0

    same = jcvpca_links(jcvpca(r1, r2))["change"].abs().mean()
    changed = jcvpca_links(jcvpca(r1, t3))["change"].abs().mean()
    assert changed > same


def test_mdi_zero_when_sessions_identical():
    rng = np.random.default_rng(0)
    feats = rng.normal(size=(5, 4))
    df = pd.DataFrame(np.vstack([feats, feats]), columns=list("abcd"))
    df["participant"] = list(range(5)) * 2
    df["session"] = ["first"] * 5 + ["last"] * 5
    out = motor_diversity_index(df, k=2)
    assert np.allclose(out["MDI"], 0.0)


def test_gap_detection():
    track = np.ones((100, 3))
    track[10:12] = np.nan
    gaps = find_gaps(track, fs=100)
    assert list(gaps["n_frames"]) == [2]
    assert gap_report({"m": track}, fs=100)["status"].iloc[0] == "usable"
