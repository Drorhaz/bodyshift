import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

from bodyshift import (default_skeleton, functional_null, jcvpca, link_rotvecs, link_signed,
                       link_table, nv_profile, select_m, split_half_floor, subspace_coverage)
from bodyshift.kinematics import relative_quaternions, sign_continuity
from bodyshift.qc import find_gaps, gap_report
from bodyshift.synthetic import make_person, reweight, simulate

FS = 60.0
SK = default_skeleton()


def rotvecs(person, seed, seconds=90):
    return link_rotvecs(simulate(person, seconds, FS, seed=seed), SK, FS).dropna()


def test_relative_quaternion_recovers_local_rotation():
    rng = np.random.default_rng(0)
    parent = Rotation.random(50, random_state=1)
    local = Rotation.from_rotvec(rng.normal(0, 0.4, (50, 3)))
    rel = relative_quaternions(parent.as_quat(), (parent * local).as_quat())
    assert np.allclose(Rotation.from_quat(rel).as_rotvec(), local.as_rotvec(), atol=1e-9)


def test_sign_continuity_removes_flips():
    q = np.tile([0.0, 0.0, 0.0, 1.0], (10, 1))
    q[5:] *= -1
    fixed, flipped = sign_continuity(q)
    assert flipped.sum() == 5 and np.all(fixed[:, 3] > 0)


def test_jcvpca_of_a_dataset_with_itself_is_zero():
    a = rotvecs(make_person("p", 1), seed=1, seconds=30)
    res = jcvpca(a, a)
    assert np.allclose(res["jcvpca_axis"], 0.0, atol=1e-8)


def test_jcvpca_follows_the_paper_two_joint_example():
    # Two joints. In A joint 1 carries most of the movement, in B joint 2 does.
    # PC1 of A is joint 1; after projecting B into A's frame, B's PC1 is joint 2,
    # so joint 2 gains weight (+) and joint 1 loses weight (-) on PC1.
    rng = np.random.default_rng(0)
    s1, s2 = rng.normal(size=(2, 4000))
    z = np.zeros(4000)
    cols = ["j1_rx", "j1_ry", "j1_rz", "j2_rx", "j2_ry", "j2_rz"]
    A = pd.DataFrame(np.c_[2 * s1, z, z, s2, z, z] + 1e-3 * rng.normal(size=(4000, 6)), columns=cols)
    B = pd.DataFrame(np.c_[s1, z, z, 2 * s2, z, z] + 1e-3 * rng.normal(size=(4000, 6)), columns=cols)
    t = link_table(jcvpca(A, B, m=2))
    pc1 = t[t.pc == 1].set_index("link")["jcvpca"]
    assert pc1["j2"] > 0.5 and pc1["j1"] < -0.5


def test_select_m_uses_cumulative_variance_of_reference():
    a = rotvecs(make_person("p", 1), seed=1, seconds=30)
    assert select_m(a, 0.80) <= select_m(a, 0.95)


def test_unchanged_person_stays_within_floor_and_changed_person_does_not():
    base = make_person("p", 12)
    r1, r2 = rotvecs(base, 1), rotvecs(base, 2)
    same = nv_profile(r1, r2, rotvecs(base, 3))
    moved = nv_profile(r1, r2, rotvecs(reweight(base, {"left_arm": 1.8, "left_leg": 1.8,
                                                         "right_arm": 0.5, "right_leg": 0.5}), 3))
    assert (same["tier"] == "S0").mean() >= 0.8
    assert (moved["tier"] == "S2").sum() > (same["tier"] == "S2").sum()


def test_functional_plus_null_equals_total():
    a = rotvecs(make_person("p", 1), 1, 30)
    b = rotvecs(make_person("p", 1), 2, 30)
    t = link_table(jcvpca(a, b))
    split = functional_null(t, p=1)
    assert np.allclose(split.sum(axis=1), link_signed(t))


def test_split_half_floor_and_coverage_shapes():
    a = rotvecs(make_person("p", 1), 1, 30)
    floor = split_half_floor(a, n_splits=5)
    assert list(floor.columns) == ["mean", "se"] and len(floor) == len(SK.link_names)
    cov = subspace_coverage(a, a)
    assert cov["coverage_abs"] == pytest.approx(cov["coverage_rel"] * 1.0, rel=0.3)
    assert cov["band"] == "adequate"


def test_gap_detection():
    track = np.ones((100, 3))
    track[10:12] = np.nan
    assert list(find_gaps(track, fs=100)["n_frames"]) == [2]
    assert gap_report({"m": track}, fs=100)["status"].iloc[0] == "usable"
