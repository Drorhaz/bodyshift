import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

from bodyshift import (compare, default_skeleton, functional_null, jcvpca, link_rotvecs,
                       link_signed, link_table, natural_variability, select_m)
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


def test_unchanged_person_mostly_within_natural_variability():
    base = make_person("p", 12)
    res = compare(rotvecs(base, 1, 180), rotvecs(base, 3))
    assert res["beyond_2sd"].sum() <= 2


def test_changed_person_has_more_links_beyond_variability_than_unchanged():
    base = make_person("p", 10)
    t1 = rotvecs(base, 1, 180)
    same = compare(t1, rotvecs(base, 3))
    moved = compare(t1, rotvecs(reweight(base, {"left_leg": 2.5, "right_leg": 2.5,
                                                "left_arm": 0.5, "right_arm": 0.5}), 3))
    assert moved["beyond_2sd"].sum() > same["beyond_2sd"].sum()


def test_functional_plus_null_equals_total():
    a = rotvecs(make_person("p", 1), 1, 30)
    b = rotvecs(make_person("p", 1), 2, 30)
    t = link_table(jcvpca(a, b))
    split = functional_null(t, p=1)
    assert np.allclose(split.sum(axis=1), link_signed(t))


def test_natural_variability_shape():
    a = rotvecs(make_person("p", 1), 1, 30)
    nv = natural_variability(a, n_splits=5)
    assert list(nv.columns) == ["mean", "se", "sd"] and len(nv) == len(SK.link_names)
    assert (nv["sd"] >= 0).all()


def test_gap_detection():
    track = np.ones((100, 3))
    track[10:12] = np.nan
    assert list(find_gaps(track, fs=100)["n_frames"]) == [2]
    assert gap_report({"m": track}, fs=100)["status"].iloc[0] == "usable"


def test_bh_fdr_matches_hand_computation():
    from bodyshift import bh_fdr
    assert np.allclose(bh_fdr(np.array([0.01, 0.04, 0.03, 0.2])), [0.04, 0.16 / 3, 0.16 / 3, 0.2])


def test_person_test_unchanged_person_is_not_flagged():
    from bodyshift import person_test
    base = make_person("p", 12)
    table, summary = person_test(rotvecs(base, 1, 180), rotvecs(base, 3), n_splits=100)
    assert summary["omnibus_p"] > 0.05 and not table["significant"].any()


def test_heterogeneity_detects_opposite_changes():
    # Two groups of fake people with opposite true changes and small noise:
    # the pooled change is ~0 and I2 is close to 1.
    from bodyshift import heterogeneity
    idx = pd.Index(["a", "b"], name="link")
    tables = {f"p{i}": pd.DataFrame({"change": [s * 1.0, 0.0], "null_mean": [0.0, 0.0],
                                     "null_sd": [0.1, 0.1]}, index=idx)
              for i, s in enumerate([1, -1] * 4)}
    m = heterogeneity(tables)
    assert abs(m.at["a", "pooled"]) < 1e-9 and m.at["a", "I2"] > 0.95 and m.at["b", "I2"] == 0
