"""Synthetic full-body movement for demos and tests.

No participant data ships with this package. Instead, each simulated person has
a personal "coordination style": a few latent rhythms mixed into joint rotations
with person-specific weights. A later session can change that style for some
body regions, which mimics individual-specific reorganization of coordination.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .skeleton import Skeleton, default_skeleton


# Soft limit on local joint rotation per region (radians).
JOINT_RANGE = {"trunk": 0.35, "head": 0.45, "left_arm": 1.1, "right_arm": 1.1,
               "left_leg": 0.6, "right_leg": 0.6}


@dataclass
class Person:
    name: str
    mixing: np.ndarray            # (n_bones, 3, n_latent) joint-rotation weights
    freqs: np.ndarray             # (n_latent,) Hz
    seed: int


def make_person(name: str, seed: int, skeleton: Skeleton | None = None, n_latent: int = 4,
                active_regions: tuple[str, ...] = ("trunk", "left_arm", "right_arm")) -> Person:
    """A person driven by ``n_latent`` rhythms, strongest in ``active_regions``."""
    sk = skeleton or default_skeleton()
    rng = np.random.default_rng(seed)
    mixing = np.zeros((len(sk.bones), 3, n_latent))
    for i, bone in enumerate(sk.bones):
        scale = 0.35 if sk.regions[bone] in active_regions else 0.12
        mixing[i] = rng.normal(0.0, scale, size=(3, n_latent))
    freqs = rng.uniform(0.25, 1.1, size=n_latent)
    return Person(name, mixing, freqs, seed)


def reorganize(person: Person, regions: tuple[str, ...], strength: float = 0.5,
               seed: int | None = None, skeleton: Skeleton | None = None) -> Person:
    """A changed version of ``person`` that recruits ``regions`` more.

    The same rhythms drive the body, but ``regions`` take a larger share of them
    (amplified by ``1 + 4 * strength``) plus some new person-specific weights.
    """
    sk = skeleton or default_skeleton()
    rng = np.random.default_rng(person.seed + 1000 if seed is None else seed)
    mixing = person.mixing.copy()
    for i, bone in enumerate(sk.bones):
        if sk.regions[bone] in regions:
            mixing[i] = mixing[i] * (1.0 + 4.0 * strength) + \
                rng.normal(0.0, 0.2 * strength, size=mixing[i].shape)
    return Person(person.name, mixing, person.freqs, person.seed)


def simulate(person: Person, seconds: float = 30.0, fs: float = 120.0, noise: float = 0.02,
             seed: int = 0, skeleton: Skeleton | None = None) -> dict[str, np.ndarray]:
    """Global quaternions [x, y, z, w] per bone, shape (n_frames, 4)."""
    sk = skeleton or default_skeleton()
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * fs)) / fs
    n_lat = len(person.freqs)
    phase = rng.uniform(0, 2 * np.pi, n_lat)
    drift = np.cumsum(rng.normal(0, 0.02, (len(t), n_lat)), axis=0)        # slow phase drift
    envelope = 1.0 + 0.3 * np.sin(2 * np.pi * 0.05 * t[:, None] + rng.uniform(0, 6, n_lat))
    latent = envelope * np.sin(2 * np.pi * person.freqs * t[:, None] + phase + drift)

    global_q: dict[str, np.ndarray] = {}
    for i, (bone, parent) in enumerate(zip(sk.bones, sk.parents)):
        raw = latent @ person.mixing[i].T + rng.normal(0, noise, (len(t), 3))
        cap = 0.08 if parent < 0 else JOINT_RANGE[sk.regions[bone]]
        local_rv = cap * np.tanh(raw / cap)          # keep joints in a human range
        local = Rotation.from_rotvec(local_rv)
        glob = local if parent < 0 else Rotation.from_quat(global_q[sk.bones[parent]]) * local
        global_q[bone] = glob.as_quat()
    return global_q
