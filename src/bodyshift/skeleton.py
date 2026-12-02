"""Skeleton definition: bones, their parents, rest offsets, and body regions.

The default skeleton is a 19-bone humanoid (hips as root), giving 18 parent-child
links. It matches the level of detail of a typical full-body motion-capture skeleton
after merging toes and fingers into their parent segment.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Skeleton:
    bones: tuple[str, ...]
    parents: tuple[int, ...]          # index of the parent bone, -1 for the root
    offsets: np.ndarray               # (n_bones, 3) rest offset from parent, metres
    regions: dict[str, str]           # bone -> body region

    @property
    def links(self) -> list[tuple[str, str]]:
        """Parent-child pairs, one per non-root bone."""
        return [(self.bones[p], b) for b, p in zip(self.bones, self.parents) if p >= 0]

    @property
    def link_names(self) -> list[str]:
        return [child for _, child in self.links]

    def index(self, bone: str) -> int:
        return self.bones.index(bone)


def default_skeleton() -> Skeleton:
    spec = [
        # bone,          parent,        offset (x, y, z),    region
        ("Hips",         None,          (0.00, 0.95, 0.00), "trunk"),
        ("Spine",        "Hips",        (0.00, 0.12, 0.00), "trunk"),
        ("Chest",        "Spine",       (0.00, 0.20, 0.00), "trunk"),
        ("Neck",         "Chest",       (0.00, 0.18, 0.00), "head"),
        ("Head",         "Neck",        (0.00, 0.12, 0.00), "head"),
        ("LShoulder",    "Chest",       (0.08, 0.14, 0.00), "left_arm"),
        ("LUArm",        "LShoulder",   (0.12, 0.00, 0.00), "left_arm"),
        ("LFArm",        "LUArm",       (0.02, -0.28, 0.00), "left_arm"),
        ("LHand",        "LFArm",       (0.00, -0.25, 0.00), "left_arm"),
        ("RShoulder",    "Chest",       (-0.08, 0.14, 0.00), "right_arm"),
        ("RUArm",        "RShoulder",   (-0.12, 0.00, 0.00), "right_arm"),
        ("RFArm",        "RUArm",       (-0.02, -0.28, 0.00), "right_arm"),
        ("RHand",        "RFArm",       (0.00, -0.25, 0.00), "right_arm"),
        ("LThigh",       "Hips",        (0.10, -0.05, 0.00), "left_leg"),
        ("LShin",        "LThigh",      (0.00, -0.42, 0.00), "left_leg"),
        ("LFoot",        "LShin",       (0.00, -0.42, 0.00), "left_leg"),
        ("RThigh",       "Hips",        (-0.10, -0.05, 0.00), "right_leg"),
        ("RShin",        "RThigh",      (0.00, -0.42, 0.00), "right_leg"),
        ("RFoot",        "RShin",       (0.00, -0.42, 0.00), "right_leg"),
    ]
    names = tuple(s[0] for s in spec)
    parents = tuple(-1 if s[1] is None else names.index(s[1]) for s in spec)
    offsets = np.array([s[2] for s in spec], dtype=float)
    regions = {s[0]: s[3] for s in spec}
    return Skeleton(names, parents, offsets, regions)
