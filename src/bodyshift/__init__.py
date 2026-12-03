"""bodyshift: per-person change in joint coordination strategy, measured with JcvPCA."""

from .coordination import (compare, functional_null, jcvpca, link_signed, link_table,
                           natural_variability, null_draws, region_rollup, select_m)
from .inference import bh_fdr, heterogeneity, person_test
from .kinematics import forward_kinematics, link_rotvecs
from .skeleton import Skeleton, default_skeleton

__version__ = "0.4.0"

__all__ = [
    "Skeleton", "bh_fdr", "compare", "default_skeleton", "forward_kinematics", "functional_null", "heterogeneity", "jcvpca",
    "link_rotvecs", "link_signed", "link_table", "natural_variability", "null_draws", "person_test", "region_rollup",
    "select_m",
]
