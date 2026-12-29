from pathlib import Path

from scripts import v6_gated_pool as pool
from scripts.v6_rav_ratings_data import committed

SOURCE = Path("scripts/v6_gated_lineage.py")


def require(expected, observed):
    if any(k not in observed or observed[k] != v for k, v in expected.items()):
        raise ValueError("Speech cohort, development fit, or parent predictions changed")


def successor(expected, parent, fit, baseline):
    require(expected, parent)
    return expected | {"fit": fit, "baseline": baseline}


def gated(parts):
    previous = pool.existing
    reference = previous.study.ref.inputs(parts)
    wide = committed(previous.PRED)
    require({"development": pool.sha(previous.FIT)}, wide)
    return successor(reference, wide, pool.sha(pool.FIT), pool.sha(previous.PRED))


def deep(parts, fit):
    return successor(gated(parts), committed(pool.PRED), fit, pool.sha(pool.PRED))
