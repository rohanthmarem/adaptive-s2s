from pathlib import Path

import pytest

from scripts import run_v6_crosswave_aligned as aligned
from scripts import run_v6_crosswave_export as original
from scripts import v6_crosswave_bank as bank
from scripts import v6_crosswave_stream_export as live


def test_consumer_switches_only_the_verified_feature_source():
    assert bank.export is aligned
    assert bank.export.KEYS == original.KEYS
    assert {original.HERE, aligned.HERE, Path(aligned.ALIGNED)} <= set(bank.SOURCES)
    assert bank.export.receipt("development") != original.receipt("development")


def test_stream_controls_only_replace_the_bank_digest():
    cfg = live.committed(live.PLAN)
    prior = cfg["pins"].copy()
    current = live.dependencies(cfg)
    assert current.pop("scripts/v6_crosswave_bank.py") == aligned.sha(
        Path("scripts/v6_crosswave_bank.py")
    )
    assert prior == cfg["pins"]
    del prior["scripts/v6_crosswave_bank.py"]
    assert all(current[k] == digest for k, digest in prior.items())
    assert current[str(aligned.PLAN)] == aligned.PROTOCOL
    assert current[str(aligned.HERE)] == aligned.sha(aligned.HERE)
    assert str(live.AMENDMENT) in live.CODE
    assert live.protocol()["cohort"]["total_ticks"] == 952


def test_reject_prior_dependency_substitution():
    cfg = live.committed(live.PLAN)
    cfg["pins"]["scripts/v6_crosswave_bank.py"] = "0" * 64
    with pytest.raises(ValueError):
        live.dependencies(cfg)
