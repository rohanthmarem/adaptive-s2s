from pathlib import Path

import pytest

from scripts import v6_crosswave_stream_export as ref


def test_window_protocol_retains_every_numerical_dependency():
    cfg = ref.committed(ref.PLAN)
    before = ref.committed(ref.AMENDMENT)
    patch_path = ref.PLAN.with_name("crosswave_stream_window_plan.json")
    after = ref.committed(patch_path)
    deps = ref.dependencies(cfg)
    assert deps == cfg["pins"] | before["add"] | after["replace"] | after["add"]
    assert all(ref.pin(Path(k)) == v for k, v in deps.items())
    assert str(patch_path) in ref.CODE
    assert ref.protocol() == cfg


@pytest.mark.parametrize(
    "mutation", ["after", "base", "original", "replace", "add", "hash"]
)
def test_transport_cannot_change_the_previous_contract(monkeypatch, mutation):
    cfg = ref.committed(ref.PLAN)
    later = ref.PLAN.with_name("crosswave_stream_window_plan.json")
    new = ref.committed(later)
    old = ref.committed
    if mutation in ("base", "after"):
        new[mutation] = "a" * 64
    elif mutation == "hash":
        real = ref.pin
        monkeypatch.setattr(ref, "pin", lambda f: "0" * 64 if f == later else real(f))
    else:
        new[mutation]["scripts/v6_crosswave_aligned.py"] = "b" * 64
    monkeypatch.setattr(ref, "committed", lambda p: new if p == later else old(p))
    with pytest.raises(ValueError, match="D44C"):
        ref.dependencies(cfg)
