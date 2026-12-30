import json

import pytest

from scripts import v6_crosswave_check as check


def parity():
    spec = json.loads(check.PLAN.read_text())
    return {
        "base": spec["base"]["sha"],
        "config": spec["base"]["config_sha"],
        "plan": check.PLAN_SHA,
        "adapter": None,
        "torch": "2.16.0",
        "transformers": "5.27.1",
        "precision": "cpu_float32_binary16_stem_boundary_for_student",
        "parameters": {
            "stem": 4210176,
            "causal_context": 365719040 - 4210176,
            "trainable": 13385984,
        },
        "checks": {
            n: {k: [0.0] * size for k, (size, _) in check.limits(spec).items()}
            for n in ("48", "260")
        },
    }


def test_base_and_trained_receipts_are_disjoint():
    value = parity()
    check.validate(value, None)
    with pytest.raises(ValueError):
        check.validate(value, "d" * 64)
    value["adapter"] = "d" * 64
    check.validate(value, "d" * 64)
    with pytest.raises(ValueError):
        check.validate(value, None)


@pytest.mark.parametrize(
    "key",
    [
        "teacher",
        "teacher_padded",
        "teacher_single",
        "merged",
        "cached",
        "prefix",
        "single",
        "waveform",
        "stem",
        "waveform_reset",
        "future",
        "reset",
        "reloaded",
    ],
)
def test_each_length_and_stage_is_required(key):
    value = parity()
    for length in ("48", "260"):
        a = value["checks"][length]
        keep = a.pop(key)
        with pytest.raises(ValueError):
            check.validate(value, None)
        a[key] = keep
        a[key][-1] = (
            0.0000001
            if key in {"future", "reset", "waveform_reset", "reloaded"}
            else 0.01
        )
        with pytest.raises(ValueError):
            check.validate(value, None)
        a[key][-1] = 0.0


@pytest.mark.parametrize(
    "bad", [True, -0.1, None, "0", float("nan"), float("inf"), 0.000201]
)
def test_bad_measurement_rejected(bad):
    value = parity()
    value["checks"]["48"]["stem"][0] = bad
    with pytest.raises(ValueError):
        check.validate(value, None)


@pytest.mark.parametrize(
    "k", ["base", "config", "plan", "precision", "transformers", "parameters"]
)
def test_wrong_source_or_precision_rejected(k):
    value = parity()
    value[k] = 0
    with pytest.raises(ValueError):
        check.validate(value, None)


def test_unauthorized_keys_and_layers_rejected():
    for bad in ({"raw": []}, {"teacher": [0.0]}, {"waveform": [0.0] * 4}):
        value = parity()
        value["checks"]["260"].update(bad)
        with pytest.raises(ValueError):
            check.validate(value, None)


def test_no_corpus_or_model_files():
    files = check.assets(None)
    assert {p.suffix for p in files.values()} == {".py", ".json"}
    assert [name for name in files if name.endswith(".json")] == [str(check.PLAN)]
    assert not any(name.startswith(("data/", "out/")) for name in files)
    with pytest.raises(ValueError):
        check.location("x/../temp")


def test_check_validates_each_stem_tensor(tmp_path):
    import numpy as np

    path = tmp_path / "stem.npz"
    arrays = {}
    for k, n in enumerate((10, 3, 3, 3, 3, 2, 2)):
        arrays[f"convs.{k}.weight"] = np.zeros((512, 512 if k else 1, n), dtype="f")
        for key in ("convs.{}.bias", "norms.{}.weight", "norms.{}.bias"):
            arrays[key.format(k)] = np.ones(512, dtype="f")
    assert sum(a.size for a in arrays.values()) == 4210176
    np.savez(path, **arrays)
    assert check.validate_stem(path) == check.digest(path)
    arrays["norms.6.weight"][511] = np.nan
    np.savez(path, **arrays)
    with pytest.raises(ValueError):
        check.validate_stem(path)
    arrays.pop("norms.6.weight")
    np.savez(path, **arrays)
    with pytest.raises(ValueError):
        check.validate_stem(path)


def test_check_requires_all_synthetic_checks():
    assert (
        check.passed("........................\n24 passed, 3 warnings in 3.37s\n") == 24
    )
    for output in (
        "24 passed, 1 failed in 3s",
        "1 skipped, 24 passed in 3s",
        "0 passed in 0.1s",
        "",
    ):
        with pytest.raises(ValueError):
            check.passed(output)
