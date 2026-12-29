from copy import deepcopy

import numpy as np
import pytest
from test_v6_native_code_gpu import tiny

from scripts import v6_native_code_gpu as gpu
from scripts import v6_native_code_report as check


def example():
    ids = np.array([0, 1, 1, 0, 1, 0])
    true = np.array([0, 0, 2, 1, 4, 3])
    mapped = {"rows": ids, "permuted": np.array([3, 2, 4, 5, 1, 0])}
    for k in check.READERS:
        mapped[k] = (true + 1) % 5
        mapped[k + "_closed"] = true.copy()
    return true, mapped


def test_map_arithmetic_and_real_same_prompt_swaps():
    truth, packet = example()
    choices = check.routes(packet, truth, 2)
    codes = (truth + 1) % 5
    expected = packet["rows"] * 5
    for name in check.READERS:
        arm, idx = choices[name]
        assert arm == "direct"
        np.testing.assert_array_equal(idx, expected + codes)
        np.testing.assert_array_equal(choices[name + "_closed"][1], expected + truth)
    np.testing.assert_array_equal(choices["oracle"][1], expected + truth)
    np.testing.assert_array_equal(choices["permuted"][1], expected + codes[packet["permuted"]])
    for name in ("reverse", "uniform", "original", "zero", "text"):
        arm, idx = choices[name]
        assert name == arm
        np.testing.assert_array_equal(idx, expected + codes)
    assert not np.shares_memory(packet["rows"], choices["oracle"][1])


@pytest.mark.parametrize(
    "key", ["permuted", "rows", "mv_wide", "mv_small_closed", "guided_medium232"]
)
def test_detects_incorrect_inference_map(key):
    truth, packet = example()
    packet[key][0] = 6
    with pytest.raises(ValueError):
        check.routes(packet, truth, 2)


def test_no_removed_clips_or_swapping_across_scripts():
    truth, packet = example()
    with pytest.raises(ValueError):
        check.routes(packet, truth[:-1], 2)
    packet["permuted"] = np.arange(len(truth))
    with pytest.raises(ValueError):
        check.routes(packet, truth, 2)
    packet["permuted"] = np.array([1, 0, 3, 2, 5, 4])
    with pytest.raises(ValueError):
        check.routes(packet, truth, 2)


def test_two_reply_axes_must_both_improve_for_every_required_control():
    plan = check.PLAN["evaluation"]
    controls = (
        plan["conditions"]["targets"]
        + plan["bigger_claim_requires_previous_and_same_conditions_versus"]
    )

    def row(n):
        return {"script": {k: {"pairs": 25, "both": n, "free": n} for k in "abc"}}

    def effect():
        return {
            "primary": {k: {"delta": 0.05, "interval": [0.001, 0.12]} for k in ("both", "free")}
        }

    values = {k: row(7) for k in controls}
    values["mv_wide"] = row(8)
    gains = {k: effect() for k in controls}
    verdict = check.gate(values, gains)
    assert (
        verdict["passed"]
        and verdict["larger"]
        and not verdict["promote"]
        and not verdict["confirmatory"]
    )
    for ctrl in controls:
        for key in ("both", "free"):
            effects = deepcopy(gains)
            effects[ctrl]["primary"][key]["interval"][0] = 0.0
            result = check.gate(values, effects)
            assert not result["larger"]
            assert result["passed"] == (ctrl not in plan["conditions"]["targets"])
    values["permuted"]["script"]["a"]["free"] = 8
    assert check.gate(values, gains)["passed"]
    values["permuted"]["script"]["b"]["free"] = 8
    assert not check.gate(values, gains)["passed"]


def test_audits_prediction_files_with_no_answer_key(tmp_path):
    model, plan, manifest = tiny(tmp_path)
    output = tmp_path / "results"
    output.mkdir()
    summary = gpu.experiment(model, plan, manifest, tmp_path, output)
    summary["outputs"] = {p.name: gpu.qa.digest(p) for p in output.iterdir()}
    check.audit(output, summary, plan, manifest)
    for wrong in ("swaps", "epoch", "initial", "greedy_identical", "replay_error", "validation"):
        record = deepcopy(summary)
        item = record["arms"]["reverse"]
        item[wrong] = {
            "swaps": [0] * 2,
            "epoch": 99,
            "initial": "c" * 64,
            "greedy_identical": False,
            "replay_error": 1.0,
            "validation": [0.0, 0.0],
        }[wrong]
        with pytest.raises(ValueError):
            check.audit(output, record, plan, manifest)
    path = output / "text.npz"
    with np.load(path) as file:
        swapped = {k: file[k] for k in file.files}
    swapped["logp"][1, 1] -= 1
    np.savez(path, **swapped)
    summary["outputs"][path.name] = gpu.qa.digest(path)
    with pytest.raises(ValueError):
        check.audit(output, summary, plan, manifest)


def test_uses_all_registered_script_condition_crosses_in_reference_order():
    panel = {"clips": [], "choices": {}}
    rows = []
    for j, s in enumerate(("s0", "s1", "s2")):
        choices = ["phrase" + str(i) + s for i in range(5)]
        panel["choices"][s] = choices[::-1]
        for i, label in enumerate(check.PLAN["labels"]):
            rows.append(j)
            panel["clips"].append({"script_id": s, "delivery": label, "target_reply": choices[i]})
    truth = np.tile(np.arange(5), 3)
    assert np.array_equal(check.targets(panel, np.array(rows), 3), truth)
    examples = [x["target_reply"] for x in panel["clips"]]
    candidates = np.tile(np.eye(5)[:, ::-1], (3, 1)) - 1
    result = check.canonical(panel, np.array(rows), truth, examples, candidates)
    assert result == {"crosses": 15, "scripts": 3, "free": 15, "ranked": 15, "exact": 15}
    with pytest.raises(ValueError):
        check.targets(panel, np.zeros(15, dtype=np.int64), 3)
    panel["clips"].pop()
    with pytest.raises(ValueError):
        check.targets(panel, np.array(rows[:-1]), 3)
