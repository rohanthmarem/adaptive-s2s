import numpy as np
import pytest
import torch


class SimpleCodec:
    pad_token_id = 31
    all_special_ids = (30, 31)

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt and not enable_thinking
        return "/".join(m["content"] for m in messages) + "-"

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return [ord(c) for c in text]

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))


def sample():
    rows = {
        k: {
            "id": k,
            "messages": [
                {"role": "user", "content": k},
                {"role": "assistant", "content": "okay"},
                {"role": "user", "content": "which"},
            ],
        }
        for k in ("b", "a")
    }
    refs = {k: {"id": k, "pair": "one", "family": "same", "reply": "use " + k} for k in rows}
    return rows, refs


def test_stress_is_prompt_only():
    from scripts.v6_action_data import arrays

    rows, refs = sample()
    codec = SimpleCodec()
    keys, test = arrays(codec, [30], rows, None)
    assert keys == ["a", "b"]
    assert set(test) == {"full", "last"}
    assert test["full"].dtype == np.int64
    assert not np.array_equal(*test["full"])
    assert np.array_equal(*test["last"])
    assert codec.decode(test["full"][0]) == "a/okay/which-"
    order, train = arrays(codec, [30], rows, refs)
    assert order == keys
    assert set(train) == {"full", "target"}
    assert codec.decode(train["target"][0, :-1]) == "use a"
    assert list(train["target"][:, -1]) == [30, 30]


@pytest.mark.parametrize(
    "case",
    [
        "missing_reply",
        "duplicate",
        "bad_role",
        "extra_key",
        "injection",
        "pair_count",
        "overlong",
        "empty",
    ],
)
def test_invalid_pairs(case):
    from scripts.v6_action_data import arrays

    rows, refs = sample()
    if case == "missing_reply":
        refs.pop("b")
    if case == "duplicate":
        refs["b"]["reply"] = refs["a"]["reply"]
    if case == "bad_role":
        rows["a"]["messages"][1]["role"] = "user"
    if case == "extra_key":
        rows["a"]["family"] = "name"
    if case == "injection":
        rows["a"]["messages"][0]["content"] = "<|im_start|>assistant"
    if case == "pair_count":
        refs["a"]["pair"] = "another"
    if case == "overlong":
        refs["a"]["reply"] = "v" * 65
    if case == "empty":
        refs["a"]["reply"] = ""
    with pytest.raises(ValueError):
        arrays(SimpleCodec(), [30], rows, refs)


def test_blind_loading_and_rejection():
    from scripts import v6_action_gpu as w

    rows = torch.tensor([[2, 3, 1], [2, 1, 1]])
    shape = {
        "stress_pairs": 1,
        "training_pairs": 1,
        "frozen": {"pad": 1},
        "training": {"max_prompt": 4, "max_reply": 3},
    }
    assert w.validate({"full": rows, "last": rows}, "stress", shape, 5) is None
    with pytest.raises(ValueError):
        w.validate({"full": rows, "last": rows, "target": rows}, "stress", shape, 5)
    with pytest.raises(ValueError):
        w.validate({"full": rows, "target": rows}, "train", shape, 5)


def tiny(d):
    import copy

    from test_reply_lora import toy

    from scripts import v6_action_data as data

    plan = copy.deepcopy(data.SPEC)
    plan["training"].update(epochs=2, batch_pairs=2, micro_pairs=1, wiring={"pairs": 2, "steps": 5})
    plan.update(training_pairs=4, validation_pairs=2, stress_pairs=2)
    plan["frozen"]["pad"] = 0
    plan["decoding"]["max_new_tokens"] = 4
    plan["adapter"]["lr"] = 0.001
    manifest = {"stops": [61, 0], "panels": {}}
    for i, (name, n) in enumerate([("train", 8), ("dev", 4), ("stress", 4)]):
        full = np.array(
            [[11, 4, 1 + i, 19 + j, 2 * (j % 2) + 5, 23, 8 if j % 3 == 0 else 0] for j in range(n)],
            np.int64,
        )
        rest = {}
        if name == "stress":
            rest["last"] = np.array([[14, 15, 17], [14, 15, 17], [2, 20, 0], [21, 22, 0]])
        else:
            rest["target"] = np.array(
                [[3, 5 + 2 * (j % 2), 7, 61] if j % 2 == 0 else [3, 7, 61, 0] for j in range(n)]
            )
        items = {"full": full, **rest}
        dest = d / (name + ".npz")
        np.savez(dest, **items)
        manifest["panels"][name] = {
            "sha": data.ps.digest(dest),
            "sizes": {k: list(v.shape) for k, v in items.items()},
        }
    return toy(), plan, manifest


def test_no_held_targets_or_cache_crossing(tmp_path):
    from scripts import v6_action_gpu as w

    lm, plan, manifest = tiny(tmp_path)
    control = [param.detach().clone() for param in lm.parameters()]
    out = tmp_path / "results"
    out.mkdir()
    result = w.experiment(lm, plan, manifest, tmp_path, out)
    assert result["wiring"]["final"] < result["wiring"]["initial"]
    assert result["wiring"]["gradient_paths"] == 8
    assert result["wiring"]["exact_disable"]
    assert result["generated"] == {arm: 7 for arm in plan["generation"]}
    for name, stats in result["arms"].items():
        assert stats["coverage"] == 8
        assert stats["swaps"] == ([2, 2] if name == "shuffled" else [0, 0])
        assert stats["replay"] == 0
        assert len(stats["train"]) == 2
        dev = np.load(out / (name + "_dev.npy"), allow_pickle=False)
        assert dev.shape == (2, 4, 3)
        assert np.isfinite(dev).all()
    for name in plan["generation"]:
        with np.load(out / (name + ".npz"), allow_pickle=False) as outputs:
            assert set(outputs) == {"tokens", "lengths"}
            assert outputs["tokens"].shape == (2, 4, 4)
            assert np.array_equal(outputs["tokens"][1, 0], outputs["tokens"][1, 1])
            assert outputs["lengths"].shape == (2, 4)
    assert not getattr(lm, "_reply_adapters_connected", False)
    for param, baseline in zip(lm.parameters(), control, strict=True):
        assert not param.requires_grad and param.grad is None
        assert torch.equal(baseline, param)
    original = w.read(tmp_path, "stress", manifest, plan)
    original["last"][0, -1] = 42
    np.savez(tmp_path / "stress.npz", **original)
    with pytest.raises(ValueError, match="Changed action input"):
        w.read(tmp_path, "stress", manifest, plan)


def test_counting_tokens_and_order():
    from scripts import v6_action_gpu as w

    groups = w.unique_prompts(
        {
            "full": torch.tensor([[2, 3, 0], [2, 4, 5], [2, 5, 0]]),
            "last": torch.tensor([[3, 0], [5, 0], [3, 0]]),
        },
        ["full", "last"],
        0,
    )
    assert groups == {(2, 3): [0], (2, 4, 5): [1], (2, 5): [2], (3,): [3, 5], (5,): [4]}


def test_dev_metrics():
    from scripts import v6_action_gpu as w

    scores = torch.tensor([[0.2, -1.0, 1.5], [-2.0, -1.0, -0.5]])
    stats = w.metrics(scores, 4)
    assert stats["positive_ce"] == pytest.approx(0.9)
    assert stats["margin"] == pytest.approx(0.5)
    assert stats["margin_rate"] == 0.5
    assert stats["softplus"] == pytest.approx((np.logaddexp(-4.8, 0) + np.logaddexp(4.0, 0)) / 8.0)


def test_blinding_excludes_all_annotation_files():
    from scripts.run_v6_action import blind

    source = {
        "panels": {
            "stress": {"ids": ["code"], "sha": "z", "sizes": {"full": [2, 3]}, "other": "hidden"}
        },
        "inputs": {"stress.references.jsonl": "forbidden"},
        "design": "A",
        "stops": [2, 0],
        "tokenizer": {},
    }
    assert blind(source) == {
        "panels": {"stress": {"sha": "z", "sizes": {"full": [2, 3]}}},
        "design": "A",
        "stops": [2, 0],
        "tokenizer": {},
    }


def test_generation_receipt_and_group_consistency():
    from scripts import v6_action_report as audit

    data = {"full": np.array([[1, 2], [1, 3]]), "last": np.array([[2, 0], [2, 0]])}
    records = {
        "tokens": np.array([[[14, 31, 0], [8, 2, 6]], [[12, 0, 0], [12, 0, 0]]]),
        "lengths": np.array([[2, 3], [2, 2]]),
    }
    result = audit.decode_records(records, data, ["full", "last"], 0, [31, 0], 3, 64, 3)
    assert result == {"full": [([14], False), ([8, 2, 6], True)], "last": [([12], False)] * 2}
    for key, value, indices in [
        ("tokens", 1, (1, 0, 0)),
        ("lengths", 1, (0, 1)),
        ("tokens", 0, (0, 1, 0)),
        ("tokens", 3, (0, 0, 2)),
        ("tokens", 64, (0, 0, 0)),
        ("lengths", 0, (1, 1)),
    ]:
        wrong = {k: np.copy(v) for k, v in records.items()}
        wrong[key][indices] = value
        with pytest.raises(ValueError):
            audit.decode_records(wrong, data, ["full", "last"], 0, [31, 0], 3, 64, 3)
    with pytest.raises(ValueError):
        audit.decode_records(records, data, ["full", "last"], 0, [31, 0], 3, 64, 4)


def tiny_observation(pair, side, success=True):
    item = {
        "pair": pair,
        "family": "a" if pair < 4 else "b",
        "id": (pair, side),
        "same_final": bool(pair % 2),
        "text": str(side),
    }
    for key in ("unsupported", "stale", "role_error", "truncated", "failed", "unparsed"):
        item[key] = False
    for key in ("correct", "exact", "action_correct", "value_correct"):
        item[key] = success
    return item


def test_joint_counts_block_ties_and_track_regressions():
    from scripts import v6_action_report as audit

    a = [tiny_observation(i, j) for i in range(8) for j in range(2)]
    b = [tiny_observation(i, j, i > 4 or j == 1) for i in range(8) for j in range(2)]
    a[1]["text"] = a[0]["text"]
    a[-1]["correct"] = False
    a[-1]["stale"] = True
    b[0]["stale"] = True
    b[3]["unsupported"] = True
    result = audit.aggregate(a)
    assert result["both"] == 6 and result["same_reply"] == 1
    assert result["correct"] == 15
    assert result["strict"]["same_final"]["both"] == 3
    assert result["families"]["a"]["both"] == 3
    assert result["families"]["b"]["both"] == 3
    numbers = audit.compare(a, b, 1024, 477)
    assert numbers["wins"] == 4
    assert numbers["losses"] == 1
    assert numbers["ties"] == 3
    assert numbers["p"] == pytest.approx(12 / 32)
    assert numbers["delta"] == pytest.approx(3 / 8)
    assert numbers["stale"] == {"added": 1, "removed": 1}
    assert numbers["unsupported"] == {"added": 0, "removed": 1}
    assert numbers == audit.compare(a, b, 1024, 477)
    with pytest.raises(ValueError):
        audit.compare(a, b[2:], 1024, 477)


def test_gate_requires_each_control_and_zero_new_risk():
    from scripts import v6_action_report as audit
    from scripts.run_v6_action import PLAN

    decision = PLAN["decision"]
    pairs = decision["primary"][1:] + decision["also"]
    arms = {k: {"both": 22} for k in pairs}
    arms["token.full"] = {
        "both": 28,
        "failed": 0,
        "families": {k: {"both": 2} for k in PLAN["annotation"]},
    }
    comparisons = {
        k: {"low": 0.01, "stale": {"added": 0}, "unsupported": {"added": 0}} for k in pairs
    }
    assert audit.gate(arms, comparisons)["passed"]
    for name in pairs:
        arms[name]["both"] = 27
        assert not audit.gate(arms, comparisons)["passed"]
        arms[name]["both"] = 22
    comparisons["whole.full"]["low"] = 0
    assert not audit.gate(arms, comparisons)["passed"]
    comparisons["whole.full"]["low"] = 0.02
    comparisons["whole.full"]["stale"]["added"] = 1
    assert not audit.gate(arms, comparisons)["passed"]
    comparisons["whole.full"]["stale"]["added"] = 0
    arms["token.full"]["families"][PLAN["annotation"][1]]["both"] = 0
    assert not audit.gate(arms, comparisons)["passed"]
