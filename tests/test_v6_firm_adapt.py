import json
from pathlib import Path

import pytest
import torch

from inkling_duplex.certainty_tokens import CertaintyTokens
from inkling_duplex.timed_bridge import TimedBridge
from inkling_duplex.utterance_bridge import SlotConfig
from scripts import v6_firm_adapt as study


def test_certainty_codes_respond_to_uncertainty_without_changing_the_words():
    torch.manual_seed(68)
    t = CertaintyTokens(16, 0.015, 31)
    ids = torch.tensor([[1] + [31] * 8 + [5, 2]] * 3)
    words = torch.randn((3, 11, 16))
    p = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.25, 0.75]])
    result = t.inject(ids, words, p)
    torch.testing.assert_close(result[ids != 31], words[ids != 31])
    assert result.shape == words.shape
    assert not torch.equal(result[0, 1:9], result[1, 1:9])
    assert t.codes.numel() == 2 * 8 * 16
    torch.testing.assert_close(result[2, 1:9], 0.25 * result[0, 1:9] + 0.75 * result[1, 1:9])
    torch.testing.assert_close(result[:2, 1:9].square().mean(-1).sqrt(), torch.full((2, 8), 0.015))
    assert not t(p, zero=True).count_nonzero()
    result[2, 1:9].sum().backward()
    assert t.codes.grad.isfinite().all() and t.codes.grad.abs().sum((1, 2)).min() > 0
    archive = t.export()
    archive["codes"][0, 0, 0] = 100
    assert t.codes[0, 0, 0] != 100
    restored = CertaintyTokens.restore(t.export())
    torch.testing.assert_close(restored(p), t(p), rtol=0, atol=0)
    ids[0, 1] = 23
    with pytest.raises(ValueError):
        t.inject(ids, words, p)


@pytest.mark.parametrize("p", [[0, 0], [1, 1], [2, -1], [1], [0.2, 0.3, 0.5], [float("nan"), 1]])
def test_malformed_probability_vector_rejected(p):
    with pytest.raises(ValueError):
        CertaintyTokens(12, 0.05)(torch.tensor([p], dtype=torch.float))


@pytest.mark.parametrize("damage", ["label", "zeros", "rms", "width", "nonfinite", "extra"])
def test_codebook_fails_closed_on_incompatible_snapshot(damage):
    record = CertaintyTokens(12, 0.05).export()
    if damage == "label":
        record["order"] = record["order"][::-1]
    if damage == "zeros":
        record["codes"][1, 3] = 0
    if damage == "rms":
        record["rms"] = float("nan")
    if damage == "width":
        record["width"] = 37
    if damage == "nonfinite":
        record["codes"][0, 0, 0] = float("inf")
    if damage == "extra":
        record["extra"] = 0
    with pytest.raises(ValueError):
        CertaintyTokens.restore(record)


def test_matched_updates_have_complete_balance_and_same_plain_overrides():
    first = study.schedule(1, 373211)
    second = study.schedule(2, 373211)
    assert str(first) != str(second) and str(first) == str(study.schedule(1, 373211))
    for batches in [first, second]:
        assert len(batches) == 4
        assert sorted(i for order, _, _ in batches for i in order) == list(range(24))
        assert sum(int(k) for _, flips, _ in batches for k in flips) == 12
        assert sorted(i for _, _, over in batches for i in over) == list(range(48, 54))
        assert [len(o) for _, _, o in batches] == [2, 1, 2, 1]


def toy():
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    torch.set_num_threads(1)
    torch.manual_seed(205)
    model = (
        Qwen3_5ForCausalLM(
            Qwen3_5TextConfig(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=16,
                linear_num_key_heads=1,
                linear_num_value_heads=2,
                linear_key_head_dim=16,
                linear_value_head_dim=16,
                layer_types=["linear_attention", "full_attention"],
            )
        )
        .eval()
        .requires_grad_(False)
    )
    return model


def fixtures():
    frozen = json.loads(Path("experiments/encoder_v6/firm_transfer_plan.json").read_bytes())
    cfg = study.settings(
        frozen, json.loads(Path("experiments/encoder_v6/reply_plan.json").read_bytes())
    )
    cfg |= {
        "embedding_dimension": 32,
        "audio_start_pad_end": [50, 51, 52],
        "pad": 0,
        "widths": {"small": 2, "wide": 3},
        "epochs": 1,
        "stops": [63, 62],
    }
    tok = torch.tensor([[1, 3, 50, 51, 52, 7, 9, 0]] * 54)
    fixed = torch.tensor([[1, 3, 50] + [51] * 8 + [52, 7, 9]] * 54)
    targets = torch.tensor([[16 + i % 2, 2 + i % 10, 63, 0] for i in range(54)])
    pairs = torch.arange(48).view(24, 2).flip(1)
    states = {k: torch.randn((54, 1, d + 4)) for k, d in cfg["widths"].items()}
    for z in states.values():
        z[:, :, -4:] = torch.tensor([0.32, 0.32, 0.01, 0.4])
    fields = states | {"pairs": pairs, "target": targets, "audio": tok, "fixed_audio": fixed}
    adapters = {
        k: TimedBridge.from_chunks(SlotConfig(x.size(-1), 1, 8, 32, 51), x, 0.02).export()
        for k, x in states.items()
    }
    return fields, adapters, cfg


def test_pairs_share_prompts_and_foil_only_swaps_supervision():
    x, _, _ = fixtures()
    batch = ([0, 1], [True, False], [48, 49])
    a = study.batch_data(x, "wide", batch)
    b = study.batch_data(x, "wide_shuffled", batch)
    assert torch.equal(a[0], b[0]) and torch.equal(a[2], b[2])
    assert torch.equal(b[1][:4], a[1][[1, 0, 3, 2]])
    assert torch.equal(b[1][4:], a[1][4:])
    assert torch.equal(a[1][8:], x["target"][[48, 49]])
    assert torch.equal(a[2][8:], x["wide"][[48, 49]])
    c = study.batch_data(x, "codebook", batch)
    assert c[2][:4].tolist() == [[1, 0], [1, 0], [0, 1], [0, 1]]
    assert c[2][-2:].tolist() == [[1, 0], [1, 0]]
    assert torch.equal(c[1], a[1])
    assert (c[0] == 51).sum(1).tolist() == [8] * 10
    clock = study.batch_data(x, "small_clock", batch)
    assert clock[2][..., :-4].count_nonzero() == 0
    assert torch.equal(clock[2][..., -4:], study.batch_data(x, "small", batch)[2][..., -4:])


@pytest.mark.parametrize(
    "damage", ["clock", "pair", "order", "text", "pad", "nonfinite", "target", "override", "extra"]
)
def test_invalid_public_bundle_is_rejected(damage):
    x, _, cfg = fixtures()
    study.validate(x, cfg)
    if damage == "clock":
        x["wide"][0, 0, -4] = 0.87
    if damage == "pair":
        x["pairs"][0] = x["pairs"][1]
    if damage == "order":
        x["pairs"] = x["pairs"].flip(1)
    if damage == "text":
        x["fixed_audio"][1, 1] = 4
    if damage == "pad":
        x["audio"][4, 3] = 1
    if damage == "nonfinite":
        x["small"][0, 0, 0] = float("nan")
    if damage == "target":
        x["target"][0, 2] = 4
    if damage == "override":
        x["target"] = x["target"][:-1]
    if damage == "extra":
        x["script"] = torch.zeros(54)
    with pytest.raises(ValueError):
        study.validate(x, cfg)


def test_tiny_qwen_training_reuses_only_source_weights_and_replays_all_seven_arms(tmp_path):
    lm = toy()
    src, init, cfg = fixtures()
    originals = {k: v.clone() for k, v in lm.state_dict().items()}
    result = study.experiment(lm, src, init, cfg, tmp_path)
    assert set(result) == set(cfg["arms"]) and len(result) == 7
    for arm, stats in result.items():
        assert stats["updates"] == 4 and stats["replay_error"] < 0.0001
        assert stats["delta"] > 0
        assert len(stats["losses"]) == 1
        assert stats["swaps"] == [12 if arm.endswith("_shuffled") else 0]
        assert stats["paired"] == 24 and stats["overrides"] == 6
        assert (tmp_path / (arm + ".pt")).is_file()
    assert all(torch.equal(originals[k], w) for k, w in lm.state_dict().items())
    assert all(p.grad is None for p in lm.parameters())


def test_public_training_never_sees_validation_or_local_rows():
    from scripts import v6_firm_data as data

    rows = data.public.examples()
    parts, selected = data.panel(rows, "training")
    assert selected.tolist() == [*range(48), *range(52, 58)]
    assert parts["pairs"] == [(n + 1, n) for n in range(0, 48, 2)]
    assert all(len(p) == 1 for p in [item["history"] for item in parts["clips"]])
    assert all(len(parts["choices"][r["script_id"]]) == 1 for r in parts["clips"][48:])
    val, index = data.panel(rows, "val")
    assert index.tolist() == [48, 49, 50, 51] and val["pairs"] == [(1, 0), (3, 2)]
    assert not set(val["choices"]) & set(parts["choices"])
    override, idx = data.panel(rows, "override")
    assert not override["pairs"] and len(idx) == 6
    with pytest.raises(ValueError):
        data.panel(rows, "local")
    with pytest.raises(ValueError):
        data.panel(rows[::-1], "training")


def test_sealed_job_rejects_any_drift_before_language_loading(tmp_path, monkeypatch):
    import numpy as np

    from scripts import run_v6_firm_adapt as runner

    arrays, adapters, cfg = fixtures()
    train = tmp_path / "training.npz"
    np.savez(train, **{k: x.numpy() for k, x in arrays.items()})
    for name, raw in adapters.items():
        torch.save(raw, tmp_path / (name + ".pt"))
    job = "a" * 32

    def write(name, obj):
        (tmp_path / name).write_text(json.dumps(obj))

    def sign(name):
        return study.reply.qa.digest(tmp_path / name)

    monkeypatch.setattr(study, "settings", lambda p, c: cfg)
    write("crema.json", {})
    write("plan.json", {"reply_plan_sha256": sign("crema.json")})
    write(
        "inputs.json",
        {
            "data": sign(train.name),
            "plan": sign("plan.json"),
            "rows": 54,
            "stops": cfg["stops"],
            "crema": {k + ".pt": sign(k + ".pt") for k in adapters},
        },
    )
    files = {p.name: sign(p.name) for p in tmp_path.iterdir()}
    write("request.json", {"study": "firm_adapt", "job": job, "files": files})
    _, _, tensors, state = study.bundle(tmp_path, job)
    assert torch.equal(tensors["audio"], arrays["audio"]) and state.keys() == adapters.keys()
    write("inputs.json", {"rows": 53})
    with pytest.raises(ValueError):
        study.bundle(tmp_path, job)
    with pytest.raises(ValueError):
        runner.directory("../" + job)
    net = study.decode("small", state["small"])
    stats = {
        "paired": 24,
        "overrides": 6,
        "losses": [1],
        "updates": 4,
        "swaps": [12],
        "replay_error": 0,
        "delta": 1,
        "trainable": sum(p.numel() for p in net.parameters()),
    }
    runner.check_stats("small_shuffled", stats, net, cfg)
    with pytest.raises(ValueError):
        runner.check_stats("small", stats, net, cfg)


@pytest.mark.parametrize("part", ["training", "val", "override"])
def test_firm_history_renders_prior_in_the_native_audio_prompt(part):
    from inkling_duplex.qwen_audio_runtime import render_audio_prompt
    from scripts import v6_firm_data as data

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            self.messages = messages
            return "\n".join(item["content"] for item in messages)

        def encode(self, text, *, add_special_tokens):
            return list(text.encode())

    tokenizer = Tokenizer()
    rows = data.public.examples()
    parts, selected = data.panel(rows, part)
    for clip, i in zip(parts["clips"], selected, strict=True):
        row = rows[int(i)]
        for n in (0, 3, 8):
            ids = render_audio_prompt(
                tokenizer,
                system_prompt=clip["system_prompt"],
                history=clip["history"],
                user_text=clip["script_text"],
                num_audio_tokens=n,
                audio_ids=(248075, 248076, 248077),
            )
            assert tokenizer.messages[1] == {"role": "assistant", "content": row["prior"]}
            assert tokenizer.messages[-1]["content"].endswith(row["text"])
            assert ids.count(248076) == n
