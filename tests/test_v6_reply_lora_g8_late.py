from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from scripts import v6_reply_lora_g8_late as host
from scripts import v6_reply_lora_g8_late_gpu as worker


class TinyLinearAttention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.in_proj_qkv = nn.Linear(width, width, bias=False)
        self.in_proj_z = nn.Linear(width, width, bias=False)
        self.out_proj = nn.Linear(width, width, bias=False)

    def forward(self, x):
        return self.out_proj(self.in_proj_qkv(x) + self.in_proj_z(x))


class TinyFullAttention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.q_proj = nn.Linear(width, width, bias=False)
        self.v_proj = nn.Linear(width, width, bias=False)
        self.o_proj = nn.Linear(width, width, bias=False)

    def forward(self, x):
        return self.o_proj(self.q_proj(x) + self.v_proj(x))


class TinyMLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.down_proj = nn.Linear(width, width, bias=False)

    def forward(self, x):
        return self.down_proj(torch.relu(x))


class TinyBlock(nn.Module):
    def __init__(self, width, block_type):
        super().__init__()
        self.block_type = block_type
        if block_type == "linear_attention":
            self.linear_attn = TinyLinearAttention(width)
        else:
            self.self_attn = TinyFullAttention(width)
        self.mlp = TinyMLP(width)

    def forward(self, x):
        attn = self.linear_attn(x) if self.block_type == "linear_attention" else self.self_attn(x)
        return x + 0.1 * attn + 0.1 * self.mlp(x)


class TinyBackbone(nn.Module):
    def __init__(self, vocab_size, width, n_full=1):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, width)
        kinds = (["linear_attention"] * 3 + ["full_attention"]) * n_full
        self.layers = nn.ModuleList([TinyBlock(width, kind) for kind in kinds])

    def forward(self, inputs_embeds, use_cache=False, cache=None):
        h = inputs_embeds
        if use_cache and cache is not None:
            h = torch.cat([cache, h], dim=1)
        out = h
        for layer in self.layers:
            out = layer(out)
        if use_cache:
            return SimpleNamespace(last_hidden_state=out[:, -inputs_embeds.size(1) :], cache=h)
        return SimpleNamespace(last_hidden_state=out, cache=None)


class TinyLM(nn.Module):
    def __init__(self, vocab_size=48, width=16, n_full=1, seed=17):
        super().__init__()
        torch.manual_seed(seed)
        self.model = TinyBackbone(vocab_size, width, n_full=n_full)
        self.lm_head = nn.Linear(width, vocab_size, bias=False)
        self.eval().requires_grad_(False)

    def get_input_embeddings(self):
        return self.model.embed

    def get_output_embeddings(self):
        return self.lm_head


def make_slots(n_clips, max_slots, seed, shift=0.0):
    rng = np.random.default_rng(seed)
    slots = np.zeros((n_clips, max_slots, 12), dtype=np.float32)
    valid = np.zeros((n_clips, max_slots), dtype=np.bool_)
    for i in range(n_clips):
        k = (i % max_slots) + 1
        raw = rng.normal(loc=shift, scale=0.5, size=(k, 8)).astype(np.float32)
        raw -= raw.mean(axis=-1, keepdims=True)
        slots[i, :k, :8] = raw
        ticks = np.full(k, 4, dtype=np.float32)
        ticks[-1] = float((i % 4) + 1)
        slots[i, :k, 8] = np.cumsum(ticks) * 0.08
        slots[i, :k, 9] = ticks * 0.08
        slots[i, :k, 10] = rng.uniform(0.05, 0.3, size=k).astype(np.float32)
        slots[i, :k, 11] = rng.uniform(-0.2, 0.8, size=k).astype(np.float32)
        valid[i, :k] = True
    return slots, valid


def make_tiny_plan(train_clips=6, train_p=4, train_e=2, val_clips=3, val_p=2, val_e=1, test_clips=3, test_p=2, test_e=1):
    plan = deepcopy(host.load_plan())
    plan["model"].update(
        embedding_dimension=16,
        blocks=4,
        full=1,
        audio_start_pad_end=[40, 41, 42],
        pad=0,
        stops=[43, 0],
    )
    plan["bridge"].update(projector_hidden=8, output_width=16)
    plan["lora"].update(rank=2, alpha=4, lr=0.01)
    plan["training"].update(
        epochs=2,
        bridge_lr=0.01,
        lora_lr=0.01,
        batch_pairs=2,
        micro_pairs=1,
        vocab_chunk=16,
        wiring={"pairs": 2, "steps": 3},
    )
    plan["decoding"].update(max_new_tokens=3, command_max_new_tokens=2, batch=2)
    plan["labels"] = ["neutral", "happy", "sad"]
    plan["cohort"] = {
        "train": {
            "clips": train_clips,
            "primary_pairs": train_p,
            "expressive_pairs": train_e,
            "total_pairs": train_p + train_e,
            "speakers": 2,
            "scripts": 2,
            "replies": 6,
        },
        "val": {
            "clips": val_clips,
            "primary_pairs": val_p,
            "expressive_pairs": val_e,
            "total_pairs": val_p + val_e,
            "speakers": 1,
            "scripts": 1,
            "replies": 3,
        },
        "test": {
            "clips": test_clips,
            "primary_pairs": test_p,
            "expressive_pairs": test_e,
            "speakers": 1,
            "scripts": 1,
            "replies": 3,
        },
    }
    return plan


def make_split_arrays(n_clips, primary, expr, max_slots, plan, held, seed):
    pad = plan["model"]["pad"]
    start_id, audio_id, end_id = plan["model"]["audio_start_pad_end"]
    stop_id = plan["model"]["stops"][0]
    g8, valid = make_slots(n_clips, max_slots, seed=seed, shift=0.0)
    late16, _ = make_slots(n_clips, max_slots, seed=seed + 100, shift=0.3)
    late16[..., -4:] = g8[..., -4:]
    late16[~valid] = 0.0
    counts = valid.sum(axis=1)
    text_rows, audio_rows = [], []
    for i in range(n_clips):
        script_tok = 5 + (i // 3)
        text_rows.append([1, script_tok, 2])
        audio_rows.append([1, start_id, *([audio_id] * int(counts[i])), end_id, script_tok, 2])
    text = host.right_pad(text_rows, pad, 64)
    audio = host.right_pad(audio_rows, pad, 64)
    if not held:
        targets = host.right_pad([[10 + i, stop_id] for i in range(n_clips)], pad, 16)
        p_arr, e_arr, all_arr = host.combine_pairs(primary, expr, n_clips, text, targets)
        lang = {
            "text": text,
            "audio": audio,
            "target": targets,
            "pairs": p_arr,
            "expressive_pairs": e_arr,
            "all_pairs": all_arr,
        }
    else:
        n_labels = len(plan["labels"])
        cands = np.zeros((n_clips, n_labels, 2), dtype=np.int32)
        for c in range(n_labels):
            cands[:, c, 0] = 20 + c
            cands[:, c, 1] = stop_id
        rule_text_rows, rule_audio_rows = [], []
        for i in range(n_clips):
            script_tok = 5 + (i // 3)
            for w_idx in range(2):
                w_tok = 30 + w_idx
                rule_text_rows.append([3, w_tok, script_tok])
                rule_audio_rows.append([3, w_tok, start_id, *([audio_id] * int(counts[i])), end_id, script_tok])
        rule_text = host.right_pad(rule_text_rows, pad, 64).reshape(n_clips, 2, -1)
        rule_audio = host.right_pad(rule_audio_rows, pad, 64).reshape(n_clips, 2, -1)
        lang = {
            "text": text,
            "audio": audio,
            "candidates": cands,
            "rule_text": rule_text,
            "rule_audio": rule_audio,
        }
    return lang, g8, late16, valid


def test_pair_concatenation_631_no_leakage_or_duplicates():
    n_clips = 647
    primary = []
    expr = []
    text = np.zeros((n_clips, 4), dtype=np.int32)
    target = np.zeros((n_clips, 3), dtype=np.int32)
    sizes = [2] * 142 + [3] * 37 + [4] * 63
    clip = 0
    for g, size in enumerate(sizes):
        group = list(range(clip, clip + size))
        clip += size
        for idx, c in enumerate(group):
            text[c] = [1, g + 2, 3, 4]
            target[c] = [10 + idx, 20 + (g % 100), 99]
        neutral = group[0]
        for other in group[1:]:
            primary.append((neutral, other))
        for a_i in range(1, len(group)):
            for b_i in range(a_i + 1, len(group)):
                expr.append((group[a_i], group[b_i]))
    assert clip == 647
    p_arr, e_arr, all_arr = host.combine_pairs(primary, expr, 647, text, target)
    assert p_arr.shape == (405, 2)
    assert e_arr.shape == (226, 2)
    assert all_arr.shape == (631, 2)
    assert len({(min(a, b), max(a, b)) for a, b in all_arr.tolist()}) == 631
    assert len(set(all_arr.reshape(-1).tolist())) == 647

    small_text = np.array([[1, 2], [1, 2], [1, 2]], dtype=np.int32)
    small_target = np.array([[10, 99], [11, 99], [12, 99]], dtype=np.int32)
    _, _, a0 = host.combine_pairs([(0, 1), (0, 2)], [(1, 2)], 3, small_text, small_target)
    assert a0.tolist() == [[0, 1], [0, 2], [1, 2]]
    with pytest.raises(ValueError, match="Duplicate"):
        host.combine_pairs([(0, 1), (0, 2)], [(1, 2), (2, 1)], 3, small_text, small_target)
    with pytest.raises(ValueError, match="Duplicate"):
        host.combine_pairs([(0, 1), (0, 2)], [(1, 0)], 3, small_text, small_target)
    with pytest.raises(ValueError, match="Out-of-range|self"):
        host.combine_pairs([(0, 1), (0, 2)], [(1, 1)], 3, small_text, small_target)
    bad_text = small_text.copy()
    bad_text[2, 1] = 9
    with pytest.raises(ValueError, match="identical text"):
        host.combine_pairs([(0, 1), (0, 2)], [(1, 2)], 3, bad_text, small_target)
    bad_target = small_target.copy()
    bad_target[2] = bad_target[1]
    with pytest.raises(ValueError, match="distinct target"):
        host.combine_pairs([(0, 1), (0, 2)], [(1, 2)], 3, small_text, bad_target)


def test_command_prompt_builder_has_clean_single_word_system_prompt():
    plan = host.load_plan()
    sys_prompt = plan["command_control"]["system_prompt"].casefold()
    assert "sentence" not in sys_prompt and "one or two" not in sys_prompt
    start_id, audio_id, end_id = plan["model"]["audio_start_pad_end"]

    def fake_render(*, system_prompt, history, user_text, num_audio_tokens):
        word_tok = 500 if "amber" in history[0]["text"] else 501
        block = [start_id, *([audio_id] * num_audio_tokens), end_id] if num_audio_tokens else []
        return [1, word_tok, *block, 2]

    rows = [{"script_text": "hello"}, {"script_text": "world"}]
    built = host.build_command_prompts(fake_render, rows, [2, 3], plan)
    assert built["rule_text"].shape == (2, 2, 3)
    assert built["rule_audio"].shape == (2, 2, 8)
    assert int((built["rule_text"] == audio_id).sum()) == 0
    assert (built["rule_audio"][0] == audio_id).sum(axis=1).tolist() == [2, 2]
    assert (built["rule_audio"][1] == audio_id).sum(axis=1).tolist() == [3, 3]


def test_fixed_swap_preserves_clocks_and_swaps_content():
    plan = make_tiny_plan(test_clips=4, test_p=2, test_e=0)
    lang, g8, late16, valid = make_split_arrays(4, [], [], 5, plan, held=True, seed=7)
    lang["text"][:] = lang["text"][0]
    pairs = [(0, 1), (2, 3)]
    for slots in (g8, late16):
        swapped = host.swap_pack(slots, valid, lang, pairs)
        assert set(swapped) == {"slots", "valid", "audio", "candidates"}
        assert swapped["slots"].shape == (4, 5, 12)
        ordered = host.swapped_order(pairs)
        for row, (receiver, donor) in enumerate(ordered):
            np.testing.assert_array_equal(swapped["slots"][row, :, -4:], slots[receiver, :, -4:])
            np.testing.assert_array_equal(swapped["valid"][row], valid[receiver])
            np.testing.assert_array_equal(swapped["audio"][row], lang["audio"][receiver])
            np.testing.assert_array_equal(swapped["candidates"][row], lang["candidates"][receiver])
            rec_valid = swapped["valid"][row]
            don_valid = valid[donor]
            np.testing.assert_allclose(
                swapped["slots"][row, rec_valid, :-4].mean(axis=0),
                slots[donor, don_valid, :-4].mean(axis=0),
                atol=1e-5,
            )
            assert np.all(swapped["slots"][row, ~rec_valid] == 0.0)
    linear = np.array([[0.0], [12.0]], dtype=np.float32)
    np.testing.assert_array_equal(host.resample_content(linear, 3).ravel(), np.array([0.0, 6.0, 12.0], dtype=np.float32))


def test_command_normalization_and_preflight_fail_fast(tmp_path):
    assert worker.normalize_command("Amber.") == "amber"
    assert worker.normalize_command("  COBALT! ") == "cobalt"
    assert worker.normalize_command("amber,;:?") == "amber"
    assert worker.normalize_command("Sure, amber.") != "amber"

    vocab = {10: "Amber.", 11: " cobalt! ", 12: "nope", 43: ""}
    decode_fn = lambda ids: "".join(vocab.get(int(i), "?") for i in ids)
    good_tokens = np.array([[[10, 43], [11, 43]]] * 110, dtype=np.int64)
    good_lengths = np.full((110, 2), 2, dtype=np.int64)
    res = worker.score_commands(decode_fn, good_tokens, good_lengths, ["amber", "cobalt"], (43, 0))
    assert res["both"] == 110 and res["both_rate"] == 1.0

    unstopped_tokens = np.array([[[10, 10], [11, 43]]] * 10, dtype=np.int64)
    unstopped_lengths = np.full((10, 2), 2, dtype=np.int64)
    res_unstopped = worker.score_commands(decode_fn, unstopped_tokens, unstopped_lengths, ["amber", "cobalt"], (43, 0))
    assert res_unstopped["both"] == 0

    plan = make_tiny_plan()
    lm = TinyLM(vocab_size=48, width=16, n_full=1, seed=29)
    lang_t, g8_t, late16_t, valid_t = make_split_arrays(6, [(0, 1), (0, 2), (3, 4), (3, 5)], [(1, 2), (4, 5)], 3, plan, held=False, seed=32)
    lang_v, g8_v, late16_v, valid_v = make_split_arrays(3, [(0, 1), (0, 2)], [(1, 2)], 3, plan, held=False, seed=33)
    lang_e, g8_e, late16_e, valid_e = make_split_arrays(3, [], [], 3, plan, held=True, seed=34)

    def to_split(lang, g8_arr, l16_arr, v_arr):
        return {k: torch.from_numpy(v).long() for k, v in lang.items()} | {
            "g8": torch.from_numpy(g8_arr),
            "g8_valid": torch.from_numpy(v_arr),
            "late16": torch.from_numpy(l16_arr),
            "late16_valid": torch.from_numpy(v_arr),
        }

    datasets = {
        "train": to_split(lang_t, g8_t, late16_t, valid_t),
        "val": to_split(lang_v, g8_v, late16_v, valid_v),
        "test": to_split(lang_e, g8_e, late16_e, valid_e),
    }

    called = {"smoke": False, "fit": False}
    orig_smoke = worker.smoke
    orig_fit = worker.fit_arm

    def fail_smoke(*args, **kwargs):
        called["smoke"] = True
        return orig_smoke(*args, **kwargs)

    def fail_fit(*args, **kwargs):
        called["fit"] = True
        return orig_fit(*args, **kwargs)

    worker.smoke = fail_smoke
    worker.fit_arm = fail_fit
    try:
        bad_decode = lambda ids: "wrong response."
        with pytest.raises(RuntimeError, match="Pre-flight frozen text-only command compliance failed"):
            worker.experiment(lm, bad_decode, datasets, plan, tmp_path)
        assert not called["smoke"] and not called["fit"]
    finally:
        worker.smoke = orig_smoke
        worker.fit_arm = orig_fit


def test_timing_zero_content_masking_and_shuffled_swap():
    plan = make_tiny_plan()
    lang, g8, late16, valid = make_split_arrays(
        6, [(0, 1), (0, 2), (3, 4), (3, 5)], [(1, 2), (4, 5)], 4, plan, held=False, seed=41
    )
    data = {k: torch.from_numpy(v).long() for k, v in lang.items()} | {
        "g8": torch.from_numpy(g8),
        "g8_valid": torch.from_numpy(valid),
        "late16": torch.from_numpy(late16),
        "late16_valid": torch.from_numpy(valid),
    }
    timing = worker.arm_slots(data, "timing")
    g8_out = worker.arm_slots(data, "g8")
    late_out = worker.arm_slots(data, "late16")
    assert not torch.any(timing[:, :, :-4] != 0.0)
    assert torch.equal(timing[:, :, -4:], g8_out[:, :, -4:])
    assert torch.equal(g8_out[:, :, -4:], late_out[:, :, -4:])
    assert torch.any(g8_out[:, :, :-4] != 0.0)
    assert not torch.equal(g8_out[:, :, :-4], late_out[:, :, :-4])

    idx = torch.tensor([0, 4])
    swap = torch.tensor([True, False])
    p_prompts, p_targets, p_slots = worker.examples(data, idx, "g8", swap)
    s_prompts, s_targets, s_slots = worker.examples(data, idx, "shuffled", swap)
    _, t_targets, t_slots = worker.examples(data, idx, "timing", swap)
    assert torch.equal(p_prompts, s_prompts) and torch.equal(p_slots, s_slots)
    assert torch.equal(p_targets[:4][[1, 0, 3, 2]], s_targets[:4])
    assert torch.equal(p_targets[4:], s_targets[4:])
    assert torch.equal(p_targets, t_targets)
    assert not torch.any(t_slots[:, :, :-4] != 0.0)
    assert torch.equal(p_slots[:, :, -4:], t_slots[:, :, -4:])


def test_tiny_gpu_worker_end_to_end_and_backbone_integrity(tmp_path, monkeypatch):
    plan = make_tiny_plan()
    lm = TinyLM(vocab_size=48, width=16, n_full=1, seed=55)
    before = deepcopy(lm.state_dict())
    lang_t, g8_t, late16_t, valid_t = make_split_arrays(
        6, [(0, 1), (0, 2), (3, 4), (3, 5)], [(1, 2), (4, 5)], 3, plan, held=False, seed=60
    )
    lang_v, g8_v, late16_v, valid_v = make_split_arrays(
        3, [(0, 1), (0, 2)], [(1, 2)], 3, plan, held=False, seed=61
    )
    lang_e, g8_e, late16_e, valid_e = make_split_arrays(
        3, [], [], 3, plan, held=True, seed=62
    )
    test_pairs = [(0, 1), (0, 2)]
    swap_g8 = host.swap_pack(g8_e, valid_e, lang_e, test_pairs)
    swap_l16 = host.swap_pack(late16_e, valid_e, lang_e, test_pairs)

    def to_split(lang, g8_arr, l16_arr, v_arr):
        return {k: torch.from_numpy(v).long() for k, v in lang.items()} | {
            "g8": torch.from_numpy(g8_arr),
            "g8_valid": torch.from_numpy(v_arr),
            "late16": torch.from_numpy(l16_arr),
            "late16_valid": torch.from_numpy(v_arr),
        }

    def to_swap(arrs):
        return {
            "slots": torch.from_numpy(arrs["slots"]),
            "valid": torch.from_numpy(arrs["valid"]),
            "audio": torch.from_numpy(arrs["audio"]).long(),
            "candidates": torch.from_numpy(arrs["candidates"]).long(),
        }

    datasets = {
        "train": to_split(lang_t, g8_t, late16_t, valid_t),
        "val": to_split(lang_v, g8_v, late16_v, valid_v),
        "test": to_split(lang_e, g8_e, late16_e, valid_e),
        "fixed_swap_g8": to_swap(swap_g8),
        "fixed_swap_late16": to_swap(swap_l16),
    }

    def fake_evaluate_commands(model, prompts_3d, cfg, bridge=None, slots=None):
        n = prompts_3d.size(0)
        toks = np.zeros((n, 2, 2), dtype=np.int64)
        toks[:, 0] = [10, 43]
        toks[:, 1] = [11, 43]
        lens = np.full((n, 2), 2, dtype=np.int64)
        return toks, lens

    monkeypatch.setattr(worker, "evaluate_commands", fake_evaluate_commands)
    vocab = {10: "amber.", 11: "Cobalt!", 43: ""}
    decode_fn = lambda ids: "".join(vocab.get(int(i), f"w{int(i)}") for i in ids)

    out = tmp_path / "results"
    out.mkdir()
    result = worker.experiment(lm, decode_fn, datasets, plan, out)
    assert result["preflight_command"]["passed"] is True
    assert result["wiring"]["exact_disable"] is True
    assert set(result["arms"]) == set(worker.FITTED_ARMS)
    for arm in worker.FITTED_ARMS:
        assert result["arms"][arm]["train_pairs"] == 6
        assert result["arms"][arm]["val_pairs"] == 3
        assert (out / f"{arm}.pt").is_file()
        assert (out / f"{arm}_val.npy").is_file()
    for arm in worker.EVALUATED_ARMS:
        assert (out / f"{arm}.npz").is_file()
    assert all(torch.equal(before[k], v) for k, v in lm.state_dict().items())
    assert all(p.grad is None for p in lm.parameters())
    assert not any(m._forward_hooks for m in lm.modules())


def build_synthetic_test_panel():
    labels = ["neutral", "happy", "sad", "angry", "fearful"]
    scripts = ["cremad_TIE", "cremad_DFA", "cremad_IWW"]
    replies = {
        s: [f"{s}_{lab}_distinct_reply_alpha_{k}" for k, lab in enumerate(labels)]
        for s in scripts
    }
    clips = []
    pairs = []
    expressive_pairs = []
    for actor_idx in range(18):
        speaker = f"cremad_{1001 + actor_idx}"
        script = scripts[actor_idx % 3]
        n_expr = 4 if actor_idx < 17 else 3
        if len(pairs) + n_expr > 71:
            n_expr = 71 - len(pairs)
        base_idx = len(clips)
        clips.append({"speaker": speaker, "script_id": script, "delivery": "neutral", "target_reply": replies[script][0]})
        expr_indices = []
        for k in range(1, n_expr + 1):
            idx = len(clips)
            clips.append({"speaker": speaker, "script_id": script, "delivery": labels[k], "target_reply": replies[script][k]})
            pairs.append((base_idx, idx))
            expr_indices.append(idx)
        for a_i in range(len(expr_indices)):
            for b_i in range(a_i + 1, len(expr_indices)):
                if len(expressive_pairs) < 44:
                    expressive_pairs.append((expr_indices[a_i], expr_indices[b_i]))
    while len(clips) < 110:
        idx = len(clips)
        speaker = f"cremad_{1001 + (idx % 18)}"
        script = scripts[idx % 3]
        clips.append({"speaker": speaker, "script_id": script, "delivery": "neutral", "target_reply": replies[script][0]})
    return {"clips": clips[:110], "pairs": pairs[:71], "expressive_pairs": expressive_pairs[:44], "choices": replies}


def test_scoring_71_primary_44_expressive_fixed_swap_and_gates():
    plan = host.load_plan()
    panel = build_synthetic_test_panel()
    assert len(panel["clips"]) == 110
    assert len(panel["pairs"]) == 71
    assert len(panel["expressive_pairs"]) == 44
    n_clips = len(panel["clips"])
    stops = tuple(plan["model"]["stops"])
    stop_id = stops[0]

    text_to_id = {}
    id_to_text = {1: "amber.", 2: "cobalt!", 3: "wrong"}
    next_id = 10
    for opts in panel["choices"].values():
        for opt in opts:
            text_to_id[opt] = next_id
            id_to_text[next_id] = opt
            next_id += 1
    id_to_text[9] = "generic_flat_reply"
    decode_fn = lambda ids: "".join(id_to_text.get(int(i), "") for i in ids)

    clip_choice_idx = [
        panel["choices"][c["script_id"]].index(c["target_reply"]) for c in panel["clips"]
    ]

    def make_output(accuracy_mode, cmd_ok_count=110, swap_donor=None):
        n = len(swap_donor) if swap_donor is not None else n_clips
        logp = np.full((n, 5), -2.0, dtype=np.float32)
        gen = np.full((n, 4), plan["model"]["pad"], dtype=np.int32)
        lens = np.full((n,), 2, dtype=np.int32)
        for r in range(n):
            clip_i = swap_donor[r][0] if swap_donor is not None else r
            donor_i = swap_donor[r][1] if swap_donor is not None else r
            if accuracy_mode == "perfect":
                target_idx = clip_choice_idx[clip_i]
                logp[r, target_idx] = -0.1
                tok = text_to_id[panel["clips"][clip_i]["target_reply"]]
            elif accuracy_mode == "good":
                target_idx = clip_choice_idx[clip_i] if clip_i % 5 != 0 else 0
                logp[r, target_idx] = -0.2
                tok = text_to_id[panel["clips"][clip_i]["target_reply"]] if clip_i % 5 != 0 else 9
            elif accuracy_mode == "donor":
                target_idx = clip_choice_idx[donor_i]
                logp[r, target_idx] = -0.1
                tok = text_to_id[panel["clips"][donor_i]["target_reply"]]
            else:
                logp[r, 0] = -0.5
                tok = 9
            gen[r, 0] = tok
            gen[r, 1] = stop_id
        out = {"logp": logp, "generated": gen, "lengths": lens}
        if swap_donor is None:
            rt = np.zeros((n, 2, 2), dtype=np.int64)
            rl = np.full((n, 2), 2, dtype=np.int64)
            for i in range(n):
                if i < cmd_ok_count:
                    rt[i, 0] = [1, stop_id]
                    rt[i, 1] = [2, stop_id]
                else:
                    rt[i, 0] = [3, stop_id]
                    rt[i, 1] = [3, stop_id]
            out["rule_tokens"] = rt
            out["rule_lengths"] = rl
        return out

    ordered = host.swapped_order(panel["pairs"])
    outputs = {
        "late16": make_output("perfect", cmd_ok_count=109),
        "g8": make_output("good", cmd_ok_count=108),
        "fixed_swap_late16": make_output("donor", swap_donor=ordered),
        "fixed_swap_g8": make_output("donor", swap_donor=ordered),
        "timing": make_output("flat", cmd_ok_count=110),
        "shuffled": make_output("flat", cmd_ok_count=110),
        "text": make_output("flat", cmd_ok_count=110),
        "text_g8": make_output("flat", cmd_ok_count=110),
        "text_late16": make_output("flat", cmd_ok_count=110),
        "text_timing": make_output("flat", cmd_ok_count=110),
        "text_shuffled": make_output("flat", cmd_ok_count=110),
    }
    counts = np.full(n_clips, 8, dtype=np.int64)
    levels = np.linspace(0.1, 0.5, n_clips, dtype=np.float32)

    graded = host.score_predictions(panel, decode_fn, outputs, counts, levels, plan, draws=200)
    assert graded["arms"]["late16"]["primary"]["pairs"] == 71
    assert graded["arms"]["late16"]["primary"]["both"] == 71
    assert graded["arms"]["late16"]["primary"]["free"] == 71
    assert graded["arms"]["late16"]["expressive"]["pairs"] == 44
    assert graded["arms"]["late16"]["expressive"]["both"] == 44
    assert graded["arms"]["late16"]["expressive"]["free"] == 44
    assert graded["arms"]["fixed_swap_late16"]["primary"]["both"] == 0
    assert graded["arms"]["fixed_swap_late16"]["normalized_changes"] > 0
    assert graded["commands"]["text"]["both"] == 110
    assert graded["commands"]["late16"]["both"] == 109
    assert graded["effects"]["late16_vs_g8"]["primary"]["exact_sign"]["both"]["draws"] == 2**18
    assert graded["gates"]["late16"]["all_pass"] is True

    outputs_cmd_drop = dict(outputs)
    outputs_cmd_drop["late16"] = make_output("perfect", cmd_ok_count=98)
    graded_drop = host.score_predictions(panel, decode_fn, outputs_cmd_drop, counts, levels, plan, draws=200)
    assert graded_drop["gates"]["late16"]["conditions"]["command_minimum"] is False
    assert graded_drop["gates"]["late16"]["conditions"]["command_vs_text"] is False
    assert graded_drop["gates"]["late16"]["all_pass"] is False


def test_preview_staging_with_mocked_packs(tmp_path):
    plan = make_tiny_plan()
    plan_path = tmp_path / "reply_lora_g8_late_plan.json"
    host.write_json(plan_path, plan)
    pack_dir = tmp_path / "packs"
    pack_dir.mkdir()

    lang_t, g8_t, l16_t, valid_t = make_split_arrays(
        6, [(0, 1), (0, 2), (3, 4), (3, 5)], [(1, 2), (4, 5)], 3, plan, held=False, seed=71
    )
    lang_v, g8_v, l16_v, valid_v = make_split_arrays(
        3, [(0, 1), (0, 2)], [(1, 2)], 3, plan, held=False, seed=72
    )
    lang_e, g8_e, l16_e, valid_e = make_split_arrays(
        3, [], [], 3, plan, held=True, seed=73
    )
    swap_g8 = host.swap_pack(g8_e, valid_e, lang_e, [(0, 1), (0, 2)])
    swap_l16 = host.swap_pack(l16_e, valid_e, lang_e, [(0, 1), (0, 2)])

    manifest_files = {
        "train_language.npz": host.save_npz_atomic(pack_dir / "train_language.npz", lang_t),
        "val_language.npz": host.save_npz_atomic(pack_dir / "val_language.npz", lang_v),
        "test_language.npz": host.save_npz_atomic(pack_dir / "test_language.npz", lang_e),
        "train_g8.npz": host.save_npz_atomic(pack_dir / "train_g8.npz", {"slots": g8_t, "valid": valid_t}),
        "val_g8.npz": host.save_npz_atomic(pack_dir / "val_g8.npz", {"slots": g8_v, "valid": valid_v}),
        "test_g8.npz": host.save_npz_atomic(pack_dir / "test_g8.npz", {"slots": g8_e, "valid": valid_e}),
        "train_late16.npz": host.save_npz_atomic(pack_dir / "train_late16.npz", {"slots": l16_t, "valid": valid_t}),
        "val_late16.npz": host.save_npz_atomic(pack_dir / "val_late16.npz", {"slots": l16_v, "valid": valid_v}),
        "test_late16.npz": host.save_npz_atomic(pack_dir / "test_late16.npz", {"slots": l16_e, "valid": valid_e}),
        "fixed_swap_g8.npz": host.save_npz_atomic(pack_dir / "fixed_swap_g8.npz", swap_g8),
        "fixed_swap_late16.npz": host.save_npz_atomic(pack_dir / "fixed_swap_late16.npz", swap_l16),
    }
    host.write_json(
        pack_dir / "manifest.json",
        {"study": worker.STUDY, "plan_sha": host.digest(plan_path), "files": manifest_files},
    )

    report = host.preview(pack_dir=pack_dir, plan_path=plan_path)
    assert report["study"] == "reply_lora_g8_late"
    assert report["session_template"] == "replylora113-<job8>"
    assert report["payload_bytes"] > 0
    assert report["shapes"]["train"]["all_pairs"] == [6, 2]
    assert report["shapes"]["val"]["all_pairs"] == [3, 2]
    assert report["shapes"]["test"]["g8"] == [3, 3, 12]
    assert report["shapes"]["fixed_swap_g8"]["slots"] == [4, 3, 12]
    assert report["shapes"]["fixed_swap_late16"]["slots"] == [4, 3, 12]


def test_launch_enforces_single_attempt_flags_and_cleanup(tmp_path, monkeypatch):
    plan = make_tiny_plan()
    plan_path = tmp_path / "reply_lora_g8_late_plan.json"
    host.write_json(plan_path, plan)
    pack_dir = tmp_path / "packs"
    pack_dir.mkdir()
    lang_t, g8_t, l16_t, valid_t = make_split_arrays(
        6, [(0, 1), (0, 2), (3, 4), (3, 5)], [(1, 2), (4, 5)], 3, plan, held=False, seed=81
    )
    lang_v, g8_v, l16_v, valid_v = make_split_arrays(
        3, [(0, 1), (0, 2)], [(1, 2)], 3, plan, held=False, seed=82
    )
    lang_e, g8_e, l16_e, valid_e = make_split_arrays(
        3, [], [], 3, plan, held=True, seed=83
    )
    swap_g8 = host.swap_pack(g8_e, valid_e, lang_e, [(0, 1), (0, 2)])
    swap_l16 = host.swap_pack(l16_e, valid_e, lang_e, [(0, 1), (0, 2)])
    manifest_files = {
        "train_language.npz": host.save_npz_atomic(pack_dir / "train_language.npz", lang_t),
        "val_language.npz": host.save_npz_atomic(pack_dir / "val_language.npz", lang_v),
        "test_language.npz": host.save_npz_atomic(pack_dir / "test_language.npz", lang_e),
        "train_g8.npz": host.save_npz_atomic(pack_dir / "train_g8.npz", {"slots": g8_t, "valid": valid_t}),
        "val_g8.npz": host.save_npz_atomic(pack_dir / "val_g8.npz", {"slots": g8_v, "valid": valid_v}),
        "test_g8.npz": host.save_npz_atomic(pack_dir / "test_g8.npz", {"slots": g8_e, "valid": valid_e}),
        "train_late16.npz": host.save_npz_atomic(pack_dir / "train_late16.npz", {"slots": l16_t, "valid": valid_t}),
        "val_late16.npz": host.save_npz_atomic(pack_dir / "val_late16.npz", {"slots": l16_v, "valid": valid_v}),
        "test_late16.npz": host.save_npz_atomic(pack_dir / "test_late16.npz", {"slots": l16_e, "valid": valid_e}),
        "fixed_swap_g8.npz": host.save_npz_atomic(pack_dir / "fixed_swap_g8.npz", swap_g8),
        "fixed_swap_late16.npz": host.save_npz_atomic(pack_dir / "fixed_swap_late16.npz", swap_l16),
    }
    host.write_json(
        pack_dir / "manifest.json",
        {"study": worker.STUDY, "plan_sha": host.digest(plan_path), "files": manifest_files},
    )

    seen = {}

    class FakeProc:
        pid = 12345

        def __init__(self, cmd, **kwargs):
            seen["cmd"] = cmd
            seen["env"] = kwargs["env"]

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(host, "pool_ready_accounts", lambda: 1)
    monkeypatch.setattr(host, "active_sessions", lambda: "")
    monkeypatch.setattr(host.subprocess, "Popen", FakeProc)
    monkeypatch.setattr(host, "cleanup_session", lambda s: seen.setdefault("cleaned", s) == s)
    monkeypatch.setattr(host, "verify_download", lambda target, job: seen.setdefault("verified", job))

    jobs_dir = tmp_path / "jobs"
    attempt_path = tmp_path / "attempt.json"
    release_path = tmp_path / "release.json"
    result_path = tmp_path / "result.json"
    sig = host.launch(
        pack_dir=pack_dir,
        plan_path=plan_path,
        jobs_dir=jobs_dir,
        attempt_path=attempt_path,
        release_path=release_path,
        result_path=result_path,
    )
    cmd = seen["cmd"]
    session = f"replylora113-{sig['job'][:8]}"
    assert cmd[:8] == ["colab-pool", "run", "--account", "auto", "--gpu", "T4", "--session", session]
    assert "--download-on-fail" in cmd
    assert seen["cleaned"] == session
    assert seen["verified"] == sig["job"]
    assert attempt_path.is_file() and release_path.is_file()
    with pytest.raises(ValueError, match="Single attempt"):
        host.launch(
            pack_dir=pack_dir,
            plan_path=plan_path,
            jobs_dir=jobs_dir,
            attempt_path=attempt_path,
            release_path=release_path,
            result_path=result_path,
        )
