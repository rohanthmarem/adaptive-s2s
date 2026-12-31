import tempfile
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from scripts import v6_reply_lora_late16_cmd as host
from scripts import v6_reply_lora_late16_cmd_gpu as worker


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
    def __init__(self, vocab_size=64, width=16, n_full=1, seed=17):
        super().__init__()
        torch.manual_seed(seed)
        self.model = TinyBackbone(vocab_size, width, n_full=n_full)
        self.lm_head = nn.Linear(width, vocab_size, bias=False)
        self.eval().requires_grad_(False)

    def get_input_embeddings(self):
        return self.model.embed

    def get_output_embeddings(self):
        return self.lm_head


def make_slots(n_clips, max_slots, seed, shift=0.2):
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


def make_tiny_plan(
    train_clips=6,
    train_p=4,
    train_e=2,
    val_clips=3,
    val_p=2,
    val_e=1,
    test_clips=3,
    test_p=2,
    test_e=1,
):
    plan = deepcopy(host.load_plan())
    plan["model"].update(
        embedding_dimension=16,
        blocks=4,
        full=1,
        audio_start_pad_end=[50, 51, 52],
        pad=0,
        stops=[53, 0],
    )
    plan["bridge"].update(projector_hidden=8, output_width=16)
    plan["lora"].update(rank=2, alpha=4, lr=0.01)
    plan["training"].update(
        epochs=2,
        eval_per_epoch=2,
        bridge_lr=0.01,
        lora_lr=0.01,
        batch_pairs=2,
        micro_pairs=1,
        vocab_chunk=16,
        wiring={"pairs": 2, "steps": 3},
    )
    plan["command_replay"].update(every_steps=2, batch_size=2, loss_weight=0.5)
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


def fake_render_and_encode(plan):
    start_id, audio_id, end_id = plan["model"]["audio_start_pad_end"]
    word_map = {w: [30 + i] for i, w in enumerate(plan["command_replay"]["words"])}

    def render_fn(*, system_prompt, history, user_text, num_audio_tokens):
        matched = 39
        for w, toks in word_map.items():
            if w in history[0]["text"]:
                matched = toks[0]
                break
        script_tok = 5 + (sum(ord(ch) for ch in user_text) % 4)
        block = [start_id, *([audio_id] * num_audio_tokens), end_id] if num_audio_tokens else []
        return [3, matched, *block, script_tok]

    def encode_fn(text):
        return word_map[text]

    return render_fn, encode_fn


def make_split_arrays(n_clips, primary, expr, max_slots, plan, held, seed):
    pad = plan["model"]["pad"]
    start_id, audio_id, end_id = plan["model"]["audio_start_pad_end"]
    stop_id = plan["model"]["stops"][0]
    late16, valid = make_slots(n_clips, max_slots, seed=seed, shift=0.3)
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
        p_arr = np.asarray(primary, dtype=np.int64).reshape(-1, 2)
        e_arr = np.asarray(expr, dtype=np.int64).reshape(-1, 2)
        all_arr = np.concatenate([p_arr, e_arr], axis=0) if len(e_arr) else p_arr.copy()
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
                w_tok = 40 + w_idx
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
    return lang, late16, valid


def make_fixed_swap(slots, valid, lang, pairs, tag="P113"):
    ordered = host.swapped_order(pairs, tag=tag)
    rows = np.asarray([i for i, _ in ordered], dtype=np.int64)
    swapped = slots[rows].copy()
    for row, (rec_i, don_i) in enumerate(ordered):
        count = int(valid[rec_i].sum())
        donor = torch.from_numpy(slots[don_i, valid[don_i], :-4])
        swapped[row, :count, :-4] = worker.resample_content_tensor(donor, count).numpy()
        swapped[row, count:] = 0.0
    return {
        "slots": swapped,
        "valid": valid[rows],
        "audio": lang["audio"][rows],
        "candidates": lang["candidates"][rows],
    }


def make_prepared_packs(pack_dir, plan_path, plan):
    lang_t, l16_t, valid_t = make_split_arrays(
        6, [(0, 1), (0, 2), (3, 4), (3, 5)], [(1, 2), (4, 5)], 3, plan, held=False, seed=71
    )
    lang_v, l16_v, valid_v = make_split_arrays(
        3, [(0, 1), (0, 2)], [(1, 2)], 3, plan, held=False, seed=72
    )
    lang_e, l16_e, valid_e = make_split_arrays(
        3, [], [], 3, plan, held=True, seed=73
    )
    swap_l16 = make_fixed_swap(l16_e, valid_e, lang_e, [(0, 1), (0, 2)], tag="P113")
    render_fn, encode_fn = fake_render_and_encode(plan)
    train_clips = [{"script_text": f"script_{i}"} for i in range(6)]
    cmd_arrays = host.build_train_command_pack(render_fn, encode_fn, train_clips, valid_t.sum(axis=1), plan)
    manifest_files = {
        "train_language.npz": host.save_npz_atomic(pack_dir / "train_language.npz", lang_t),
        "val_language.npz": host.save_npz_atomic(pack_dir / "val_language.npz", lang_v),
        "test_language.npz": host.save_npz_atomic(pack_dir / "test_language.npz", lang_e),
        "train_late16.npz": host.save_npz_atomic(pack_dir / "train_late16.npz", {"slots": l16_t, "valid": valid_t}),
        "val_late16.npz": host.save_npz_atomic(pack_dir / "val_late16.npz", {"slots": l16_v, "valid": valid_v}),
        "test_late16.npz": host.save_npz_atomic(pack_dir / "test_late16.npz", {"slots": l16_e, "valid": valid_e}),
        "fixed_swap_late16.npz": host.save_npz_atomic(pack_dir / "fixed_swap_late16.npz", swap_l16),
        "train_command.npz": host.save_npz_atomic(pack_dir / "train_command.npz", cmd_arrays),
    }
    host.write_json(
        pack_dir / "manifest.json",
        {"study": worker.STUDY, "plan_sha": host.digest(plan_path), "files": manifest_files},
    )
    return manifest_files


def test_disjoint_trigger_words_and_plan_contract():
    plan = host.load_plan()
    assert plan["id"] == "P114"
    assert plan["study"] == "reply_lora_late16_cmd"
    assert plan["training"]["epochs"] == 2
    assert plan["training"]["checkpoints"] == [0.5, 1.0, 1.5, 2.0]
    assert plan["training"]["lora_lr"] == 2.5e-5
    assert plan["training"]["bridge_lr"] == 2.0e-4
    assert plan["training"]["weight_decay"] == 0.02
    assert plan["training"]["clock_drop_prob"] == 0.35
    assert plan["command_replay"]["words"] == [
        "cedar",
        "marble",
        "lantern",
        "velvet",
        "harbor",
        "pebble",
        "willow",
        "quartz",
    ]
    assert plan["command_control"]["words"] == ["amber", "cobalt"]
    worker.assert_disjoint_command_words(plan["command_replay"]["words"], plan["command_control"]["words"])
    with pytest.raises(ValueError, match="overlap"):
        worker.assert_disjoint_command_words(["cedar", "Amber"], ["amber", "cobalt"])
    with pytest.raises(ValueError, match="overlap"):
        worker.assert_disjoint_command_words(["cedar", "cobalt"], ["amber", "cobalt"])
    with pytest.raises(ValueError, match="unique"):
        worker.assert_disjoint_command_words(["cedar", "CEDAR"], ["amber", "cobalt"])


def test_prepare_reuses_p113_packs_and_builds_train_only_command_pack():
    plan = make_tiny_plan()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        plan_path = root / "plan.json"
        host.write_json(plan_path, plan)
        src_dir = root / "p113_packs"
        dst_dir = root / "p114_packs"
        src_dir.mkdir()

        lang_t, l16_t, valid_t = make_split_arrays(
            6, [(0, 1), (0, 2), (3, 4), (3, 5)], [(1, 2), (4, 5)], 3, plan, held=False, seed=11
        )
        lang_v, l16_v, valid_v = make_split_arrays(
            3, [(0, 1), (0, 2)], [(1, 2)], 3, plan, held=False, seed=12
        )
        lang_e, l16_e, valid_e = make_split_arrays(
            3, [], [], 3, plan, held=True, seed=13
        )
        swap_l16 = make_fixed_swap(l16_e, valid_e, lang_e, [(0, 1), (0, 2)], tag="P113")
        src_files = {
            "train_language.npz": host.save_npz_atomic(src_dir / "train_language.npz", lang_t),
            "val_language.npz": host.save_npz_atomic(src_dir / "val_language.npz", lang_v),
            "test_language.npz": host.save_npz_atomic(src_dir / "test_language.npz", lang_e),
            "train_late16.npz": host.save_npz_atomic(src_dir / "train_late16.npz", {"slots": l16_t, "valid": valid_t}),
            "val_late16.npz": host.save_npz_atomic(src_dir / "val_late16.npz", {"slots": l16_v, "valid": valid_v}),
            "test_late16.npz": host.save_npz_atomic(src_dir / "test_late16.npz", {"slots": l16_e, "valid": valid_e}),
            "fixed_swap_late16.npz": host.save_npz_atomic(src_dir / "fixed_swap_late16.npz", swap_l16),
        }
        host.write_json(src_dir / "manifest.json", {"study": "reply_lora_g8_late", "files": src_files})

        panels = {
            "train": {"clips": [{"script_text": f"train_sentence_{i}"} for i in range(6)]},
            "val": {"clips": [{"script_text": f"val_sentence_{i}"} for i in range(3)]},
            "test": {"clips": [{"script_text": f"test_sentence_{i}"} for i in range(3)], "pairs": [(0, 1), (0, 2)]},
        }
        render_fn, encode_fn = fake_render_and_encode(plan)
        manifest = host.prepare(
            source_pack_dir=src_dir,
            pack_dir=dst_dir,
            plan_path=plan_path,
            panels=panels,
            tokenizer_bundle=(render_fn, encode_fn, plan["model"]["stops"]),
        )
        assert set(manifest["files"]) == set(worker.PACKS)
        for name in host.REUSED_PACKS:
            assert manifest["files"][name]["sha"] == src_files[name]["sha"]
        with np.load(dst_dir / "train_command.npz", allow_pickle=False) as cmd_raw:
            assert cmd_raw["clip_index"].tolist() == [0, 1, 2, 3, 4, 5]
            assert cmd_raw["word_index"].tolist() == [0, 1, 2, 3, 4, 5]
            audio_pad = plan["model"]["audio_start_pad_end"][1]
            assert (cmd_raw["prompt"] == audio_pad).sum(axis=1).tolist() == valid_t.sum(axis=1).tolist()
            assert (cmd_raw["target"][:, -1] == plan["model"]["stops"][0]).all()


def test_clock_channel_dropout_zeros_only_8_to_12_on_late16_and_never_timing():
    slots, _ = make_slots(8, 4, seed=21)
    tensor = torch.from_numpy(slots)
    gen_late = torch.Generator().manual_seed(99)
    dropped_all = worker.apply_clock_dropout(tensor, "late16", 1.0, generator=gen_late, group_size=1)
    assert torch.equal(dropped_all[:, :, :8], tensor[:, :, :8])
    assert torch.all(dropped_all[:, :, 8:12] == 0.0)
    assert torch.any(tensor[:, :, 8:12] != 0.0)

    gen_partial = torch.Generator().manual_seed(1234)
    dropped_part = worker.apply_clock_dropout(tensor, "late16", 0.5, generator=gen_partial, group_size=2)
    assert torch.equal(dropped_part[:, :, :8], tensor[:, :, :8])
    for pair_row in range(0, 8, 2):
        row0_zero = bool(torch.all(dropped_part[pair_row, :, 8:12] == 0.0))
        row1_zero = bool(torch.all(dropped_part[pair_row + 1, :, 8:12] == 0.0))
        assert row0_zero == row1_zero

    timing_out = worker.apply_clock_dropout(tensor, "timing", 1.0, generator=torch.Generator().manual_seed(7))
    assert torch.equal(timing_out, tensor)
    shuffled_out = worker.apply_clock_dropout(tensor, "shuffled", 1.0, generator=torch.Generator().manual_seed(7))
    assert torch.equal(shuffled_out, tensor)

    plan = make_tiny_plan()
    lm = TinyLM(vocab_size=64, width=16, n_full=1, seed=23)
    lang_t, l16_t, valid_t = make_split_arrays(
        6, [(0, 1), (0, 2), (3, 4), (3, 5)], [(1, 2), (4, 5)], 3, plan, held=False, seed=24
    )
    train_data = {k: torch.from_numpy(v).long() for k, v in lang_t.items()} | {
        "late16": torch.from_numpy(l16_t),
        "late16_valid": torch.from_numpy(valid_t),
    }
    joint_late, _ = worker.prepare_joint(lm, train_data, plan, "late16")
    joint_timing, _ = worker.prepare_joint(lm, train_data, plan, "timing")
    assert joint_late.clock_drop_prob == 0.35
    assert joint_timing.clock_drop_prob == 0.0


def test_half_epoch_checkpoints_best_restore_and_lr_schedule():
    assert worker.checkpoint_schedule(53, 1, 2) == {26: 0.5, 53: 1.0}
    assert worker.checkpoint_schedule(53, 2, 2) == {26: 1.5, 53: 2.0}
    assert worker.checkpoint_schedule(3, 1, 2) == {1: 0.5, 3: 1.0}
    assert worker.lr_multiplier(0, 100, 0.1) == pytest.approx(0.1)
    assert worker.lr_multiplier(9, 100, 0.1) == pytest.approx(1.0)
    assert worker.lr_multiplier(99, 100, 0.1) < 0.01

    plan = make_tiny_plan()
    lm = TinyLM(vocab_size=64, width=16, n_full=1, seed=31)
    lang_t, l16_t, valid_t = make_split_arrays(
        6, [(0, 1), (0, 2), (3, 4), (3, 5)], [(1, 2), (4, 5)], 3, plan, held=False, seed=32
    )
    lang_v, l16_v, valid_v = make_split_arrays(
        3, [(0, 1), (0, 2)], [(1, 2)], 3, plan, held=False, seed=33
    )
    render_fn, encode_fn = fake_render_and_encode(plan)
    cmd_arr = host.build_train_command_pack(
        render_fn, encode_fn, [{"script_text": f"s{i}"} for i in range(6)], valid_t.sum(axis=1), plan
    )
    train_data = {k: torch.from_numpy(v).long() for k, v in lang_t.items()} | {
        "late16": torch.from_numpy(l16_t),
        "late16_valid": torch.from_numpy(valid_t),
    }
    val_data = {k: torch.from_numpy(v).long() for k, v in lang_v.items()} | {
        "late16": torch.from_numpy(l16_v),
        "late16_valid": torch.from_numpy(valid_v),
    }
    cmd_data = {k: torch.from_numpy(v).long() for k, v in cmd_arr.items()}

    with tempfile.TemporaryDirectory() as tmp:
        ckpt_a = Path(tmp).resolve() / "late16_a.pt"
        ckpt_b = Path(tmp).resolve() / "late16_b.pt"
        val_trace_a, stats_a = worker.fit_arm(lm, train_data, val_data, cmd_data, "late16", plan, ckpt_a)
        val_trace_b, stats_b = worker.fit_arm(lm, train_data, val_data, cmd_data, "late16", plan, ckpt_b)
        assert stats_a["checkpoints"] == [0.5, 1.0, 1.5, 2.0]
        assert val_trace_a.shape == (4, 12)
        assert stats_a["best_checkpoint"] in {0.5, 1.0, 1.5, 2.0}
        assert stats_a["best_checkpoint_index"] == int(np.argmin(stats_a["validation"]))
        assert stats_a["command_steps"] == 3
        assert any(v is not None and v > 0 for v in stats_a["command_training"])
        assert stats_a["replay_error"] <= 0.005
        assert ckpt_a.is_file()
        np.testing.assert_allclose(val_trace_a, val_trace_b, atol=1e-6, rtol=0.0)
        assert stats_a["validation"] == pytest.approx(stats_b["validation"], abs=1e-6)


def test_command_replay_arm_features_and_gradient_contribution():
    plan = make_tiny_plan()
    lm = TinyLM(vocab_size=64, width=16, n_full=1, seed=41)
    lang_t, l16_t, valid_t = make_split_arrays(
        6, [(0, 1), (0, 2), (3, 4), (3, 5)], [(1, 2), (4, 5)], 3, plan, held=False, seed=42
    )
    render_fn, encode_fn = fake_render_and_encode(plan)
    cmd_arr = host.build_train_command_pack(
        render_fn, encode_fn, [{"script_text": f"s{i}"} for i in range(6)], valid_t.sum(axis=1), plan
    )
    train_data = {k: torch.from_numpy(v).long() for k, v in lang_t.items()} | {
        "late16": torch.from_numpy(l16_t),
        "late16_valid": torch.from_numpy(valid_t),
    }
    cmd_data = {k: torch.from_numpy(v).long() for k, v in cmd_arr.items()}
    cmd_idx = torch.tensor([0, 1, 2, 3])
    donor_perm = torch.tensor([3, 4, 5, 0, 1, 2])

    p_late, t_late, s_late = worker.command_examples(train_data, cmd_data, cmd_idx, "late16")
    p_tim, t_tim, s_tim = worker.command_examples(train_data, cmd_data, cmd_idx, "timing")
    p_shuf, t_shuf, s_shuf = worker.command_examples(train_data, cmd_data, cmd_idx, "shuffled", donor_perm)

    assert torch.equal(p_late, p_tim) and torch.equal(p_late, p_shuf)
    assert torch.equal(t_late, t_tim) and torch.equal(t_late, t_shuf)
    assert torch.all(s_tim[:, :, :8] == 0.0)
    assert torch.equal(s_tim[:, :, 8:12], s_late[:, :, 8:12])
    assert torch.equal(s_shuf[:, :, 8:12], s_late[:, :, 8:12])
    assert not torch.equal(s_shuf[:, :, :8], s_late[:, :, :8])
    assert torch.equal(worker.validate_mask(s_shuf), train_data["late16_valid"][cmd_idx])

    indices = torch.tensor([0, 1])
    swap = torch.zeros(6, dtype=torch.bool)
    joint_no_cmd, opt_no_cmd = worker.prepare_joint(lm, train_data, plan, "late16", clock_drop_prob=0.0)
    joint_with_cmd, opt_with_cmd = worker.prepare_joint(lm, train_data, plan, "late16", clock_drop_prob=0.0)
    with joint_no_cmd.adapters.connected(lm):
        _, c_none = worker.train_step(lm, joint_no_cmd, train_data, indices, swap, "late16", plan, opt_no_cmd)
    with joint_with_cmd.adapters.connected(lm):
        _, c_val = worker.train_step(
            lm,
            joint_with_cmd,
            train_data,
            indices,
            swap,
            "late16",
            plan,
            opt_with_cmd,
            cmd_inputs=(p_late[:2], t_late[:2], s_late[:2]),
        )
    assert c_none is None
    assert c_val is not None and c_val > 0.0
    assert any(
        not torch.equal(a, b)
        for a, b in zip(joint_no_cmd.parameters(), joint_with_cmd.parameters(), strict=True)
    )


def test_pool_ready_accounts_filters_requested_account(monkeypatch):
    payload = {
        "accounts": [
            {"name": "vm", "status": "ready", "free": True, "active_assignments": 0},
            {"name": "mac", "status": "ready", "free": False, "active_assignments": 1},
        ]
    }

    def fake_run(cmd, **kwargs):
        return SimpleNamespace(stdout=host.json.dumps(payload))

    monkeypatch.setattr(host.subprocess, "run", fake_run)
    assert host.pool_ready_accounts("auto") == 1
    assert host.pool_ready_accounts("vm") == 1
    assert host.pool_ready_accounts("mac") == 0


def test_preflight_command_abort_and_tiny_worker_end_to_end(monkeypatch):
    plan = make_tiny_plan()
    lm = TinyLM(vocab_size=64, width=16, n_full=1, seed=55)
    before = deepcopy(lm.state_dict())
    lang_t, l16_t, valid_t = make_split_arrays(
        6, [(0, 1), (0, 2), (3, 4), (3, 5)], [(1, 2), (4, 5)], 3, plan, held=False, seed=60
    )
    lang_v, l16_v, valid_v = make_split_arrays(
        3, [(0, 1), (0, 2)], [(1, 2)], 3, plan, held=False, seed=61
    )
    lang_e, l16_e, valid_e = make_split_arrays(
        3, [], [], 3, plan, held=True, seed=62
    )
    swap_l16 = make_fixed_swap(l16_e, valid_e, lang_e, [(0, 1), (0, 2)], tag="P113")
    render_fn, encode_fn = fake_render_and_encode(plan)
    cmd_arr = host.build_train_command_pack(
        render_fn, encode_fn, [{"script_text": f"s{i}"} for i in range(6)], valid_t.sum(axis=1), plan
    )

    def to_split(lang, l16_arr, v_arr):
        return {k: torch.from_numpy(v).long() for k, v in lang.items()} | {
            "late16": torch.from_numpy(l16_arr),
            "late16_valid": torch.from_numpy(v_arr),
        }

    datasets = {
        "train": to_split(lang_t, l16_t, valid_t),
        "val": to_split(lang_v, l16_v, valid_v),
        "test": to_split(lang_e, l16_e, valid_e),
        "fixed_swap_late16": {
            "slots": torch.from_numpy(swap_l16["slots"]),
            "valid": torch.from_numpy(swap_l16["valid"]),
            "audio": torch.from_numpy(swap_l16["audio"]).long(),
            "candidates": torch.from_numpy(swap_l16["candidates"]).long(),
        },
        "train_command": {k: torch.from_numpy(v).long() for k, v in cmd_arr.items()},
    }

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        called = {"smoke": False, "fit": False}

        def fail_smoke(*args, **kwargs):
            called["smoke"] = True
            raise AssertionError("smoke must not run when preflight fails")

        def fail_fit(*args, **kwargs):
            called["fit"] = True
            raise AssertionError("fit_arm must not run when preflight fails")

        def bad_decode(ids):
            return "wrong reply."

        with monkeypatch.context() as mp:
            mp.setattr(worker, "smoke", fail_smoke)
            mp.setattr(worker, "fit_arm", fail_fit)
            with pytest.raises(RuntimeError, match="Pre-flight frozen text-only command compliance failed"):
                worker.experiment(lm, bad_decode, datasets, plan, root / "abort")
            assert not called["smoke"] and not called["fit"]

        def fake_evaluate_commands(model, prompts_3d, cfg, bridge=None, slots=None):
            n = prompts_3d.size(0)
            toks = np.zeros((n, 2, 2), dtype=np.int64)
            toks[:, 0] = [10, 53]
            toks[:, 1] = [11, 53]
            lens = np.full((n, 2), 2, dtype=np.int64)
            return toks, lens

        monkeypatch.setattr(worker, "evaluate_commands", fake_evaluate_commands)
        vocab = {10: "amber.", 11: "Cobalt!", 53: ""}

        def good_decode(ids):
            return "".join(vocab.get(int(i), f"w{int(i)}") for i in ids)

        out = root / "results"
        out.mkdir()
        result = worker.experiment(lm, good_decode, datasets, plan, out)
        assert result["preflight_command"]["passed"] is True
        assert result["wiring"]["exact_disable"] is True
        assert set(result["arms"]) == {"late16", "timing", "shuffled"}
        for arm in worker.FITTED_ARMS:
            assert result["arms"][arm]["checkpoints"] == [0.5, 1.0, 1.5, 2.0]
            assert result["arms"][arm]["command_steps"] > 0
            assert (out / f"{arm}.pt").is_file()
            assert (out / f"{arm}_val.npy").is_file()
        assert result["arms"]["late16"]["clock_drop_prob"] == 0.35
        assert result["arms"]["timing"]["clock_drop_prob"] == 0.0
        assert result["arms"]["shuffled"]["clock_drop_prob"] == 0.0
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


def test_scoring_14_condition_gate_pass_and_fail_cases():
    plan = host.load_plan()
    panel = build_synthetic_test_panel()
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

    def decode_fn(ids):
        return "".join(id_to_text.get(int(i), "") for i in ids)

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

    ordered = host.swapped_order(panel["pairs"], tag="P113")
    outputs = {
        "late16": make_output("perfect", cmd_ok_count=109),
        "fixed_swap_late16": make_output("donor", swap_donor=ordered),
        "timing": make_output("flat", cmd_ok_count=110),
        "shuffled": make_output("flat", cmd_ok_count=110),
        "text": make_output("flat", cmd_ok_count=110),
        "text_late16": make_output("flat", cmd_ok_count=110),
        "text_timing": make_output("flat", cmd_ok_count=110),
        "text_shuffled": make_output("flat", cmd_ok_count=110),
    }
    counts = np.full(n_clips, 8, dtype=np.int64)
    levels = np.linspace(0.1, 0.5, n_clips, dtype=np.float32)

    graded = host.score_predictions(panel, decode_fn, outputs, counts, levels, plan, draws=200)
    conds = graded["gates"]["late16"]["conditions"]
    assert len(conds) == 14
    assert graded["gates"]["late16"]["all_pass"] is True
    assert graded["effects"]["late16_vs_timing"]["primary"]["exact_sign"]["both"]["draws"] == 2**18

    outputs_cmd_fail = dict(outputs)
    outputs_cmd_fail["late16"] = make_output("perfect", cmd_ok_count=98)
    graded_cmd_fail = host.score_predictions(panel, decode_fn, outputs_cmd_fail, counts, levels, plan, draws=200)
    assert graded_cmd_fail["gates"]["late16"]["conditions"]["command_minimum"] is False
    assert graded_cmd_fail["gates"]["late16"]["conditions"]["command_vs_text"] is False
    assert graded_cmd_fail["gates"]["late16"]["all_pass"] is False

    outputs_timing_tie = dict(outputs)
    outputs_timing_tie["timing"] = make_output("perfect", cmd_ok_count=110)
    graded_timing_tie = host.score_predictions(panel, decode_fn, outputs_timing_tie, counts, levels, plan, draws=200)
    assert graded_timing_tie["gates"]["late16"]["conditions"]["beats_timing_both"] is False
    assert graded_timing_tie["gates"]["late16"]["all_pass"] is False


def test_preview_and_launch_account_mac_single_attempt_and_cleanup(monkeypatch):
    plan = make_tiny_plan()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        plan_path = root / "reply_lora_late16_cmd_plan.json"
        host.write_json(plan_path, plan)
        pack_dir = root / "packs"
        pack_dir.mkdir()
        make_prepared_packs(pack_dir, plan_path, plan)

        report = host.preview(pack_dir=pack_dir, plan_path=plan_path, account="mac")
        assert report["study"] == "reply_lora_late16_cmd"
        assert report["account"] == "mac"
        assert report["session_template"] == "replylora114-<job8>"
        assert report["shapes"]["train"]["all_pairs"] == [6, 2]
        assert report["shapes"]["train_command"]["prompt"][0] == 6
        assert report["shapes"]["fixed_swap_late16"]["slots"] == [4, 3, 12]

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

        def fake_ready(account="auto"):
            seen["ready_account"] = account
            return 1

        def fake_cleanup(session, account=None):
            seen["cleaned"] = (session, account)
            return True

        monkeypatch.setattr(host, "pool_ready_accounts", fake_ready)
        monkeypatch.setattr(host, "active_sessions", lambda: "")
        monkeypatch.setattr(host.subprocess, "Popen", FakeProc)
        monkeypatch.setattr(host, "cleanup_session", fake_cleanup)
        monkeypatch.setattr(host, "verify_download", lambda target, job: seen.setdefault("verified", job))

        jobs_dir = root / "jobs"
        attempt_path = root / "attempt.json"
        release_path = root / "release.json"
        result_path = root / "result.json"
        sig = host.launch(
            pack_dir=pack_dir,
            plan_path=plan_path,
            jobs_dir=jobs_dir,
            attempt_path=attempt_path,
            release_path=release_path,
            result_path=result_path,
            account="mac",
        )
        cmd = seen["cmd"]
        session = f"replylora114-{sig['job'][:8]}"
        assert seen["ready_account"] == "mac"
        assert cmd[:8] == ["colab-pool", "run", "--account", "mac", "--gpu", "T4", "--session", session]
        assert "--download-on-fail" in cmd
        assert seen["cleaned"] == (session, "mac")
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
                account="mac",
            )
