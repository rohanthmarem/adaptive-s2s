import tempfile
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from scripts import v6_reply_lora_late16_cmd_v2 as host
from scripts import v6_reply_lora_late16_cmd_v2_gpu as worker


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


def right_pad(sequences, pad_id, max_len):
    width = max(len(seq) for seq in sequences)
    assert 0 < width <= max_len
    out = np.full((len(sequences), width), pad_id, dtype=np.int32)
    for idx, seq in enumerate(sequences):
        out[idx, : len(seq)] = seq
    return out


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
    plan["command_replay"].update(every_steps=2, batch_size=2, loss_weight=0.25)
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


def make_train_command_arrays(train_counts, plan):
    start_id, audio_id, end_id = plan["model"]["audio_start_pad_end"]
    pad_id = plan["model"]["pad"]
    stop_id = plan["model"]["stops"][0]
    words = plan["command_replay"]["words"]
    n_clips = len(train_counts)
    prompts = []
    targets = []
    word_indices = []
    for idx, count in enumerate(train_counts):
        w_idx = idx % len(words)
        w_tok = 30 + w_idx
        script_tok = 5 + (idx % 4)
        prompts.append([3, w_tok, start_id, *([audio_id] * int(count)), end_id, script_tok])
        targets.append([w_tok, stop_id])
        word_indices.append(w_idx)
    return {
        "clip_index": np.arange(n_clips, dtype=np.int64),
        "word_index": np.asarray(word_indices, dtype=np.int64),
        "prompt": right_pad(prompts, pad_id, plan["training"]["max_prompt"]),
        "target": right_pad(targets, pad_id, plan["training"]["max_reply"]),
    }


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
    text = right_pad(text_rows, pad, 64)
    audio = right_pad(audio_rows, pad, 64)
    if not held:
        targets = right_pad([[10 + i, stop_id] for i in range(n_clips)], pad, 16)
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
        rule_text = right_pad(rule_text_rows, pad, 64).reshape(n_clips, 2, -1)
        rule_audio = right_pad(rule_audio_rows, pad, 64).reshape(n_clips, 2, -1)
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


def make_source_p114_packs(src_dir, plan, seed_offset=0):
    lang_t, l16_t, valid_t = make_split_arrays(
        6, [(0, 1), (0, 2), (3, 4), (3, 5)], [(1, 2), (4, 5)], 3, plan, held=False, seed=71 + seed_offset
    )
    lang_v, l16_v, valid_v = make_split_arrays(
        3, [(0, 1), (0, 2)], [(1, 2)], 3, plan, held=False, seed=72 + seed_offset
    )
    lang_e, l16_e, valid_e = make_split_arrays(
        3, [], [], 3, plan, held=True, seed=73 + seed_offset
    )
    swap_l16 = make_fixed_swap(l16_e, valid_e, lang_e, [(0, 1), (0, 2)], tag="P113")
    cmd_arrays = make_train_command_arrays(valid_t.sum(axis=1), plan)
    files = {
        "train_language.npz": host.save_npz_atomic(src_dir / "train_language.npz", lang_t),
        "val_language.npz": host.save_npz_atomic(src_dir / "val_language.npz", lang_v),
        "test_language.npz": host.save_npz_atomic(src_dir / "test_language.npz", lang_e),
        "train_late16.npz": host.save_npz_atomic(src_dir / "train_late16.npz", {"slots": l16_t, "valid": valid_t}),
        "val_late16.npz": host.save_npz_atomic(src_dir / "val_late16.npz", {"slots": l16_v, "valid": valid_v}),
        "test_late16.npz": host.save_npz_atomic(src_dir / "test_late16.npz", {"slots": l16_e, "valid": valid_e}),
        "fixed_swap_late16.npz": host.save_npz_atomic(src_dir / "fixed_swap_late16.npz", swap_l16),
        "train_command.npz": host.save_npz_atomic(src_dir / "train_command.npz", cmd_arrays),
    }
    host.write_json(
        src_dir / "manifest.json",
        {
            "study": "reply_lora_late16_cmd",
            "command_replay_words": plan["command_replay"]["words"],
            "command_control_words": plan["command_control"]["words"],
            "files": files,
        },
    )
    return files


def make_prepared_packs(pack_dir, plan_path, plan):
    src_dir = pack_dir.parent / "p114_src"
    src_dir.mkdir(parents=True, exist_ok=True)
    make_source_p114_packs(src_dir, plan)
    panels = {
        "train": {"clips": [{"script_text": f"train_{i}"} for i in range(6)]},
        "val": {"clips": [{"script_text": f"val_{i}"} for i in range(3)]},
        "test": {"clips": [{"script_text": f"test_{i}"} for i in range(3)], "pairs": [(0, 1), (0, 2)]},
    }
    return host.prepare(source_pack_dir=src_dir, pack_dir=pack_dir, plan_path=plan_path, panels=panels)


def test_disjoint_trigger_words_and_plan_contract():
    plan = host.load_plan()
    assert plan["id"] == "P115"
    assert plan["study"] == "reply_lora_late16_cmd_v2"
    assert plan["scope"] == "symmetric_command_safe_late16_rank4_lora_full_lr_half_epoch_selection"
    assert plan["source_packs"] == "out/encoder_v6/reply_lora_late16_cmd/packs"
    assert plan["lora"]["lr"] == 5e-5
    assert plan["lora"]["weight_decay"] == 0.01
    assert plan["lora"]["seed"] == 25105
    assert plan["training"]["epochs"] == 2
    assert plan["training"]["eval_per_epoch"] == 2
    assert plan["training"]["checkpoints"] == [0.5, 1.0, 1.5, 2.0]
    assert plan["training"]["lora_lr"] == 5e-5
    assert plan["training"]["bridge_lr"] == 4e-4
    assert plan["training"]["weight_decay"] == 0.01
    assert plan["training"]["lr_schedule"] == "cosine_with_warmup_floor"
    assert plan["training"]["warmup_ratio"] == 0.1
    assert plan["training"]["min_lr_ratio"] == 0.2
    assert plan["training"]["seed"] == 25105
    assert plan["training"]["deterministic"] is True
    assert plan["training"]["cublas_workspace_config"] == ":4096:8"
    assert plan["training"]["clock_drop_prob"] == 0.0
    assert plan["training"]["clock_drop_arms"] == []
    assert plan["command_replay"]["every_steps"] == 4
    assert plan["command_replay"]["batch_size"] == 4
    assert plan["command_replay"]["loss_weight"] == 0.25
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
    assert plan["runtime"]["session_prefix"] == "replylora115"
    worker.assert_disjoint_command_words(plan["command_replay"]["words"], plan["command_control"]["words"])
    with pytest.raises(ValueError, match="overlap"):
        worker.assert_disjoint_command_words(["cedar", "Amber"], ["amber", "cobalt"])
    with pytest.raises(ValueError, match="overlap"):
        worker.assert_disjoint_command_words(["cedar", "cobalt"], ["amber", "cobalt"])
    with pytest.raises(ValueError, match="unique"):
        worker.assert_disjoint_command_words(["cedar", "CEDAR"], ["amber", "cobalt"])


def test_lr_multiplier_cosine_floor_never_zero():
    assert worker.lr_multiplier(0, 100, 0.1, 0.2) == pytest.approx(0.1)
    assert worker.lr_multiplier(9, 100, 0.1, 0.2) == pytest.approx(1.0)
    assert worker.lr_multiplier(10, 100, 0.1, 0.2) == pytest.approx(1.0)
    assert worker.lr_multiplier(55, 100, 0.1, 0.2) == pytest.approx(0.6)
    assert worker.lr_multiplier(99, 100, 0.1, 0.2) > 0.2
    assert worker.lr_multiplier(100, 100, 0.1, 0.2) == pytest.approx(0.2)
    assert worker.lr_multiplier(120, 100, 0.1, 0.2) == pytest.approx(0.2)
    for step in range(10, 101):
        val = worker.lr_multiplier(step, 100, 0.1, 0.2)
        assert 0.2 <= val <= 1.0
    with pytest.raises(ValueError, match="LR schedule"):
        worker.lr_multiplier(0, 100, 0.1, -0.1)
    with pytest.raises(ValueError, match="LR schedule"):
        worker.lr_multiplier(0, 100, 0.1, 1.5)


def test_prepare_reuses_all_eight_p114_packs_and_verifies_alignment():
    plan = make_tiny_plan()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        plan_path = root / "plan.json"
        host.write_json(plan_path, plan)
        src_dir = root / "p114_packs"
        dst_dir = root / "p115_packs"
        src_dir.mkdir()
        src_files = make_source_p114_packs(src_dir, plan, seed_offset=5)
        panels = {
            "train": {"clips": [{"script_text": f"train_sentence_{i}"} for i in range(6)]},
            "val": {"clips": [{"script_text": f"val_sentence_{i}"} for i in range(3)]},
            "test": {"clips": [{"script_text": f"test_sentence_{i}"} for i in range(3)], "pairs": [(0, 1), (0, 2)]},
        }
        manifest = host.prepare(
            source_pack_dir=src_dir,
            pack_dir=dst_dir,
            plan_path=plan_path,
            panels=panels,
        )
        assert manifest["study"] == "reply_lora_late16_cmd_v2"
        assert len(manifest["files"]) == 8
        assert set(manifest["files"]) == set(worker.PACKS) == set(host.REUSED_PACKS)
        for name in host.REUSED_PACKS:
            assert manifest["files"][name]["sha"] == src_files[name]["sha"]
            assert (dst_dir / name).is_file()

        bad_manifest = host.json.loads((src_dir / "manifest.json").read_bytes())
        bad_manifest["files"]["train_command.npz"]["sha"] = "0" * 64
        host.write_json(src_dir / "manifest.json", bad_manifest)
        with pytest.raises(ValueError, match="digest mismatch"):
            host.prepare(
                source_pack_dir=src_dir,
                pack_dir=root / "p115_bad_sha",
                plan_path=plan_path,
                panels=panels,
            )


def test_symmetric_joint_inject_across_all_arms():
    plan = make_tiny_plan()
    lm = TinyLM(vocab_size=64, width=16, n_full=1, seed=23)
    lang_t, l16_t, valid_t = make_split_arrays(
        6, [(0, 1), (0, 2), (3, 4), (3, 5)], [(1, 2), (4, 5)], 3, plan, held=False, seed=24
    )
    train_data = {k: torch.from_numpy(v).long() for k, v in lang_t.items()} | {
        "late16": torch.from_numpy(l16_t),
        "late16_valid": torch.from_numpy(valid_t),
    }
    ids = train_data["audio"][:2]
    embeds = lm.get_input_embeddings()(ids)
    for arm in worker.FITTED_ARMS:
        joint, opt = worker.prepare_joint(lm, train_data, plan, arm)
        assert opt.param_groups[0]["lr"] == plan["training"]["bridge_lr"]
        assert opt.param_groups[1]["lr"] == plan["training"]["lora_lr"]
        assert opt.param_groups[0]["weight_decay"] == plan["training"]["weight_decay"]
        assert opt.param_groups[1]["weight_decay"] == plan["training"]["weight_decay"]
        slots = worker.arm_slots(train_data, arm)[:2]
        joint.train()
        out_train = joint.inject(ids, embeds, slots, zero=False)
        ref_train = joint.bridge.inject(ids, embeds, slots, zero=False)
        assert torch.equal(out_train, ref_train)
        joint.eval()
        out_eval = joint.inject(ids, embeds, slots, zero=False)
        ref_eval = joint.bridge.inject(ids, embeds, slots, zero=False)
        assert torch.equal(out_eval, ref_eval)
        assert torch.equal(out_train, out_eval)

    bad_plan = deepcopy(plan)
    bad_plan["training"]["clock_drop_prob"] = 0.25
    with pytest.raises(ValueError, match="symmetric"):
        worker.prepare_joint(lm, train_data, bad_plan, "late16")

    bad_plan_arms = deepcopy(plan)
    bad_plan_arms["training"]["clock_drop_arms"] = ["late16"]
    with pytest.raises(ValueError, match="symmetric"):
        worker.prepare_joint(lm, train_data, bad_plan_arms, "late16")


def test_half_epoch_checkpoints_best_restore_and_lr_floor_in_fit():
    assert worker.checkpoint_schedule(53, 1, 2) == {26: 0.5, 53: 1.0}
    assert worker.checkpoint_schedule(53, 2, 2) == {26: 1.5, 53: 2.0}
    assert worker.checkpoint_schedule(3, 1, 2) == {1: 0.5, 3: 1.0}

    plan = make_tiny_plan()
    lm = TinyLM(vocab_size=64, width=16, n_full=1, seed=31)
    lang_t, l16_t, valid_t = make_split_arrays(
        6, [(0, 1), (0, 2), (3, 4), (3, 5)], [(1, 2), (4, 5)], 3, plan, held=False, seed=32
    )
    lang_v, l16_v, valid_v = make_split_arrays(
        3, [(0, 1), (0, 2)], [(1, 2)], 3, plan, held=False, seed=33
    )
    cmd_arr = make_train_command_arrays(valid_t.sum(axis=1), plan)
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
        assert stats_a["clock_drop_prob"] == 0.0
        assert stats_a["min_lr_ratio"] == 0.2
        assert min(stats_a["lr_bridge"]) == pytest.approx(plan["training"]["bridge_lr"] * 0.2)
        assert min(stats_a["lr_lora"]) == pytest.approx(plan["training"]["lora_lr"] * 0.2)
        assert any(v is not None and v > 0 for v in stats_a["command_training"])
        assert stats_a["replay_error"] <= 0.005
        assert ckpt_a.is_file()
        np.testing.assert_allclose(val_trace_a, val_trace_b, atol=1e-6, rtol=0.0)
        assert stats_a["validation"] == pytest.approx(stats_b["validation"], abs=1e-6)


def test_command_replay_loss_weight_and_arm_features():
    plan = make_tiny_plan()
    assert plan["command_replay"]["loss_weight"] == 0.25
    lm = TinyLM(vocab_size=64, width=16, n_full=1, seed=41)
    lang_t, l16_t, valid_t = make_split_arrays(
        6, [(0, 1), (0, 2), (3, 4), (3, 5)], [(1, 2), (4, 5)], 3, plan, held=False, seed=42
    )
    cmd_arr = make_train_command_arrays(valid_t.sum(axis=1), plan)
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
    joint_no_cmd, opt_no_cmd = worker.prepare_joint(lm, train_data, plan, "late16")
    joint_w025, opt_w025 = worker.prepare_joint(lm, train_data, plan, "late16")
    plan_w050 = deepcopy(plan)
    plan_w050["command_replay"]["loss_weight"] = 0.5
    joint_w050, opt_w050 = worker.prepare_joint(lm, train_data, plan_w050, "late16")

    with joint_no_cmd.adapters.connected(lm):
        _, c_none = worker.train_step(lm, joint_no_cmd, train_data, indices, swap, "late16", plan, opt_no_cmd)
    with joint_w025.adapters.connected(lm):
        _, c_025 = worker.train_step(
            lm,
            joint_w025,
            train_data,
            indices,
            swap,
            "late16",
            plan,
            opt_w025,
            cmd_inputs=(p_late[:2], t_late[:2], s_late[:2]),
        )
    with joint_w050.adapters.connected(lm):
        _, c_050 = worker.train_step(
            lm,
            joint_w050,
            train_data,
            indices,
            swap,
            "late16",
            plan_w050,
            opt_w050,
            cmd_inputs=(p_late[:2], t_late[:2], s_late[:2]),
        )
    assert c_none is None
    assert c_025 is not None and c_025 > 0.0
    assert c_025 == pytest.approx(c_050, abs=1e-6)
    assert any(not torch.equal(a, b) for a, b in zip(joint_no_cmd.parameters(), joint_w025.parameters(), strict=True))
    assert any(not torch.equal(a, b) for a, b in zip(joint_w025.parameters(), joint_w050.parameters(), strict=True))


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
    cmd_arr = make_train_command_arrays(valid_t.sum(axis=1), plan)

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
            assert result["arms"][arm]["clock_drop_prob"] == 0.0
            assert result["arms"][arm]["min_lr_ratio"] == 0.2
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
        plan_path = root / "reply_lora_late16_cmd_v2_plan.json"
        host.write_json(plan_path, plan)
        pack_dir = root / "packs"
        pack_dir.mkdir()
        make_prepared_packs(pack_dir, plan_path, plan)

        report = host.preview(pack_dir=pack_dir, plan_path=plan_path, account="mac")
        assert report["study"] == "reply_lora_late16_cmd_v2"
        assert report["account"] == "mac"
        assert report["session_template"] == "replylora115-<job8>"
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
        session = f"replylora115-{sig['job'][:8]}"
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
