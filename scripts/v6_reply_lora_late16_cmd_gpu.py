import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from inkling_duplex.acoustic_generation import greedy_tokens, sequence_log_probabilities
from inkling_duplex.qwen_audio_bridge import inject_soft_audio_embeddings
from inkling_duplex.reply_lora import ReplyAdapters
from inkling_duplex.timed_bridge import TimedBridge, validate_mask
from inkling_duplex.utterance_bridge import SlotConfig

if __package__:
    from scripts import v6_reply_reduction as audit
else:
    import v6_reply_reduction as audit

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

STUDY = "reply_lora_late16_cmd"
FITTED_ARMS = ("late16", "timing", "shuffled")
EVALUATED_ARMS = (
    "late16",
    "fixed_swap_late16",
    "timing",
    "shuffled",
    "text",
    "text_late16",
    "text_timing",
    "text_shuffled",
)
ARM_SPECS = {
    "late16": ("late16", "paired"),
    "timing": ("late16", "timing"),
    "shuffled": ("late16", "randomized"),
}
PACKS = {
    "train_language.npz": {"text", "audio", "target", "pairs", "expressive_pairs", "all_pairs"},
    "val_language.npz": {"text", "audio", "target", "pairs", "expressive_pairs", "all_pairs"},
    "test_language.npz": {"text", "audio", "candidates", "rule_text", "rule_audio"},
    "train_late16.npz": {"slots", "valid"},
    "val_late16.npz": {"slots", "valid"},
    "test_late16.npz": {"slots", "valid"},
    "fixed_swap_late16.npz": {"slots", "valid", "audio", "candidates"},
    "train_command.npz": {"clip_index", "word_index", "prompt", "target"},
}
CODE_FILES = {
    "v6_reply_lora_late16_cmd_gpu.py",
    "plan.json",
    "v6_reply_reduction.py",
    "adaptive_s2s/audio_hnet.py",
    "inkling_duplex/qwen_audio_bridge.py",
    "inkling_duplex/acoustic_generation.py",
    "inkling_duplex/utterance_bridge.py",
    "inkling_duplex/timed_bridge.py",
    "inkling_duplex/reply_lora.py",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def configure_determinism(seed, cublas_config=":4096:8"):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = cublas_config
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    np.random.seed(int(seed))


def assert_disjoint_command_words(train_words, test_words):
    require(bool(train_words) and bool(test_words), "Command word lists must be nonempty")
    train_norm = [str(w).strip().casefold() for w in train_words]
    test_norm = [str(w).strip().casefold() for w in test_words]
    require(
        all(train_norm)
        and all(test_norm)
        and len(set(train_norm)) == len(train_norm)
        and len(set(test_norm)) == len(test_norm),
        "Command words must be nonempty and unique within each split",
    )
    overlap = sorted(set(train_norm).intersection(test_norm))
    require(not overlap, f"Train and test command trigger words overlap: {overlap}")


def normalize_command(value, punctuation=".!?,;:"):
    return value.strip().rstrip(punctuation).casefold()


def decode_sequences(decode_fn, tokens, lengths, stops):
    stop_set = {int(s) for s in stops}
    texts, stopped = [], []
    for row, n in zip(tokens, lengths, strict=True):
        count = int(n)
        hit = int(row[count - 1]) in stop_set
        ids = row[: count - int(hit)].tolist()
        texts.append(decode_fn(ids))
        stopped.append(hit)
    return texts, stopped


def score_commands(decode_fn, rule_tokens, rule_lengths, words, stops, punctuation=".!?,;:"):
    require(
        rule_tokens.ndim == 3
        and rule_lengths.ndim == 2
        and rule_tokens.shape[:2] == rule_lengths.shape
        and rule_tokens.shape[1] == len(words),
        "Invalid command token array shapes",
    )
    correct = []
    samples = {}
    for j, word in enumerate(words):
        texts, stopped = decode_sequences(decode_fn, rule_tokens[:, j], rule_lengths[:, j], stops)
        target = word.casefold()
        flags = [
            bool(hit) and normalize_command(text, punctuation) == target
            for text, hit in zip(texts, stopped, strict=True)
        ]
        correct.append(flags)
        samples[word] = [
            {"raw": texts[i], "normalized": normalize_command(texts[i], punctuation), "stopped": stopped[i], "ok": flags[i]}
            for i in range(min(3, len(texts)))
        ]
    both = np.all(correct, axis=0)
    return {
        "clips": len(both),
        "both": int(both.sum()),
        "both_rate": float(both.mean()) if len(both) else 0.0,
        "per_rule": [int(sum(row)) for row in correct],
        "samples": samples,
    }


def apply_clock_dropout(slots, arm, prob, generator=None, group_size=1):
    require(slots.ndim == 3 and slots.size(-1) == 12, "Expected [B,T,12] slot tensor")
    require(
        0.0 <= prob <= 1.0 and group_size >= 1 and len(slots) % group_size == 0,
        "Invalid clock dropout parameters",
    )
    if arm != "late16" or prob <= 0.0:
        return slots
    n_groups = len(slots) // group_size
    mask = (torch.rand(n_groups, generator=generator) < prob).repeat_interleave(group_size)
    if not mask.any():
        return slots
    out = slots.clone()
    out[mask.to(out.device), :, 8:12] = 0.0
    return out


class Joint(nn.Module):
    def __init__(self, bridge, model, options, arm="", clock_drop_prob=0.0, clock_drop_seed=0):
        super().__init__()
        self.bridge = bridge
        self.adapters = ReplyAdapters(model, options)
        self.arm = arm
        self.clock_drop_prob = float(clock_drop_prob)
        self.clock_drop_generator = torch.Generator().manual_seed(int(clock_drop_seed))
        self._drop_group_size = 1

    def inject(self, ids, embeddings, slots, zero=False):
        if not self.training or self.clock_drop_prob <= 0.0 or self.arm != "late16" or zero:
            return self.bridge.inject(ids, embeddings, slots, zero)
        valid = validate_mask(slots)
        normed = (slots - self.bridge.center) / self.bridge.scale
        normed = apply_clock_dropout(
            normed,
            self.arm,
            self.clock_drop_prob,
            generator=self.clock_drop_generator,
            group_size=self._drop_group_size,
        )
        hidden = self.bridge.first(normed[valid].unsqueeze(1))
        projected = self.bridge.project(hidden)
        padded = projected.new_zeros((*valid.shape, self.bridge.cfg.embedding))
        padded[valid] = projected[:, 0]
        return inject_soft_audio_embeddings(
            ids, embeddings, padded, valid, audio_pad_id=self.bridge.cfg.pad
        )

    def export(self):
        return {"bridge": self.bridge.export(), "adapters": self.adapters.export()}

    @classmethod
    def restore(cls, model, options, path):
        state = torch.load(path, weights_only=True, map_location="cpu")
        device = model.get_input_embeddings().weight.device
        bridge = TimedBridge.restore(state["bridge"]).to(device)
        joint = cls(bridge, model, options)
        joint.adapters.load_export(state["adapters"])
        return joint.eval()


def verify_files(root, signature):
    require(
        signature.get("study") == STUDY
        and set(signature["files"]) == CODE_FILES | set(PACKS)
        and signature.get("trainer") == signature["files"]["v6_reply_lora_late16_cmd_gpu.py"],
        "Unexpected P114 worker inventory",
    )
    for name, expected in signature["files"].items():
        path = root / name
        require(
            path.resolve() == root.resolve() / name and path.is_file() and digest(path) == expected,
            f"Changed worker input: {name}",
        )
    plan = json.loads((root / "plan.json").read_bytes())
    assert_disjoint_command_words(plan["command_replay"]["words"], plan["command_control"]["words"])
    return plan


def load_npz(path):
    fields = PACKS[path.name]
    with np.load(path, allow_pickle=False) as raw:
        require(set(raw.files) == fields, f"Unexpected fields in {path.name}")
        out = {}
        for key in raw.files:
            arr = raw[key]
            require(arr.size > 0 and np.isfinite(arr).all(), f"Invalid values in {path.name}:{key}")
            tensor = torch.from_numpy(arr)
            if key == "slots":
                require(arr.dtype == np.float32, f"Expected float32 slots in {path.name}")
                out[key] = tensor
            elif key == "valid":
                require(arr.dtype == np.bool_, f"Expected bool valid in {path.name}")
                out[key] = tensor
            else:
                require(arr.dtype in (np.int32, np.int64), f"Expected integer tokens in {path.name}:{key}")
                out[key] = tensor.long()
    return out


def check_right_padded(tokens, pad, ndim):
    used = tokens != pad
    require(
        tokens.ndim == ndim
        and tokens.dtype == torch.long
        and (tokens >= 0).all()
        and used[..., 0].all()
        and not (used[..., 1:] & ~used[..., :-1]).any(),
        "Expected nonempty right-padded token tensor",
    )
    return used.sum(-1)


def check_audio_prompt(ids, counts, pad, audio_ids):
    start_id, audio_id, end_id = audio_ids
    check_right_padded(ids, pad, 2)
    if counts is None:
        require(
            not any((ids == tag).any() for tag in audio_ids),
            "Unexpected audio marker in text-only prompt",
        )
        return
    require(torch.equal((ids == audio_id).sum(1), counts), "Audio pad count differs from valid slot count")
    require(((ids == start_id).sum(1) == 1).all() and ((ids == end_id).sum(1) == 1).all(), "Invalid audio delimiters")


def validate_pairs(data, cohort_spec):
    n_clips = cohort_spec["clips"]
    primary = data["pairs"]
    expr = data["expressive_pairs"]
    combined = data["all_pairs"]
    require(
        primary.shape == (cohort_spec["primary_pairs"], 2)
        and expr.shape == (cohort_spec["expressive_pairs"], 2)
        and combined.shape == (cohort_spec["total_pairs"], 2)
        and torch.equal(combined, torch.cat([primary, expr], dim=0)),
        "Pair counts or concatenation mismatch",
    )
    require(
        (combined >= 0).all()
        and (combined < n_clips).all()
        and (combined[:, 0] != combined[:, 1]).all()
        and primary.unique().numel() == n_clips
        and combined.unique().numel() == n_clips,
        "Invalid pair indices or clip coverage",
    )
    unordered = {(min(int(a), int(b)), max(int(a), int(b))) for a, b in combined.tolist()}
    require(len(unordered) == len(combined), "Duplicate unordered pairs detected")
    first, second = combined[:, 0], combined[:, 1]
    require(
        torch.equal(data["text"][first], data["text"][second])
        and (data["target"][first] != data["target"][second]).any(1).all(),
        "Each pair must share text and have distinct target replies",
    )


def validate_split(data, split, plan):
    model_cfg = plan["model"]
    pad = model_cfg["pad"]
    audio_ids = tuple(model_cfg["audio_start_pad_end"])
    width = plan["bridge"]["input_width"]
    cohort_spec = plan["cohort"]["test" if split.startswith("fixed_swap_") else split]
    n_rows = cohort_spec["primary_pairs"] * 2 if split.startswith("fixed_swap_") else cohort_spec["clips"]
    if split.startswith("fixed_swap_"):
        slots = data["slots"]
        valid = data["valid"]
        require(
            len(slots) == len(valid) == len(data["audio"]) == len(data["candidates"]) == n_rows
            and slots.ndim == 3
            and slots.size(-1) == width
            and torch.equal(validate_mask(slots), valid),
            "Invalid fixed_swap tensor geometry",
        )
        check_audio_prompt(data["audio"], valid.sum(1), pad, audio_ids)
        check_right_padded(data["candidates"], pad, 3)
        require(data["candidates"].size(1) == len(plan["labels"]), "Incomplete fixed_swap candidates")
        return
    slots = data["late16"]
    valid = data["late16_valid"]
    require(
        len(slots) == len(valid) == n_rows
        and slots.ndim == 3
        and slots.size(-1) == width
        and torch.equal(validate_mask(slots), valid),
        "Invalid late16 slot tensor",
    )
    counts = valid.sum(1)
    check_audio_prompt(data["text"], None, pad, audio_ids)
    check_audio_prompt(data["audio"], counts, pad, audio_ids)
    if split in ("train", "val"):
        check_right_padded(data["target"], pad, 2)
        validate_pairs(data, cohort_spec)
    else:
        check_right_padded(data["candidates"], pad, 3)
        require(data["candidates"].size(1) == len(plan["labels"]), "Incomplete held candidates")
        n_words = len(plan["command_control"]["words"])
        for kind in ("text", "audio"):
            rules = data["rule_" + kind]
            require(
                rules.ndim == 3
                and rules.size(0) == n_rows
                and rules.size(1) == n_words
                and (rules[:, 0] != rules[:, 1]).any(1).all(),
                f"Invalid rule_{kind} command prompts",
            )
            check_audio_prompt(
                rules.reshape(n_rows * n_words, -1),
                counts.repeat_interleave(n_words) if kind == "audio" else None,
                pad,
                audio_ids,
            )


def validate_command_pack(cmd_data, train_data, plan):
    assert_disjoint_command_words(plan["command_replay"]["words"], plan["command_control"]["words"])
    model_cfg = plan["model"]
    pad = model_cfg["pad"]
    stop_id = model_cfg["stops"][0]
    audio_ids = tuple(model_cfg["audio_start_pad_end"])
    n_clips = plan["cohort"]["train"]["clips"]
    n_words = len(plan["command_replay"]["words"])
    clip_index = cmd_data["clip_index"]
    word_index = cmd_data["word_index"]
    prompt = cmd_data["prompt"]
    target = cmd_data["target"]
    require(
        clip_index.ndim == 1
        and word_index.ndim == 1
        and len(clip_index) == len(word_index) == len(prompt) == len(target) > 0
        and (clip_index >= 0).all()
        and (clip_index < n_clips).all()
        and (word_index >= 0).all()
        and (word_index < n_words).all(),
        "Invalid train_command indices or shapes",
    )
    train_counts = train_data["late16_valid"].sum(1)[clip_index]
    check_audio_prompt(prompt, train_counts, pad, audio_ids)
    target_lens = check_right_padded(target, pad, 2)
    require(
        (target_lens >= 2).all()
        and torch.equal(
            target[torch.arange(len(target)), target_lens - 1],
            torch.full((len(target),), stop_id, dtype=torch.long),
        ),
        "Every command replay target must end with EOS after at least one word token",
    )


def load_split(root, split, plan):
    if split.startswith("fixed_swap_"):
        data = load_npz(root / f"{split}.npz")
        validate_split(data, split, plan)
        return data
    lang = load_npz(root / f"{split}_language.npz")
    late16 = load_npz(root / f"{split}_late16.npz")
    data = lang | {
        "late16": late16["slots"],
        "late16_valid": late16["valid"],
    }
    validate_split(data, split, plan)
    return data


def load_all_data(root, plan):
    datasets = {
        split: load_split(root, split, plan)
        for split in ("train", "val", "test", "fixed_swap_late16")
    }
    cmd_data = load_npz(root / "train_command.npz")
    validate_command_pack(cmd_data, datasets["train"], plan)
    datasets["train_command"] = cmd_data
    return datasets


def arm_slots(data, arm):
    feature_key, mode = ARM_SPECS[arm]
    values = data[feature_key]
    if mode == "timing":
        values = values.clone()
        values[:, :, :-4] = 0.0
    return values


def resample_content_tensor(donor, size):
    n = len(donor)
    require(
        n > 0 and size > 0 and donor.ndim == 2 and torch.isfinite(donor).all(),
        "Missing donor or receiver slots",
    )
    i = torch.arange(size, device=donor.device, dtype=torch.float32)[:, None]
    j = torch.arange(n, device=donor.device, dtype=torch.float32)[None, :]
    overlap = torch.minimum((i + 1) * n, (j + 1) * size) - torch.maximum(i * n, j * size)
    weights = overlap.clamp_min(0.0) / float(n)
    return (weights @ donor.float()).to(dtype=donor.dtype)


def shuffled_clip_slots(slots, valid, clip_indices, donor_perm):
    n_clips = len(slots)
    out = slots[clip_indices].clone()
    for row, rec_idx in enumerate(clip_indices.tolist()):
        don_idx = int(donor_perm[rec_idx])
        if don_idx == rec_idx and n_clips > 1:
            don_idx = (don_idx + 1) % n_clips
        count = int(valid[rec_idx].sum())
        out[row, :count, :-4] = resample_content_tensor(slots[don_idx, valid[don_idx], :-4], count)
        out[row, count:] = 0.0
    return out


def command_examples(train, train_cmd, cmd_indices, arm, donor_perm=None):
    clip_idx = train_cmd["clip_index"][cmd_indices]
    prompts = train_cmd["prompt"][cmd_indices]
    targets = train_cmd["target"][cmd_indices]
    _, mode = ARM_SPECS[arm]
    if mode == "randomized":
        require(donor_perm is not None, "Shuffled command replay requires a donor permutation")
        slots = shuffled_clip_slots(train["late16"], train["late16_valid"], clip_idx, donor_perm)
    else:
        slots = arm_slots(train, arm)[clip_idx]
    return prompts, targets, slots


def exchange(count, epoch, seed):
    return torch.rand(count, generator=torch.Generator().manual_seed(303114 + seed + epoch)) < 0.5


def examples(data, indices, arm, swap):
    _, mode = ARM_SPECS[arm]
    rows = data["all_pairs"][indices]
    chosen = rows.flatten().repeat_interleave(2)
    gold = torch.where(swap[:, None], rows.flip(1), rows) if mode == "randomized" else rows
    targets = gold[:, [0, 1, 1, 0]].flatten()
    slots = arm_slots(data, arm)[chosen]
    return data["audio"][chosen], data["target"][targets], slots


def losses(scores, beta, nll_weight):
    require(
        scores.ndim == 1 and len(scores) > 0 and len(scores) % 4 == 0 and beta > 0 and nll_weight >= 0,
        "Expected positive beta and complete pair scores",
    )
    correct, foil = scores[::2], scores[1::2]
    return F.softplus(-beta * (correct - foil)) / beta - nll_weight * correct


def pair_both_accuracy(scores, margin=1e-6):
    correct, foil = scores[::2], scores[1::2]
    first = (correct[::2] - foil[::2]) > margin
    second = (correct[1::2] - foil[1::2]) > margin
    return float((first & second).float().mean())


def lr_multiplier(step, total_steps, warmup_ratio=0.1):
    require(total_steps > 0 and 0.0 <= warmup_ratio < 1.0, "Invalid LR schedule settings")
    warmup = max(1, round(total_steps * warmup_ratio)) if warmup_ratio > 0 else 0
    if warmup > 0 and step < warmup:
        return float(step + 1) / float(warmup)
    denom = max(1, total_steps - warmup)
    progress = min(1.0, max(0.0, float(step - warmup) / float(denom)))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def checkpoint_schedule(n_batches, epoch, eval_per_epoch=2):
    require(n_batches >= 1 and eval_per_epoch in (1, 2), "Invalid checkpoint schedule")
    if eval_per_epoch == 2 and n_batches >= 2:
        half = n_batches // 2
        return {half: epoch - 0.5, n_batches: float(epoch)}
    return {n_batches: float(epoch)}


def initialize_bridge(model, data, plan, arm):
    slots = arm_slots(data, arm)
    weights = model.get_input_embeddings().weight
    model_cfg = plan["model"]
    bridge_cfg = plan["bridge"]
    require(weights.shape[1] == model_cfg["embedding_dimension"], "Embedding dimension mismatch")
    rms = float(weights[: min(4096, weights.shape[0])].float().square().mean().sqrt())
    settings = SlotConfig(
        slots.size(-1),
        1,
        bridge_cfg["projector_hidden"],
        weights.shape[1],
        model_cfg["audio_start_pad_end"][1],
    )
    torch.manual_seed(plan["training"]["seed"])
    return TimedBridge.from_chunks(settings, slots, rms).to(weights.device)


def prepare_joint(model, data, plan, arm, clock_drop_prob=None):
    train_cfg = plan["training"]
    lora_cfg = plan["lora"]
    bridge = initialize_bridge(model, data, plan, arm)
    drop_arms = set(train_cfg.get("clock_drop_arms", ["late16"]))
    if clock_drop_prob is None:
        effective_drop = float(train_cfg["clock_drop_prob"]) if arm in drop_arms else 0.0
    else:
        effective_drop = float(clock_drop_prob) if arm in drop_arms else 0.0
    joint = Joint(
        bridge,
        model,
        lora_cfg,
        arm=arm,
        clock_drop_prob=effective_drop,
        clock_drop_seed=606114 + int(train_cfg["seed"]),
    )
    optimizer = torch.optim.AdamW(
        [
            {"params": joint.bridge.parameters(), "lr": train_cfg["bridge_lr"]},
            {"params": joint.adapters.parameters(), "lr": train_cfg["lora_lr"]},
        ],
        weight_decay=train_cfg["weight_decay"],
    )
    return joint, optimizer


def log_scores(model, bridge, inputs, plan):
    prompts, replies, slots = inputs
    return sequence_log_probabilities(
        model,
        prompts,
        replies,
        plan["model"]["pad"],
        bridge,
        slots,
        chunk=plan["training"]["vocab_chunk"],
    )


def train_step(model, joint, data, indices, swap, arm, plan, optimizer, scheduler=None, cmd_inputs=None):
    train_cfg = plan["training"]
    cmd_weight = float(plan["command_replay"]["loss_weight"])
    joint.train()
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    joint._drop_group_size = 2
    for part in indices.split(train_cfg["micro_pairs"]):
        inputs = examples(data, part, arm, swap[part])
        scores = log_scores(model, joint, inputs, plan)
        value = losses(scores, train_cfg["beta"], train_cfg["nll_weight"]).mean()
        weighted = value * (len(part) / len(indices))
        weighted.backward()
        total += float(weighted.detach())
    cmd_loss = None
    if cmd_inputs is not None and cmd_weight > 0.0:
        joint._drop_group_size = 1
        cmd_scores = log_scores(model, joint, cmd_inputs, plan)
        cmd_value = -cmd_scores.mean()
        (cmd_weight * cmd_value).backward()
        cmd_loss = float(cmd_value.detach())
    joint._drop_group_size = 1
    torch.nn.utils.clip_grad_norm_(joint.parameters(), train_cfg["clip_grad"], error_if_nonfinite=True)
    optimizer.step()
    if scheduler is not None:
        scheduler.step()
    return total, cmd_loss


@torch.no_grad()
def paired_predictions(model, joint, data, arm, plan, indices=None):
    if indices is None:
        indices = torch.arange(len(data["all_pairs"]))
    result = []
    joint.eval()
    for part in indices.split(plan["training"]["micro_pairs"]):
        inputs = examples(data, part, arm, torch.zeros_like(part, dtype=torch.bool))
        result.append(log_scores(model, joint, inputs, plan).cpu())
    return torch.cat(result)


def length_batches(prompts, pad, batch_size):
    lengths = (prompts != pad).sum(1)
    return [
        (rows, int(size))
        for size in lengths.unique(sorted=True)
        for rows in torch.where(lengths == size)[0].split(batch_size)
    ]


@torch.no_grad()
def generate_greedy(model, prompts, pad, stops, limit, batch_size, bridge=None, slots=None, zero=False):
    values = torch.empty((len(prompts), limit), dtype=torch.long)
    lengths = torch.empty(len(prompts), dtype=torch.long)
    for ids, size in length_batches(prompts, pad, batch_size):
        sub_slots = None if slots is None else slots[ids]
        tokens, used = greedy_tokens(
            model,
            prompts[ids, :size],
            pad,
            stops,
            limit,
            bridge,
            sub_slots,
            zero=zero,
        )
        values[ids] = tokens.cpu()
        lengths[ids] = used.cpu()
    return values, lengths


@torch.no_grad()
def evaluate_commands(model, prompts_3d, plan, bridge=None, slots=None):
    pad = plan["model"]["pad"]
    stops = tuple(plan["model"]["stops"])
    limit = plan["decoding"]["command_max_new_tokens"]
    batch_size = plan["decoding"]["batch"]
    n_clips, n_words, seq_len = prompts_3d.shape
    flat = prompts_3d.reshape(n_clips * n_words, seq_len)
    if bridge is None:
        _, first, inverse = np.unique(flat.numpy(), axis=0, return_index=True, return_inverse=True)
        order = torch.from_numpy(first)
        restore = torch.from_numpy(inverse.reshape(-1))
        gen, lens = generate_greedy(model, flat[order], pad, stops, limit, batch_size)
        gen, lens = gen[restore], lens[restore]
    else:
        rep_slots = slots.repeat_interleave(n_words, dim=0)
        gen, lens = generate_greedy(model, flat, pad, stops, limit, batch_size, bridge, rep_slots)
    return gen.reshape(n_clips, n_words, limit).numpy().astype(np.int64), lens.reshape(n_clips, n_words).numpy().astype(np.int64)


def preflight_command_check(model, decode_fn, test_data, plan):
    cmd_cfg = plan["command_control"]
    stops = tuple(plan["model"]["stops"])
    rule_tokens, rule_lengths = evaluate_commands(model, test_data["rule_text"], plan, bridge=None, slots=None)
    stats = score_commands(
        decode_fn,
        rule_tokens,
        rule_lengths,
        cmd_cfg["words"],
        stops,
        cmd_cfg["strip_punctuation"],
    )
    min_rate = float(cmd_cfg["preflight_text_min_rate"])
    stats["min_rate"] = min_rate
    stats["passed"] = stats["both_rate"] >= min_rate
    if not stats["passed"]:
        raise RuntimeError(
            f"Pre-flight frozen text-only command compliance failed: "
            f"{stats['both']}/{stats['clips']} ({stats['both_rate']:.4f}) < {min_rate:.2f}"
        )
    return stats, rule_tokens, rule_lengths


def smoke(model, train, plan):
    arm = "late16"
    train_cfg = plan["training"]
    joint, optimizer = prepare_joint(model, train, plan, arm, clock_drop_prob=0.0)
    n_pairs = min(train_cfg["wiring"]["pairs"], len(train["all_pairs"]))
    indices = torch.arange(n_pairs)
    swap = torch.zeros_like(indices, dtype=torch.bool)
    answers = examples(train, indices, arm, swap)[1]

    def outputs():
        return paired_predictions(model, joint, train, arm, plan, indices)

    def readout():
        return audit.trace(model.get_output_embeddings(), answers, plan["model"]["pad"], outputs)

    body = audit.model_hash(model)
    start_bridge = audit.hash_tensors(joint.bridge.state_dict().items())
    control = readout()
    with joint.adapters.connected(model):
        zero = audit.compare(control, readout(), "zero")
        start = float(losses(control.raw, train_cfg["beta"], train_cfg["nll_weight"]).mean())
        for _ in range(train_cfg["wiring"]["steps"]):
            train_step(model, joint, train, indices, swap, arm, plan, optimizer)
        end = float(losses(outputs(), train_cfg["beta"], train_cfg["nll_weight"]).mean())
        coverage = joint.adapters.coverage()
        require(
            all(coverage) and end < start and all(p.grad is None for p in model.parameters()),
            "Adapter or bridge wiring check failed",
        )
    joint.bridge.load_state_dict(initialize_bridge(model, train, plan, arm).state_dict())
    require(start_bridge == audit.hash_tensors(joint.bridge.state_dict().items()), "Bridge init drift")
    require(body == audit.model_hash(model), "Frozen backbone changed during wiring")
    disabled = audit.compare(control, readout(), "disabled")
    return {
        "initial": start,
        "final": end,
        "arm": arm,
        "pairs": int(n_pairs),
        "gradient_paths": len(coverage),
        "exact_disable": True,
        "body": body,
        "bridge": start_bridge,
        "legacy_exact": zero["legacy_exact"] and disabled["legacy_exact"],
        "checks": {"zero": zero, "disabled": disabled},
    }


def next_command_batch(cmd_order, cursor, batch_size):
    total = len(cmd_order)
    take = min(batch_size, total)
    end = cursor + take
    if end <= total:
        return cmd_order[cursor:end], end % total
    head = cmd_order[cursor:]
    tail = cmd_order[: end - total]
    return torch.cat([head, tail]), end - total


def fit_arm(model, train, val, train_cmd, arm, plan, checkpoint_path):
    train_cfg = plan["training"]
    lora_cfg = plan["lora"]
    cmd_cfg = plan["command_replay"]
    configure_determinism(train_cfg["seed"], train_cfg.get("cublas_workspace_config", ":4096:8"))
    joint, optimizer = prepare_joint(model, train, plan, arm)
    count = len(train["all_pairs"])
    n_val_primary = len(val["pairs"])
    steps_per_epoch = math.ceil(count / train_cfg["batch_pairs"])
    total_steps = steps_per_epoch * train_cfg["epochs"]
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: lr_multiplier(step, total_steps, train_cfg["warmup_ratio"]),
    )
    cmd_every = int(cmd_cfg["every_steps"])
    cmd_batch_size = int(cmd_cfg["batch_size"])
    eval_per_epoch = int(train_cfg.get("eval_per_epoch", 2))

    checkpoints, checkpoint_scores = [], []
    val_losses, val_primary_losses, val_expr_losses = [], [], []
    val_accs, val_primary_accs, val_expr_accs = [], [], []
    train_losses, cmd_losses, lr_bridge_log, lr_lora_log, swaps = [], [], [], [], []
    best = None
    best_state = None
    global_step = 0
    total_cmd_steps = 0
    started = time.perf_counter()

    with joint.adapters.connected(model):
        for epoch in range(1, train_cfg["epochs"] + 1):
            order = torch.randperm(count, generator=torch.Generator().manual_seed(train_cfg["seed"] + epoch))
            swap = exchange(count, epoch, train_cfg["seed"])
            swaps.append(int(swap.sum()) if ARM_SPECS[arm][1] == "randomized" else 0)
            cmd_order = torch.randperm(
                len(train_cmd["prompt"]),
                generator=torch.Generator().manual_seed(404114 + train_cfg["seed"] + epoch),
            )
            cmd_cursor = 0
            donor_perm = torch.randperm(
                len(train["late16"]),
                generator=torch.Generator().manual_seed(505114 + train_cfg["seed"] + epoch),
            )
            batches = list(order.split(train_cfg["batch_pairs"]))
            eval_points = checkpoint_schedule(len(batches), epoch, eval_per_epoch)
            interval_loss = 0.0
            interval_pairs = 0
            interval_cmd_loss = 0.0
            interval_cmd_count = 0

            for step_in_epoch, batch in enumerate(batches, start=1):
                global_step += 1
                cmd_inputs = None
                if cmd_every > 0 and global_step % cmd_every == 0:
                    cmd_idx, cmd_cursor = next_command_batch(cmd_order, cmd_cursor, cmd_batch_size)
                    cmd_inputs = command_examples(train, train_cmd, cmd_idx, arm, donor_perm)
                pair_loss, c_loss = train_step(
                    model,
                    joint,
                    train,
                    batch,
                    swap,
                    arm,
                    plan,
                    optimizer,
                    scheduler=scheduler,
                    cmd_inputs=cmd_inputs,
                )
                interval_loss += len(batch) * pair_loss
                interval_pairs += len(batch)
                if c_loss is not None:
                    interval_cmd_loss += c_loss
                    interval_cmd_count += 1
                    total_cmd_steps += 1

                if step_in_epoch in eval_points:
                    ckpt_epoch = eval_points[step_in_epoch]
                    require(all(joint.adapters.coverage()), f"Missing adapter gradient at checkpoint {ckpt_epoch}")
                    scores = paired_predictions(model, joint, val, arm, plan)
                    cost = float(losses(scores.double(), train_cfg["beta"], train_cfg["nll_weight"]).mean())
                    p_scores = scores[: n_val_primary * 4]
                    e_scores = scores[n_val_primary * 4 :]
                    p_cost = float(losses(p_scores.double(), train_cfg["beta"], train_cfg["nll_weight"]).mean())
                    e_cost = (
                        float(losses(e_scores.double(), train_cfg["beta"], train_cfg["nll_weight"]).mean())
                        if len(e_scores)
                        else 0.0
                    )
                    acc = pair_both_accuracy(scores, plan["decoding"]["margin"])
                    p_acc = pair_both_accuracy(p_scores, plan["decoding"]["margin"])
                    e_acc = pair_both_accuracy(e_scores, plan["decoding"]["margin"]) if len(e_scores) else 0.0
                    if best is None or cost < val_losses[best]:
                        best = len(val_losses)
                        best_state = joint.export()
                    checkpoints.append(ckpt_epoch)
                    checkpoint_scores.append(scores)
                    val_losses.append(cost)
                    val_primary_losses.append(p_cost)
                    val_expr_losses.append(e_cost)
                    val_accs.append(acc)
                    val_primary_accs.append(p_acc)
                    val_expr_accs.append(e_acc)
                    train_losses.append(interval_loss / max(1, interval_pairs))
                    cmd_losses.append(
                        interval_cmd_loss / interval_cmd_count if interval_cmd_count else None
                    )
                    lr_bridge_log.append(float(optimizer.param_groups[0]["lr"]))
                    lr_lora_log.append(float(optimizer.param_groups[1]["lr"]))
                    interval_loss = 0.0
                    interval_pairs = 0
                    interval_cmd_loss = 0.0
                    interval_cmd_count = 0
                    print(
                        arm,
                        ckpt_epoch,
                        round(train_losses[-1], 6),
                        round(cost, 6),
                        round(acc, 4),
                        checkpoints[best],
                        round(time.perf_counter() - started, 1),
                        flush=True,
                    )

    torch.save(best_state, checkpoint_path)
    stats = {
        "epoch": checkpoints[best],
        "best_checkpoint": checkpoints[best],
        "best_checkpoint_index": best,
        "checkpoints": checkpoints,
        "training": train_losses,
        "command_training": cmd_losses,
        "command_steps": total_cmd_steps,
        "validation": val_losses,
        "val_primary_loss": val_primary_losses,
        "val_expressive_loss": val_expr_losses,
        "val_both_acc": val_accs,
        "val_primary_both_acc": val_primary_accs,
        "val_expressive_both_acc": val_expr_accs,
        "lr_bridge": lr_bridge_log,
        "lr_lora": lr_lora_log,
        "clock_drop_prob": joint.clock_drop_prob,
        "swaps": swaps,
        "train_pairs": count,
        "val_pairs": len(val["all_pairs"]),
        "parameters": sum(p.numel() for p in joint.parameters()),
        "projection": joint.bridge.trainable,
        "targets": joint.adapters.names,
    }
    del optimizer, scheduler, joint, best_state
    restored = Joint.restore(model, lora_cfg, checkpoint_path)
    with restored.adapters.connected(model):
        replay = paired_predictions(model, restored, val, arm, plan)
    error = float((replay - checkpoint_scores[best]).abs().max())
    require(
        error <= 0.005
        and torch.equal(
            checkpoint_scores[best][::2] > checkpoint_scores[best][1::2],
            replay[::2] > replay[1::2],
        ),
        "Validation preferences changed on checkpoint restore",
    )
    return torch.stack(checkpoint_scores).numpy(), stats | {"replay_error": error}


@torch.no_grad()
def predict_condition(model, data, plan, bridge=None, slots=None, include_commands=True):
    pad = plan["model"]["pad"]
    stops = tuple(plan["model"]["stops"])
    limit = plan["decoding"]["max_new_tokens"]
    batch_size = plan["decoding"]["batch"]
    vocab_chunk = plan["training"]["vocab_chunk"]
    text_only = bridge is None
    prompts = data["text"] if text_only else data["audio"]
    if text_only:
        _, first, inverse = np.unique(prompts.numpy(), axis=0, return_index=True, return_inverse=True)
        order = torch.from_numpy(first)
        restore = inverse.reshape(-1)
    else:
        order = torch.arange(len(prompts))
        restore = np.arange(len(prompts))
    sub_prompts = prompts[order]
    sub_slots = None if slots is None else slots[order]
    generated, lengths = generate_greedy(
        model, sub_prompts, pad, stops, limit, batch_size, bridge, sub_slots
    )
    candidates = data["candidates"][order]
    logp = torch.zeros(candidates.shape[:2], dtype=torch.float32)
    row, col = torch.where(candidates[:, :, 0] != pad)
    for r, c in zip(row.split(batch_size), col.split(batch_size), strict=True):
        s = None if sub_slots is None else sub_slots[r]
        logp[r, c] = sequence_log_probabilities(
            model, sub_prompts[r], candidates[r, c], pad, bridge, s, chunk=vocab_chunk
        ).cpu()
    for current in range(1, candidates.shape[1]):
        for earlier in range(current):
            same = (candidates[:, current] == candidates[:, earlier]).all(1)
            logp[same, current] = logp[same, earlier]
    out = {
        "generated": generated.numpy()[restore].astype(np.int32),
        "lengths": lengths.numpy()[restore].astype(np.int32),
        "logp": logp.numpy()[restore].astype(np.float32),
    }
    if include_commands:
        rule_key = "rule_text" if text_only else "rule_audio"
        rule_tokens, rule_lengths = evaluate_commands(model, data[rule_key], plan, bridge, slots)
        out["rule_tokens"] = rule_tokens
        out["rule_lengths"] = rule_lengths
    return out


def experiment(model, decode_fn, datasets, plan, out):
    lora_cfg = plan["lora"]
    model_cfg = plan["model"]
    train_cfg = plan["training"]
    assert_disjoint_command_words(plan["command_replay"]["words"], plan["command_control"]["words"])
    configure_determinism(train_cfg["seed"], train_cfg.get("cublas_workspace_config", ":4096:8"))
    kinds = [block.block_type for block in model.model.layers]
    expected_block = ["linear_attention"] * 3 + ["full_attention"]
    require(
        not model.training
        and all(not p.requires_grad for p in model.parameters())
        and len(kinds) == model_cfg["blocks"]
        and kinds == expected_block * model_cfg["full"],
        "Unexpected frozen model layout or gradient state",
    )
    cmd_preflight, preflight_tokens, preflight_lengths = preflight_command_check(
        model, decode_fn, datasets["test"], plan
    )
    print(
        "preflight_command",
        cmd_preflight["both"],
        cmd_preflight["clips"],
        round(cmd_preflight["both_rate"], 4),
        flush=True,
    )
    wiring = smoke(model, datasets["train"], plan)
    print("wiring", round(wiring["initial"], 5), round(wiring["final"], 5), wiring["gradient_paths"], flush=True)
    fits = {}
    for arm in FITTED_ARMS:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        val_trace, info = fit_arm(
            model,
            datasets["train"],
            datasets["val"],
            datasets["train_command"],
            arm,
            plan,
            out / f"{arm}.pt",
        )
        np.save(out / f"{arm}_val.npy", val_trace, allow_pickle=False)
        fits[arm] = info | {
            "seconds": time.perf_counter() - start,
            "peak_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
        }
    (out / "fits.json").write_text(
        json.dumps({"arms": fits, "preflight_command": cmd_preflight}, indent=2, sort_keys=True, allow_nan=False)
        + "\n"
    )
    produced = []
    command_summary = {}
    cmd_cfg = plan["command_control"]
    stops = tuple(model_cfg["stops"])

    def save_pred(name, pred):
        np.savez(out / f"{name}.npz", **pred)
        produced.append(name)
        if "rule_tokens" in pred:
            command_summary[name] = score_commands(
                decode_fn,
                pred["rule_tokens"],
                pred["rule_lengths"],
                cmd_cfg["words"],
                stops,
                cmd_cfg["strip_punctuation"],
            )
        print("predicted", name, flush=True)

    text_pred = predict_condition(model, datasets["test"], plan, bridge=None, slots=None, include_commands=False)
    text_pred["rule_tokens"] = preflight_tokens
    text_pred["rule_lengths"] = preflight_lengths
    save_pred("text", text_pred)

    for arm in FITTED_ARMS:
        joint = Joint.restore(model, lora_cfg, out / f"{arm}.pt")
        with joint.adapters.connected(model):
            save_pred(
                arm,
                predict_condition(
                    model,
                    datasets["test"],
                    plan,
                    bridge=joint,
                    slots=arm_slots(datasets["test"], arm),
                    include_commands=True,
                ),
            )
            save_pred(
                f"text_{arm}",
                predict_condition(
                    model,
                    datasets["test"],
                    plan,
                    bridge=None,
                    slots=None,
                    include_commands=True,
                ),
            )
            if arm == "late16":
                swap_name = "fixed_swap_late16"
                swap_data = datasets[swap_name]
                save_pred(
                    swap_name,
                    predict_condition(
                        model,
                        swap_data,
                        plan,
                        bridge=joint,
                        slots=swap_data["slots"],
                        include_commands=False,
                    ),
                )
        del joint
    require(
        sorted(produced) == sorted(EVALUATED_ARMS)
        and all(p.grad is None for p in model.parameters()),
        "Missing evaluation outputs or mutated backbone",
    )
    result = {
        "preflight_command": cmd_preflight,
        "wiring": wiring,
        "arms": fits,
        "command_summary": command_summary,
        "layout": kinds,
        "body_after": audit.model_hash(model),
    }
    audit.verify(result, wiring["pairs"])
    return result


def load_frozen_model_and_tokenizer(model_cfg):
    import tempfile

    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM

    all_files = dict(model_cfg["files"]) | dict(model_cfg["tokenizer_files"])
    snapshot = Path(
        snapshot_download(
            model_cfg["repo"],
            revision=model_cfg["revision"],
            allow_patterns=list(all_files),
            token=False,
            max_workers=1,
        )
    )
    require(
        snapshot.name == model_cfg["revision"]
        and all(digest(snapshot / name) == sha for name, sha in all_files.items()),
        "Untrusted Qwen3.5-0.8B snapshot or tokenizer files",
    )
    with tempfile.TemporaryDirectory() as temp:
        for name in all_files:
            (Path(temp) / name).symlink_to((snapshot / name).resolve())
        lm, info = Qwen3_5ForCausalLM.from_pretrained(
            temp,
            dtype=torch.float16,
            local_files_only=True,
            output_loading_info=True,
            attn_implementation="sdpa",
        )
        tokenizer = AutoTokenizer.from_pretrained(temp, local_files_only=True, trust_remote_code=False)
    require(
        not info["missing_keys"]
        and not info["mismatched_keys"]
        and type(lm).__name__ == model_cfg["architecture"]
        and sum(p.numel() for p in lm.parameters()) == model_cfg["parameters"],
        "Unexpected Qwen3.5-0.8B checkpoint",
    )
    lm.requires_grad_(False).eval().cuda()
    require(audit.model_hash(lm) == model_cfg["body"], "Frozen Qwen3.5-0.8B weights changed")
    return lm, tokenizer


def run(job, study, source_sha, root, out):
    os.environ.update(
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        TOKENIZERS_PARALLELISM="false",
    )
    import transformers

    started = time.perf_counter()
    marker = root / "source.json"
    require(digest(marker) == source_sha, "Source manifest digest mismatch")
    signature = json.loads(marker.read_bytes())
    require(study == STUDY and signature["job"] == job, "Job or study mismatch")
    plan = verify_files(root, signature)
    configure_determinism(plan["training"]["seed"], plan["training"].get("cublas_workspace_config", ":4096:8"))
    device = torch.cuda.get_device_name()
    require(
        plan["runtime"]["gpu"] in device
        and transformers.__version__ == plan["model"]["transformers"],
        "Incompatible Colab GPU or transformers version",
    )
    out.mkdir(exist_ok=True)
    require(not any(out.iterdir()), "Expected empty output directory")
    datasets = load_all_data(root, plan)
    lm, tokenizer = load_frozen_model_and_tokenizer(plan["model"])

    def decode_fn(ids):
        return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    info = {
        "job": job,
        "study": study,
        "source": source_sha,
        "plan": signature["files"]["plan.json"],
        "device": device,
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "load_seconds": time.perf_counter() - started,
        "parameters": sum(p.numel() for p in lm.parameters()),
    }
    print(info, flush=True)
    completed = False
    try:
        outcome = experiment(lm, decode_fn, datasets, plan, out)
        completed = True
    finally:
        if not completed:
            exc_type, exc_val, _ = sys.exc_info()
            (out / "failure.json").write_text(
                json.dumps(
                    info
                    | {
                        "error": exc_type.__name__ if exc_type is not None else "UnknownError",
                        "message": str(exc_val) if exc_val is not None else "",
                        "seconds": time.perf_counter() - started,
                    },
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                )
                + "\n"
            )
    info.update(outcome)
    info["outputs"] = {p.name: digest(p) for p in sorted(out.iterdir())}
    info["seconds"] = time.perf_counter() - started
    (out / "complete.json").write_text(json.dumps(info, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print("complete", job, round(info["seconds"], 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    parser.add_argument("--study", required=True)
    parser.add_argument("--source", required=True)
    parsed = parser.parse_args()
    run(parsed.job, parsed.study, parsed.source, Path("/content"), Path("/content/results"))
