import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from inkling_duplex.acoustic_generation import greedy_tokens, sequence_log_probabilities
from inkling_duplex.reply_lora import ReplyAdapters
from inkling_duplex.timed_bridge import TimedBridge, validate_mask
from inkling_duplex.utterance_bridge import SlotConfig

if __package__:
    from scripts import v6_reply_reduction as audit
else:
    import v6_reply_reduction as audit

STUDY = "reply_lora_g8_late"
FITTED_ARMS = ("g8", "late16", "timing", "shuffled")
EVALUATED_ARMS = (
    "g8",
    "late16",
    "fixed_swap_g8",
    "fixed_swap_late16",
    "timing",
    "shuffled",
    "text",
    "text_g8",
    "text_late16",
    "text_timing",
    "text_shuffled",
)
ARM_SPECS = {
    "g8": ("g8", "paired"),
    "late16": ("late16", "paired"),
    "timing": ("g8", "timing"),
    "shuffled": ("g8", "randomized"),
}
PACKS = {
    "train_language.npz": {"text", "audio", "target", "pairs", "expressive_pairs", "all_pairs"},
    "val_language.npz": {"text", "audio", "target", "pairs", "expressive_pairs", "all_pairs"},
    "test_language.npz": {"text", "audio", "candidates", "rule_text", "rule_audio"},
    "train_g8.npz": {"slots", "valid"},
    "val_g8.npz": {"slots", "valid"},
    "test_g8.npz": {"slots", "valid"},
    "train_late16.npz": {"slots", "valid"},
    "val_late16.npz": {"slots", "valid"},
    "test_late16.npz": {"slots", "valid"},
    "fixed_swap_g8.npz": {"slots", "valid", "audio", "candidates"},
    "fixed_swap_late16.npz": {"slots", "valid", "audio", "candidates"},
}
CODE_FILES = {
    "v6_reply_lora_g8_late_gpu.py",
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


class Joint(nn.Module):
    def __init__(self, bridge, model, options):
        super().__init__()
        self.bridge = bridge
        self.adapters = ReplyAdapters(model, options)

    def inject(self, ids, embeddings, slots, zero=False):
        return self.bridge.inject(ids, embeddings, slots, zero)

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
        and signature.get("trainer") == signature["files"]["v6_reply_lora_g8_late_gpu.py"],
        "Unexpected P113 worker inventory",
    )
    for name, expected in signature["files"].items():
        path = root / name
        require(
            path.resolve() == root.resolve() / name and path.is_file() and digest(path) == expected,
            f"Changed worker input: {name}",
        )
    return json.loads((root / "plan.json").read_bytes())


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
    for key in ("g8", "late16"):
        slots = data[key]
        valid = data[f"{key}_valid"]
        require(
            len(slots) == len(valid) == n_rows
            and slots.ndim == 3
            and slots.size(-1) == width
            and torch.equal(validate_mask(slots), valid),
            f"Invalid {key} slot tensor",
        )
    require(
        torch.equal(data["g8_valid"], data["late16_valid"])
        and torch.equal(data["g8"][..., -4:], data["late16"][..., -4:]),
        "g8 and late16 must share identical valid masks and clock channels",
    )
    counts = data["g8_valid"].sum(1)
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


def load_split(root, split, plan):
    if split.startswith("fixed_swap_"):
        data = load_npz(root / f"{split}.npz")
        validate_split(data, split, plan)
        return data
    lang = load_npz(root / f"{split}_language.npz")
    g8 = load_npz(root / f"{split}_g8.npz")
    late16 = load_npz(root / f"{split}_late16.npz")
    data = lang | {
        "g8": g8["slots"],
        "g8_valid": g8["valid"],
        "late16": late16["slots"],
        "late16_valid": late16["valid"],
    }
    validate_split(data, split, plan)
    return data


def load_all_data(root, plan):
    return {
        split: load_split(root, split, plan)
        for split in ("train", "val", "test", "fixed_swap_g8", "fixed_swap_late16")
    }


def arm_slots(data, arm):
    feature_key, mode = ARM_SPECS[arm]
    values = data[feature_key]
    if mode == "timing":
        values = values.clone()
        values[:, :, :-4] = 0.0
    return values


def exchange(count, epoch, seed):
    return torch.rand(count, generator=torch.Generator().manual_seed(303113 + seed + epoch)) < 0.5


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


def prepare_joint(model, data, plan, arm):
    train_cfg = plan["training"]
    lora_cfg = plan["lora"]
    bridge = initialize_bridge(model, data, plan, arm)
    joint = Joint(bridge, model, lora_cfg)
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


def train_step(model, joint, data, indices, swap, arm, plan, optimizer):
    train_cfg = plan["training"]
    joint.train()
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for part in indices.split(train_cfg["micro_pairs"]):
        inputs = examples(data, part, arm, swap[part])
        scores = log_scores(model, joint, inputs, plan)
        value = losses(scores, train_cfg["beta"], train_cfg["nll_weight"]).mean()
        weighted = value * (len(part) / len(indices))
        weighted.backward()
        total += float(weighted.detach())
    torch.nn.utils.clip_grad_norm_(joint.parameters(), train_cfg["clip_grad"], error_if_nonfinite=True)
    optimizer.step()
    return total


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
    arm = "g8"
    train_cfg = plan["training"]
    joint, optimizer = prepare_joint(model, train, plan, arm)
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


def fit_arm(model, train, val, arm, plan, checkpoint_path):
    train_cfg = plan["training"]
    lora_cfg = plan["lora"]
    joint, optimizer = prepare_joint(model, train, plan, arm)
    count = len(train["all_pairs"])
    n_val_primary = len(val["pairs"])
    epochs_scores, val_losses, val_primary_losses, val_expr_losses = [], [], [], []
    val_accs, val_primary_accs, val_expr_accs = [], [], []
    train_losses, swaps = [], []
    best = None
    best_state = None
    started = time.perf_counter()
    with joint.adapters.connected(model):
        for epoch in range(1, train_cfg["epochs"] + 1):
            order = torch.randperm(count, generator=torch.Generator().manual_seed(train_cfg["seed"] + epoch))
            swap = exchange(count, epoch, train_cfg["seed"])
            swaps.append(int(swap.sum()) if ARM_SPECS[arm][1] == "randomized" else 0)
            total = 0.0
            for batch in order.split(train_cfg["batch_pairs"]):
                total += len(batch) * train_step(model, joint, train, batch, swap, arm, plan, optimizer)
            require(all(joint.adapters.coverage()), f"Missing adapter gradient in epoch {epoch}")
            scores = paired_predictions(model, joint, val, arm, plan)
            cost = float(losses(scores.double(), train_cfg["beta"], train_cfg["nll_weight"]).mean())
            p_scores = scores[: n_val_primary * 4]
            e_scores = scores[n_val_primary * 4 :]
            p_cost = float(losses(p_scores.double(), train_cfg["beta"], train_cfg["nll_weight"]).mean())
            e_cost = float(losses(e_scores.double(), train_cfg["beta"], train_cfg["nll_weight"]).mean()) if len(e_scores) else 0.0
            acc = pair_both_accuracy(scores, plan["decoding"]["margin"])
            p_acc = pair_both_accuracy(p_scores, plan["decoding"]["margin"])
            e_acc = pair_both_accuracy(e_scores, plan["decoding"]["margin"]) if len(e_scores) else 0.0
            if best is None or cost < val_losses[best]:
                best = epoch - 1
                best_state = joint.export()
            epochs_scores.append(scores)
            val_losses.append(cost)
            val_primary_losses.append(p_cost)
            val_expr_losses.append(e_cost)
            val_accs.append(acc)
            val_primary_accs.append(p_acc)
            val_expr_accs.append(e_acc)
            train_losses.append(total / count)
            print(
                arm,
                epoch,
                round(train_losses[-1], 6),
                round(cost, 6),
                round(acc, 4),
                best + 1,
                round(time.perf_counter() - started, 1),
                flush=True,
            )
    torch.save(best_state, checkpoint_path)
    stats = {
        "epoch": best + 1,
        "training": train_losses,
        "validation": val_losses,
        "val_primary_loss": val_primary_losses,
        "val_expressive_loss": val_expr_losses,
        "val_both_acc": val_accs,
        "val_primary_both_acc": val_primary_accs,
        "val_expressive_both_acc": val_expr_accs,
        "swaps": swaps,
        "train_pairs": count,
        "val_pairs": len(val["all_pairs"]),
        "parameters": sum(p.numel() for p in joint.parameters()),
        "projection": joint.bridge.trainable,
        "targets": joint.adapters.names,
    }
    del optimizer, joint, best_state
    restored = Joint.restore(model, lora_cfg, checkpoint_path)
    with restored.adapters.connected(model):
        replay = paired_predictions(model, restored, val, arm, plan)
    error = float((replay - epochs_scores[best]).abs().max())
    require(
        error <= 0.005
        and torch.equal(
            epochs_scores[best][::2] > epochs_scores[best][1::2],
            replay[::2] > replay[1::2],
        ),
        "Validation preferences changed on checkpoint restore",
    )
    return torch.stack(epochs_scores).numpy(), stats | {"replay_error": error}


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
        val_trace, info = fit_arm(model, datasets["train"], datasets["val"], arm, plan, out / f"{arm}.pt")
        np.save(out / f"{arm}_val.npy", val_trace, allow_pickle=False)
        fits[arm] = info | {
            "seconds": time.perf_counter() - start,
            "peak_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
        }
    (out / "fits.json").write_text(json.dumps({"arms": fits, "preflight_command": cmd_preflight}, indent=2, sort_keys=True, allow_nan=False) + "\n")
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
            if arm in ("g8", "late16"):
                swap_name = f"fixed_swap_{arm}"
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
    try:
        outcome = experiment(lm, decode_fn, datasets, plan, out)
    except BaseException as exc:
        (out / "failure.json").write_text(
            json.dumps(
                info | {"error": type(exc).__name__, "message": str(exc), "seconds": time.perf_counter() - started},
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            + "\n"
        )
        raise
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
