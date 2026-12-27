import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from inkling_duplex.acoustic_generation import sequence_log_probabilities
from inkling_duplex.timed_bridge import TimedBridge, validate_mask
from inkling_duplex.utterance_bridge import SlotConfig

if __package__:
    from scripts import v6_prosem_qwen_gpu as qa
    from scripts import v6_translate_gpu as translation
else:
    import v6_prosem_qwen_gpu as qa
    import v6_translate_gpu as translation


ARMS = {
    "paired": ["small", "paired"],
    "shuffled": ["small", "randomized"],
    "timing": ["small", "timing"],
    "ce": ["small", "ce"],
    "fixed": ["fixed", "paired"],
    "continued": ["continued", "paired"],
    "wide": ["wide", "paired"],
    "wide_shuffled": ["wide", "randomized"],
}


def features(data, arm):
    key, mode = ARMS[arm]
    values = data[key]
    if mode == "timing":
        values = values.clone()
        values[:, :, :-4] = 0
    return values


def examples(data, indices, arm, swap):
    base, mode = ARMS[arm]
    rows = data["pairs"][indices]
    chosen = rows.flatten().repeat_interleave(2)
    gold = rows
    if mode == "randomized":
        gold = torch.where(swap[:, None], rows.flip(1), rows)
    targets = gold[:, [0, 1, 1, 0]].flatten()
    prompts = data["fixed_audio" if base == "fixed" else "audio"]
    slots = data[base][chosen]
    if mode == "timing":
        slots[:, :, :-4] = 0
    return prompts[chosen], data["target"][targets], slots


def exchange(count, epoch, seed=25104):
    return torch.rand(count, generator=torch.Generator().manual_seed(303113 + seed + epoch)) < 0.5


def losses(scores, beta, nll_weight):
    if scores.ndim != 1 or not len(scores) or len(scores) % 4 or beta <= 0 or nll_weight < 0:
        raise ValueError("Expected positive beta and complete pairs")
    correct, foil = scores[::2], scores[1::2]
    return F.softplus(-beta * (correct - foil)) / beta - nll_weight * correct


def validate(data, part, plan):
    cohort = plan["cohort"][part]
    expected = cohort["clips"]
    pad = plan["frozen"]["pad"]
    slot_pad = plan["frozen"]["audio_start_pad_end"][1]
    held = part == "test"
    required = {"text", "audio", "fixed_audio"} | ({"candidates"} if held else {"target", "pairs"})
    if not required.issubset(data) or set(data) - required - set(plan["widths"]) - {"fixed"}:
        raise ValueError("Unrecognized or missing reply keys")
    if any(len(v) != expected for k, v in data.items() if k != "pairs"):
        raise ValueError("Misaligned utterance arrays")
    for key, value in data.items():
        if key in required:
            if value.dtype != torch.long or torch.any(value < 0):
                raise ValueError("Expected nonnegative token indices")
            if key == "pairs":
                continue
            ndim = 3 if key == "candidates" else 2
            if (
                value.ndim != ndim
                or not value.numel()
                or torch.any(value[..., 0] == pad)
                or torch.any((value[..., 1:] != pad) & (value[..., :-1] == pad))
            ):
                raise ValueError("Expected right-padded utterances")
            if key not in ("audio", "fixed_audio") and torch.any(value == slot_pad):
                raise ValueError("Misplaced audio tokens")
        else:
            width = plan["widths"]["small" if key == "fixed" else key] + 4
            if value.size(-1) != width or value.dtype != torch.float32:
                raise ValueError("Changed acoustic width")
            prompts = data["fixed_audio" if key == "fixed" else "audio"]
            count = (prompts == slot_pad).sum(1)
            if not torch.equal(count, validate_mask(value).sum(1)):
                raise ValueError("Mismatched acoustic and text lengths")
    if held:
        if data["candidates"].size(1) != len(plan["labels"]):
            raise ValueError("Incomplete held response options")
        texts = data["text"].unique(dim=0)
        if len(texts) != cohort["scripts"]:
            raise ValueError("Context varies with delivery")
        for text in texts:
            group = data["candidates"][(data["text"] == text).all(1)]
            if len(group.unique(dim=0)) != 1 or len(group[0].unique(dim=0)) != len(plan["labels"]):
                raise ValueError("Inconsistent or ambiguous options")
    else:
        pairs = data["pairs"]
        if (
            pairs.shape != (cohort["pairs"], 2)
            or pairs.max() >= expected
            or pairs.unique().numel() != expected
            or pairs.unique(dim=0).size(0) != len(pairs)
        ):
            raise ValueError("Invalid response pairs")
        first, second = pairs.T
        if not torch.equal(data["text"][first], data["text"][second]) or torch.any(
            (data["target"][first] == data["target"][second]).all(1)
        ):
            raise ValueError("Comparisons require the same text and different responses")


def required(study, plan):
    return {"language"} | {ARMS[k][0] for k in plan["studies"][study]}


def loaded(root, part, study, manifest, plan):
    data = {}
    for key in sorted(required(study, plan)):
        record = manifest["inputs"][part]["data"][key]
        states = qa.verified(root / record["file"], record["sha"])
        if {k: list(v.shape) for k, v in states.items()} != record["shape"] or set(states) & set(
            data
        ):
            raise ValueError("Changed or duplicate feature array")
        for name, values in states.items():
            value = torch.from_numpy(values)
            if value.dtype not in (torch.int32, torch.int64, torch.float32):
                raise ValueError("Unexpected utterance tensor type")
            data[name] = value.long() if not value.is_floating_point() else value
    validate(data, part, plan)
    return data


def initialize(lm, data, cfg, arm):
    slots = features(data, arm)
    weights = lm.get_input_embeddings().weight
    if weights.shape[1] != cfg["embedding_dimension"]:
        raise ValueError("Vocabulary embedding width mismatch")
    rms = float(weights[:4096].float().square().mean().sqrt())
    settings = SlotConfig(
        slots.size(-1), 1, cfg["projector_hidden"], weights.shape[1], cfg["audio_start_pad_end"][1]
    )
    torch.manual_seed(cfg["seed"])
    return TimedBridge.from_chunks(settings, slots, rms).to(weights.device)


def log_scores(lm, bridge, inputs, cfg):
    prompts, replies, slots = inputs
    return sequence_log_probabilities(
        lm, prompts, replies, cfg["pad"], bridge, slots, chunk=cfg["vocab_chunk"]
    )


def objective(scores, cfg):
    return losses(scores, cfg["beta"], cfg["nll_weight"])


def train_step(lm, bridge, data, indices, swap, arm, cfg, optimizer):
    bridge.train()
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for part in indices.split(cfg["micro_pairs"]):
        inputs = examples(data, part, arm, swap[part])
        if arm == "ce":
            value = -log_scores(lm, bridge, tuple(x[::2] for x in inputs), cfg).mean()
        else:
            value = objective(log_scores(lm, bridge, inputs, cfg), cfg).mean()
        weighted = value * (len(part) / len(indices))
        weighted.backward()
        total += float(weighted.detach())
    torch.nn.utils.clip_grad_norm_(bridge.parameters(), cfg["clip_grad"], error_if_nonfinite=True)
    optimizer.step()
    return total


@torch.no_grad()
def paired_predictions(lm, bridge, data, arm, cfg, indices=None):
    if indices is None:
        indices = torch.arange(len(data["pairs"]))
    result = []
    bridge.eval()
    for part in indices.split(cfg["micro_pairs"]):
        inputs = examples(data, part, arm, torch.zeros_like(part, dtype=torch.bool))
        result.append(log_scores(lm, bridge, inputs, cfg).cpu())
    return torch.cat(result)


def optimizer_for(bridge, cfg):
    return torch.optim.AdamW(bridge.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])


def smoke(lm, train, cfg, arm):
    settings = cfg["wiring"]
    indices = torch.arange(settings["pairs"])
    bridge = initialize(lm, train, cfg, arm)
    optimizer = optimizer_for(bridge, cfg)
    unchanged = torch.zeros(len(indices), dtype=torch.bool)
    start = float(objective(paired_predictions(lm, bridge, train, arm, cfg, indices), cfg).mean())
    for _ in range(settings["steps"]):
        train_step(lm, bridge, train, indices, unchanged, arm, cfg, optimizer)
    end = float(objective(paired_predictions(lm, bridge, train, arm, cfg, indices), cfg).mean())
    if not end < start or any(p.grad is not None for p in lm.parameters()):
        raise ValueError("Wiring did not reduce paired loss with a frozen language model")
    print("wiring", start, end, flush=True)
    return {"initial": start, "final": end, "arm": arm}


def fit(lm, train, dev, arm, cfg, path):
    bridge = initialize(lm, train, cfg, arm)
    opt = optimizer_for(bridge, cfg)
    n = len(train["pairs"])
    epochs, validation, training, swaps = [], [], [], []
    state = None
    best = None
    started = time.perf_counter()
    for epoch in range(1, cfg["epochs"] + 1):
        order = torch.randperm(n, generator=torch.Generator().manual_seed(cfg["seed"] + epoch))
        swap = exchange(n, epoch, cfg["seed"])
        swaps.append(int(swap.sum()) if ARMS[arm][1] == "randomized" else 0)
        total = 0.0
        for batch in order.split(cfg["batch_pairs"]):
            total += len(batch) * train_step(lm, bridge, train, batch, swap, arm, cfg, opt)
        training.append(total / n)
        scores = paired_predictions(lm, bridge, dev, arm, cfg)
        cost = float(objective(scores.double(), cfg).mean())
        if best is None or cost < validation[best]:
            best = epoch - 1
            state = bridge.export()
        epochs.append(scores)
        validation.append(cost)
        print(
            arm,
            epoch,
            round(total / n, 6),
            round(cost, 6),
            best + 1,
            round(time.perf_counter() - started, 1),
            flush=True,
        )
    torch.save(state, path)
    final = TimedBridge.restore(torch.load(path, weights_only=True, map_location="cpu")).to(
        bridge.center.device
    )
    replay = paired_predictions(lm, final, dev, arm, cfg)
    error = float((replay - epochs[best]).abs().max())
    if error > 0.005 or not torch.equal(
        epochs[best][::2] > epochs[best][1::2], replay[::2] > replay[1::2]
    ):
        raise ValueError("Validation decisions changed on checkpoint restore")
    info = {
        "epoch": best + 1,
        "training": training,
        "validation": validation,
        "swaps": swaps,
        "parameters": bridge.trainable,
        "replay_error": error,
    }
    return final, torch.stack(epochs).numpy(), info


def predictions(lm, data, cfg, arm, bridge, control=None):
    if control == "text":
        return translation.evaluate(lm, data, cfg, "text")
    constant = control in ("constant", "wide_constant")
    fields = {
        "candidates": data["candidates"],
        "audio": data["fixed_audio" if arm == "fixed" else "audio"],
        "pq" if constant else arm: features(data, arm),
    }
    return translation.evaluate(lm, fields, cfg, "constant" if constant else arm, bridge.eval())


def experiment(lm, plan, manifest, root, out, study):
    if lm.training or any(p.requires_grad for p in lm.parameters()) or plan["arms"] != ARMS:
        raise ValueError("Expected a frozen language model and registered adapters")
    cfg = plan["frozen"] | plan["training"] | plan["decoding"] | {"stops": manifest["stops"]}
    train, dev = [loaded(root, k, study, manifest, plan) for k in ("train", "val")]
    first = plan["studies"][study][0]
    wiring = smoke(lm, train, cfg, first)
    results = {}
    for arm in plan["studies"][study]:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        bridge, epochs, info = fit(lm, train, dev, arm, cfg, out / (arm + ".pt"))
        np.save(out / (arm + "_dev.npy"), epochs, allow_pickle=False)
        results[arm] = info | {
            "seconds": time.perf_counter() - start,
            "peak_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
        }
        del bridge
    held = loaded(root, "test", study, manifest, plan)
    device = lm.get_input_embeddings().weight.device
    for arm in plan["studies"][study]:
        bridge = TimedBridge.restore(
            torch.load(out / (arm + ".pt"), weights_only=True, map_location="cpu")
        ).to(device)
        np.savez(out / (arm + ".npz"), **predictions(lm, held, cfg, arm, bridge))
        for control in plan["controls"][study]:
            if arm != ("wide" if control == "wide_constant" else "paired"):
                continue
            model = initialize(lm, train, cfg, arm) if control == "init" else bridge
            np.savez(out / (control + ".npz"), **predictions(lm, held, cfg, arm, model, control))
        print("predicted", arm, flush=True)
    return {"wiring": wiring, "arms": results}


def run(job, study, root, out, source):
    os.environ.update(
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
    )
    import transformers

    started = time.perf_counter()
    if qa.digest(root / "source.json") != source:
        raise ValueError("Changed upload manifest")
    signatures = json.loads((root / "source.json").read_bytes())
    if signatures["study"] != study or any(
        qa.digest(root / k) != v for k, v in signatures["files"].items()
    ):
        raise ValueError("Changed reply payload")
    manifest = json.loads((root / "inputs.json").read_bytes())
    plan = json.loads((root / "plan.json").read_bytes())
    device = torch.cuda.get_device_name()
    if (
        "T4" not in device
        or transformers.__version__ != plan["frozen"]["transformers"]
        or manifest["design"] != qa.digest(root / "plan.json")
    ):
        raise ValueError("Unexpected GPU, library or experimental design")
    out.mkdir(exist_ok=True)
    lm = qa.load_model(plan["frozen"], manifest)
    info = {
        "job": job,
        "source": source,
        "study": study,
        "inputs": qa.digest(root / "inputs.json"),
        "plan": manifest["design"],
        "device": device,
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "lm_parameters": sum(p.numel() for p in lm.parameters()),
    }
    print(info, flush=True)
    info.update(experiment(lm, plan, manifest, root, out, study))
    info["outputs"] = {x.name: qa.digest(x) for x in sorted(out.iterdir())}
    info["seconds"] = time.perf_counter() - started
    (out / "complete.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    print("complete", job, round(info["seconds"], 1), flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--job", required=True)
    args.add_argument("--study", choices=["mechanism", "capacity"], required=True)
    args.add_argument("--source", required=True)
    parsed = args.parse_args()
    run(parsed.job, parsed.study, Path("/content"), Path("/content/results"), parsed.source)
