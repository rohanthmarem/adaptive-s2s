import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from inkling_duplex.context_bridge import Correction, exchange_context, variant

if __package__:
    from scripts import v6_contrast_loss as decision
    from scripts import v6_reply_lora_gpu as tuning
else:
    import v6_contrast_loss as decision
    import v6_reply_lora_gpu as tuning

gpu = tuning.gpu
FAMILIES = ("wide", "speech", "anchor", "random", "timing", "uniform")
STUDY = "context_residual"
ARCHIVE = "frozen.pt"


def output_names(plan):
    if (
        plan["training"] != list(FAMILIES)
        or plan["study"] != STUDY
        or plan["primary"] != "wide"
        or plan["acoustic"]["widths"] != dict.fromkeys(FAMILIES, 1280)
        or plan["bridge"]["hidden"] != 64
        or plan["bridge"]["rms_fraction"] != 0.5
    ):
        raise ValueError("Unknown residual comparison")
    return [*FAMILIES, "off", "permuted", "text"]


def configuration(root, signature, study):
    hashes = signature["files"]
    if (
        study != STUDY
        or study != signature["study"]
        or any(tuning.gpu.qa.digest(root / k) != sha for k, sha in hashes.items())
    ):
        raise ValueError("Changed listener reply study")
    plan, adapter, base, scale, stamp, slots = [
        json.loads((root / name).read_bytes())
        for name in (
            "context.json",
            "adapters.json",
            "plan.json",
            "scale.json",
            "inputs.json",
            "slots.json",
        )
    ]
    output_names(plan)
    meta = slots["metadata"]
    expected = {
        f"{part}_{family}.npz" for part in plan["cohort"] for family in ("context", "language")
    }
    if (
        hashes["plan.json"] != stamp["design"]
        or hashes["plan.json"] != scale["base"]["reply_plan"]
        or hashes["inputs.json"] != scale["base"]["reply_inputs"]
        or hashes["context.json"]
        != meta["sources"]["experiments/encoder_v6/context_reply_plan.json"]
        or plan["pins"] != meta["base"]
        or any(
            hashes[file] != plan["pins"][original]
            for file, original in (
                ("plan.json", "reply_plan.json"),
                ("scale.json", "decoder_scale_plan.json"),
                ("inputs.json", "reply_inputs.json"),
                ("adapters.json", "reply_lora_plan.json"),
            )
        )
        or hashes[ARCHIVE] != plan["ancestor_sha"]
        or {k for k in hashes if k.endswith(".pt")} != {ARCHIVE}
        or plan["cohort"] != base["cohort"]
        or set(slots["parts"]) != set(plan["cohort"])
        or {name for name in hashes if name.endswith(".npz")} != expected
    ):
        raise ValueError("Mismatched acoustic, language or speaker inputs")
    settings = tuning.configure(base, scale, adapter, "small")
    keep = [k for k in settings["training"] if k not in ("lr", "wiring", "selection", "objective")]
    if (
        any(plan["optimization"][k] != settings["training"][k] for k in keep)
        or plan["optimization"]["lr"] != 0.001
        or plan["optimization"]["wiring"]["steps"] != 16
        or plan["optimization"]["wiring"]["pairs"] != 16
    ):
        raise ValueError("Optimizer or pairing changed")
    return plan, adapter, settings, stamp, slots


def load(root, packed, part, name):
    _, _, base, stamp, slots = packed
    if name not in FAMILIES:
        raise ValueError("Unexpected residual condition")
    width = 1280
    entry = slots["parts"][part]
    language = stamp["inputs"][part]["data"]["language"]

    def fetch(row, kind):
        key = f"{part}_{kind}.npz"
        if row["file"] != key:
            raise ValueError("Wrong speech partition or encoder")
        raw = tuning.gpu.qa.verified(root / key, row["sha"])
        if {k: list(v.shape) for k, v in raw.items()} != row["shape"]:
            raise ValueError("Utterance tensor shape changed")
        return raw

    fields = fetch(entry, "context")
    if set(fields) != {"small"} or fields["small"].dtype != np.float32:
        raise ValueError("Invalid speech input")
    data = {"small": variant(torch.from_numpy(fields["small"]), name)}
    tokens = fetch(language, "language")
    keys = {"text", "audio", "fixed_audio"} | (
        {"candidates"} if part == "test" else {"target", "pairs"}
    )
    if set(tokens) != keys or any(x.dtype not in (np.int32, np.int64) for x in tokens.values()):
        raise ValueError("Unexpected token or label fields")
    data.update({k: torch.from_numpy(x).long() for k, x in tokens.items()})
    settings = base | {"widths": base["widths"] | {"small": width}}
    tuning.gpu.validate(data, part, settings)
    return data


def importance(targets, pad, focus):
    if targets.ndim != 2 or not targets.numel() or len(targets) % 4:
        raise ValueError("Expected complete paired responses")
    valid = targets != pad
    if not valid[:, 0].all() or torch.any(valid[:, 1:] & ~valid[:, :-1]):
        raise ValueError("Expected right-padded replies")
    mismatch = targets[::2] != targets[1::2]
    if not mismatch.any(1).all():
        raise ValueError("Reply has no distinct token")
    weights = valid.float() / valid.sum(1, keepdim=True)
    if focus:
        fork = mismatch.long().argmax(1).repeat_interleave(2).view(-1, 1)
        if not valid.gather(1, fork).all():
            raise ValueError("Reply missing its own final stop")
        weights.mul_(0.5)
        weights.scatter_add_(1, fork, torch.full_like(fork, 0.5, dtype=weights.dtype))
    return weights


def permutation(prompts):
    if prompts.ndim != 2 or not len(prompts):
        raise ValueError("Missing text prompts")
    keys, inverse = torch.unique(prompts, dim=0, return_inverse=True)
    order = torch.arange(len(prompts))
    for group in range(len(keys)):
        rows = torch.where(inverse == group)[0]
        if len(rows) < 2:
            raise ValueError("No other example of this script")
        order[rows] = rows.roll(-1)
    return order


def examples(data, indices, swap):
    if len(indices) != len(swap) or swap.dtype != torch.bool:
        raise ValueError("Missing pair decision")
    rows = data["pairs"][indices]
    chosen = rows.flatten()
    right = torch.arange(len(chosen)).view(-1, 2)
    order = torch.where(swap[:, None], right.flip(1), right).flatten()
    x = data["small"][chosen]
    if swap.any():
        x = exchange_context(x, order)
    prompts = data["audio"][chosen.repeat_interleave(2)]
    replies = data["target"][rows[:, [0, 1, 1, 0]].flatten()]
    return prompts, replies, x.repeat_interleave(2, 0)


def loss(model, bridge, cfg, batch, focus):
    prompts, replies, slots = batch
    weight = importance(replies, cfg["pad"], focus)
    nll = decision.vector(
        model, prompts, replies, cfg["pad"], bridge, slots, weight, cfg["vocab_chunk"]
    )
    return gpu.objective(-nll, cfg).mean()


def initialize(anchor, train, cfg):
    torch.manual_seed(cfg["seed"])
    bridge = Correction.create(anchor, train["small"])
    opt = torch.optim.AdamW(
        bridge.adjust.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    return bridge, opt


def step(model, bridge, train, batch, swap, cfg, opt, focus):
    opt.zero_grad(set_to_none=True)
    total = 0.0
    for part in batch.split(cfg["micro_pairs"]):
        inputs = examples(train, part, swap[part])
        value = loss(model, bridge, cfg, inputs, focus) * (len(part) / len(batch))
        value.backward()
        total += float(value.detach())
    norm = torch.nn.utils.clip_grad_norm_(
        bridge.adjust.parameters(), cfg["clip_grad"], error_if_nonfinite=True
    )
    if any(p.grad is None for p in bridge.adjust.parameters()) or not norm > 0:
        raise ValueError("Missing or zero residual update")
    opt.step()
    return total


def smoke(model, anchor, train, cfg):
    settings = cfg["wiring"]
    rows = torch.arange(settings["pairs"])
    flags = torch.zeros(len(train["pairs"]), dtype=torch.bool)
    bridge, opt = initialize(anchor, train, cfg)
    examples_in_training = train["small"].to(bridge.center.device)
    raw = torch.cat([examples_in_training[..., :320], examples_in_training[..., -4:]], dim=-1)
    with torch.no_grad():
        earlier = anchor(raw)
        if not torch.equal(bridge(examples_in_training), earlier):
            raise ValueError("The correction did not start at zero")

    def measure():
        with torch.no_grad():
            items = [
                loss(model, bridge, cfg, examples(train, p, flags[p]), True) * len(p)
                for p in rows.split(cfg["micro_pairs"])
            ]
            return float(sum(items) / len(rows))

    start = measure()
    for _ in range(settings["steps"]):
        step(model, bridge, train, rows, flags, cfg, opt, True)
    final = measure()
    with torch.no_grad():
        if (
            not 0 <= final < start
            or torch.equal(bridge(examples_in_training), earlier)
            or not torch.equal(bridge(examples_in_training, zero=True), earlier)
        ):
            raise ValueError("Correction could not learn or restore the original path")
    return {
        "pairs": len(rows),
        "steps": settings["steps"],
        "initial": start,
        "final": final,
        "start_and_disabled_exact": True,
        "checked_training_slots": int((raw[..., -3] > 0).sum()),
    }


def fit(model, anchor, train, dev, name, cfg, path):
    bridge, opt = initialize(anchor, train, cfg)
    n = len(train["pairs"])
    epochs, validation, training, swaps = [], [], [], []
    state = best = None
    started = time.perf_counter()
    for epoch in range(1, cfg["epochs"] + 1):
        order = torch.randperm(n, generator=torch.Generator().manual_seed(cfg["seed"] + epoch))
        flags = (
            gpu.exchange(n, epoch, cfg["seed"])
            if name == "random"
            else torch.zeros(n, dtype=torch.bool)
        )
        swaps.append(int(flags.sum()))
        bridge.train()
        total = 0.0
        for batch in order.split(cfg["batch_pairs"]):
            total += len(batch) * step(
                model, bridge, train, batch, flags, cfg, opt, name != "uniform"
            )
        training.append(total / n)
        scores = gpu.paired_predictions(model, bridge, dev, "paired", cfg)
        cost = float(gpu.objective(scores.double(), cfg).mean())
        if not np.isfinite(cost):
            raise ValueError("Non-finite dev loss")
        if best is None or cost < validation[best]:
            best = epoch - 1
            state = bridge.export()
        epochs.append(scores)
        validation.append(cost)
        print(
            name,
            epoch,
            round(total / n, 6),
            round(cost, 6),
            best + 1,
            round(time.perf_counter() - started, 2),
            flush=True,
        )
    torch.save(state, path)
    final = restore(anchor, path)
    replay = gpu.paired_predictions(model, final, dev, "paired", cfg)
    error = float((replay - epochs[best]).abs().max())
    if not error <= 0.005 or not torch.equal(
        epochs[best][::2] > epochs[best][1::2], replay[::2] > replay[1::2]
    ):
        raise ValueError("Changed restored preferences")
    return torch.stack(epochs).numpy(), {
        "training": training,
        "epoch": best + 1,
        "swaps": swaps,
        "validation": validation,
        "parameters": sum(p.numel() for p in bridge.adjust.parameters()),
        "replay_error": error,
    }


def restore(anchor, path):
    return Correction.restore(anchor, torch.load(path, weights_only=True, map_location="cpu"))


class Disabled(torch.nn.Module):
    def __init__(self, bridge):
        super().__init__()
        self.bridge = bridge

    def inject(self, ids, embeddings, slots, zero=False):
        return self.bridge.inject(ids, embeddings, slots, zero=True)


def frozen_state(model, parent):
    for module in (model, parent):
        if any(p.requires_grad or p.grad is not None for p in module.parameters()):
            raise ValueError("An original parameter was unfrozen")
    return {
        "decoder": tuning.audit.model_hash(model),
        "speech": tuning.audit.hash_tensors(parent.state_dict().items()),
    }


def recheck(got, expected):
    if any(not np.array_equal(got[k], expected[k]) for k in ("generated", "lengths")):
        raise ValueError("Disabled response did not recover parent tokens")
    error = float(np.abs(got["logp"] - expected["logp"]).max())
    if not error <= 1e-5 or not np.array_equal(got["logp"].argmax(1), expected["logp"].argmax(1)):
        raise ValueError("Disabled scores differ from parent")
    return {"identical": len(got["lengths"]), "error": error}


def experiment(model, packed, root, out):
    plan, adapter, settings, stamp, _ = packed
    kinds = [b.block_type for b in model.model.layers]
    if (
        model.training
        or kinds
        != (["linear_attention"] * 3 + ["full_attention"]) * adapter["studies"]["small"]["full"]
    ):
        raise ValueError("Unexpected transformer architecture")
    cfg = (
        settings["frozen"] | plan["optimization"] | settings["decoding"] | {"stops": stamp["stops"]}
    )
    parent = tuning.Joint.restore(model, adapter["train"], root / ARCHIVE).requires_grad_(False)
    before = frozen_state(model, parent)
    report = {}
    with parent.adapters.connected(model):
        wiring = smoke(model, parent.bridge, load(root, packed, "train", "wide"), cfg)
        print("checked frozen model", wiring, flush=True)
        for name in FAMILIES:
            train, dev = [load(root, packed, part, name) for part in ("train", "val")]
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            trace, details = fit(model, parent.bridge, train, dev, name, cfg, out / (name + ".pt"))
            np.save(out / (name + "_dev.npy"), trace, allow_pickle=False)
            report[name] = details | {
                "seconds": time.perf_counter() - start,
                "peak_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
            }
            del train, dev

        def predict(name, data, bridge, control=None):
            predictions = gpu.predictions(model, data, cfg, "paired", bridge, control)
            np.savez(out / (name + ".npz"), **predictions)
            print("predicted", name, flush=True)
            return predictions

        for name in FAMILIES:
            data = load(root, packed, "test", name)
            bridge = restore(parent.bridge, out / (name + ".pt"))
            predict(name, data, bridge)
            if name == "wide":
                x = data["small"]
                direct = data | {"small": torch.cat((x[..., :320], x[..., -4:]), dim=-1)}
                original = predict("off", direct, parent.bridge)
                identity = recheck(
                    gpu.predictions(model, data, cfg, "paired", Disabled(bridge)), original
                )
                donors = permutation(data["text"])
                predict("permuted", data | {"small": exchange_context(x, donors)}, bridge)
                predict("text", data, parent.bridge, "text")
    if before != frozen_state(model, parent):
        raise ValueError("Original network changed")
    return {
        "layout": kinds,
        "arms": report,
        "wiring": wiring,
        "unchanged": before,
        "original": identity,
        "targets": parent.adapters.names,
    }


def run(job, study, source, root, out):
    os.environ.update(
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        TOKENIZERS_PARALLELISM="false",
    )
    import transformers

    start = time.perf_counter()
    marker = root / "source.json"
    if tuning.gpu.qa.digest(marker) != source:
        raise ValueError("Study source mismatch")
    signature = json.loads(marker.read_bytes())
    packed = configuration(root, signature, study)
    _, _, base, stamp, _ = packed
    device = torch.cuda.get_device_name()
    tuning.decoder.hardware.check(signature["hardware"], device, torch.cuda.is_bf16_supported())
    if "T4" not in device or transformers.__version__ != base["frozen"]["transformers"]:
        raise ValueError("Unmatched Colab device or software")
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Cannot overwrite previous reply trial")
    info = {
        "job": job,
        "source": source,
        "study": study,
        "hardware": signature["hardware"],
        "device": device,
        "versions": {"transformers": transformers.__version__, "torch": str(torch.__version__)},
        "plan": signature["files"]["context.json"],
        "inputs": signature["files"]["slots.json"],
    }
    print(info, flush=True)
    model = tuning.gpu.qa.load_model(base["frozen"], stamp)
    info["load_seconds"] = time.perf_counter() - start
    info["parameters"] = sum(p.numel() for p in model.parameters())
    info.update(experiment(model, packed, root, out))
    info["outputs"] = {p.name: tuning.gpu.qa.digest(p) for p in sorted(out.iterdir())}
    info["seconds"] = time.perf_counter() - start
    (out / "complete.json").write_text(
        json.dumps(info, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    print("complete", job, round(info["seconds"], 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    parser.add_argument("--study", required=True)
    parser.add_argument("--source", required=True)
    args = parser.parse_args()
    run(args.job, args.study, args.source, Path("/content"), Path("/content/results"))
