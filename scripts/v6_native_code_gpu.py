import argparse
import json
import os
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from inkling_duplex.acoustic_generation import _lengths, greedy_tokens
from inkling_duplex.affect_tokens import AFFECTS, SLOTS, AffectTokens, native_span

if __package__:
    from scripts import v6_contrast_loss as decision
    from scripts import v6_decoder_device as hardware
    from scripts import v6_reply_gpu as base
    from scripts import v6_reply_reduction as audit
else:
    import v6_contrast_loss as decision
    import v6_decoder_device as hardware
    import v6_reply_gpu as base
    import v6_reply_reduction as audit

qa = base.qa
STUDY = "native_affect_tokens"
ARMS = ("direct", "reverse", "uniform", "original")
PARTS = ("train", "val", "test")


def settings(plan, manifest):
    cfg = plan["backbone"] | plan["training"] | plan["decoding"]
    bank = plan["test_bank"]
    stops = manifest["stops"]
    if (
        plan["study"] != STUDY
        or plan["labels"] != list(AFFECTS)
        or cfg["audio_start_pad_end"] != [248070, 248076, 248071]
        or set(cfg["arms"]) != set(ARMS)
        or bank["conditions"] != [*ARMS, "zero", "text"]
        or bank["codes"] != len(AFFECTS)
        or cfg["parameters"] != len(AFFECTS) * SLOTS * cfg["embedding_dimension"]
        or cfg["pad"] != stops[-1]
        or len(stops) != 2
        or stops[0] == stops[1]
        or not 0 < cfg["micro_pairs"] <= cfg["batch_pairs"]
        or not 0 < cfg["epochs"]
        or cfg["method"] != "greedy"
    ):
        raise ValueError("Changed delivery table or comparison")
    return cfg | {"stops": stops, "prompts": bank["rows"]}


def configuration(root, signature, study):
    hashes = signature["files"]
    if (
        study != STUDY
        or signature["study"] != STUDY
        or signature["trainer"] != hashes[Path(__file__).name]
        or any(
            Path(k).is_absolute() or ".." in Path(k).parts or qa.digest(root / k) != v
            for k, v in hashes.items()
        )
    ):
        raise ValueError("Changed training payload")
    if {k for k in hashes if not k.endswith(".py")} != {
        "settings.json",
        "inputs.json",
        *(p + "_code.npz" for p in PARTS),
    }:
        raise ValueError("Unexpected non-program payload")
    plan = json.loads((root / "settings.json").read_bytes())
    manifest = json.loads((root / "inputs.json").read_bytes())
    if (
        manifest["design"] != signature["design"]
        or set(manifest["files"]) != set(PARTS)
        or any(manifest["files"][p]["sha"] != hashes[p + "_code.npz"] for p in PARTS)
    ):
        raise ValueError("Changed numeric inputs")
    settings(plan, manifest)
    return plan, manifest


def labels(tokens, cfg):
    if tokens.ndim != 2 or tokens.shape[1] > cfg["max_reply"]:
        raise ValueError("Unexpected reply width")
    lengths = _lengths(tokens, cfg["pad"])
    stop = cfg["stops"][0]
    if (
        torch.any(lengths < 2)
        or torch.any((tokens == stop).sum(1) != 1)
        or torch.any(tokens.gather(1, (lengths - 1)[:, None]) != stop)
        or any(torch.any(tokens == marker) for marker in cfg["audio_start_pad_end"])
    ):
        raise ValueError("Invalid or misplaced stop token")


def validate_pairs(items, n, pairs):
    codes, truth = items["codes"], items["pairs"]
    if codes.shape != (n,) or truth.shape != (pairs, 2) or torch.any(codes >= len(AFFECTS)):
        raise ValueError("Invalid training cues or pairs")
    _, groups = torch.unique(items["audio"], dim=0, return_inverse=True)
    want = []
    for group in groups.unique():
        ids = torch.where(groups == group)[0]
        cue = codes[ids]
        if len(cue) < 2 or cue[0] != 0 or torch.any(cue[:-1] >= cue[1:]):
            raise ValueError("A prompt requires a neutral and ordered unique expressive conditions")
        want.extend(combinations(ids.tolist(), 2))
    if len(want) != pairs or sorted(want) != list(map(tuple, truth.tolist())):
        raise ValueError("Expected the registered complete per-prompt pair set")


def load(root, item, part, cfg):
    if part not in PARTS or item["file"] != part + "_code.npz":
        raise ValueError("Unknown delivery split")
    fields = (
        {"audio", "text", "candidates"} if part == "test" else {"audio", "codes", "pairs", "target"}
    )
    arrays = qa.verified(root / item["file"], item["sha"])
    if (
        set(arrays) != fields
        or item["shapes"] != {k: list(v.shape) for k, v in arrays.items()}
        or any(
            v.dtype != (np.int64 if k in ("codes", "pairs") else np.int32)
            or not v.size
            or v.min() < 0
            or v.max() >= 248320
            for k, v in arrays.items()
        )
    ):
        raise ValueError("Unexpected dtype, dimensions or delivery fields")
    items = {k: torch.from_numpy(v).long() for k, v in arrays.items()}
    ids = items["audio"]
    native_span(ids)
    _lengths(ids, cfg["pad"])
    if ids.shape[1] > cfg["max_prompt"]:
        raise ValueError("Excessive conditioning length")
    if part == "test":
        text, targets = items["text"], items["candidates"]
        n = cfg["prompts"]
        if (
            len(ids) != n
            or len(text) != n
            or text.ndim != 2
            or targets.ndim != 3
            or targets.shape[:2] != (n, len(AFFECTS))
            or any(torch.any(text == m) for m in cfg["audio_start_pad_end"])
            or len(torch.unique(text, dim=0)) != n
            or len(torch.unique(ids, dim=0)) != n
            or any(len(torch.unique(v, dim=0)) != len(AFFECTS) for v in targets)
        ):
            raise ValueError("Invalid held cue grid")
        _lengths(text, cfg["pad"])
        labels(targets.flatten(0, 1), cfg)
    else:
        n, pairs = cfg["examples"][part]
        target = items["target"]
        if len(ids) != n or len(target) != n or len(torch.unique(target, dim=0)) != n:
            raise ValueError("Expected distinct training replies")
        labels(target, cfg)
        validate_pairs(items, n, pairs)
    return items


def cross(held):
    if set(held) != {"audio", "text", "candidates"}:
        raise ValueError("No assignment may enter the held evaluation")
    codes = torch.arange(len(AFFECTS)).repeat(len(held["audio"]))
    return {k: v.repeat_interleave(len(AFFECTS), dim=0) for k, v in held.items()} | {
        "codes": codes,
        "pq": codes,
    }


def dev_indices(data):
    left = data["pairs"][:, 0]
    subset = torch.where(data["codes"][left] == 0)[0]
    if not len(subset):
        raise ValueError("No neutral comparisons")
    return subset


def examples(data, indices, swap):
    if (
        indices.ndim != 1
        or not len(indices)
        or indices.shape != swap.shape
        or swap.dtype != torch.bool
    ):
        raise ValueError("Expected one exchange decision per pair")
    rows = data["pairs"][indices]
    cues = torch.where(swap[:, None], rows.flip(1), rows).flatten()
    return (
        data["audio"][rows.flatten().repeat_interleave(2)],
        data["target"][rows[:, [0, 1, 1, 0]].flatten()],
        data["codes"][cues.repeat_interleave(2)],
    )


def importance(targets, cfg, arm):
    if (
        arm not in ARMS
        or targets.ndim != 2
        or not len(targets)
        or len(targets) % 4
        or not torch.equal(
            targets.reshape(-1, 4, targets.shape[1])[:, 2:],
            targets.reshape(-1, 4, targets.shape[1])[:, :2].flip(1),
        )
    ):
        raise ValueError("Incomplete crossed pair")
    groups = torch.arange(len(targets) // 2).repeat_interleave(2)
    forks = decision.decisions(targets, groups, cfg["pad"], cfg["stops"][0])
    if not torch.all(forks.sum(1) == 1):
        raise ValueError("A pair needs one distinguishing token per answer")
    return decision.weights(
        targets, forks, cfg["pad"], 0.5 if arm in ("direct", "reverse") else 0.0
    )


def objective(scores, cfg, arm):
    if arm not in ARMS:
        raise ValueError("Unknown comparison")
    direct = base.objective(scores, cfg)
    if arm == "original":
        return direct
    reciprocal = scores.view(-1, 4)[:, [0, 3, 2, 1]].reshape(-1)
    return (direct + base.objective(reciprocal, cfg)) * 0.5


def training_scores(model, bridge, cfg, inputs, arm):
    prompts, targets, codes = inputs
    weights = importance(targets, cfg, arm)
    return -decision.vector(
        model, prompts, targets, cfg["pad"], bridge, codes, weights, cfg["vocab_chunk"]
    )


def initialize(model, cfg):
    weights = model.get_input_embeddings().weight
    if weights.shape[1] != cfg["embedding_dimension"]:
        raise ValueError("Incompatible token width")
    rms = float(weights[:4096].detach().float().square().mean().sqrt())
    torch.manual_seed(cfg["seed"])
    table = AffectTokens(weights.shape[1], rms).to(weights.device)
    return table, base.optimizer_for(table, cfg)


def parameter_versions(model):
    if model.training or any(p.requires_grad or p.grad is not None for p in model.parameters()):
        raise ValueError("Decoder must be frozen in evaluation mode")
    return tuple((name, id(p), p._version) for name, p in model.named_parameters())


def step(model, bridge, train, batch, flags, cfg, opt, arm):
    bridge.train()
    opt.zero_grad(set_to_none=True)
    total = 0.0
    for part in batch.split(cfg["micro_pairs"]):
        inputs = examples(train, part, flags[part])
        scores = training_scores(model, bridge, cfg, inputs, arm)
        term = objective(scores, cfg, arm).mean() * (len(part) / len(batch))
        term.backward()
        total += float(term.detach())
    magnitude = torch.nn.utils.clip_grad_norm_(
        bridge.parameters(), cfg["clip_grad"], error_if_nonfinite=True
    )
    if not magnitude > 0 or not np.isfinite(total):
        raise FloatingPointError("No finite update on delivery embeddings")
    opt.step()
    return total


@torch.no_grad()
def measure(model, bridge, data, cfg, indices, arm=None):
    bridge.eval()
    values = []
    for part in indices.split(cfg["micro_pairs"]):
        inputs = examples(data, part, torch.zeros_like(part, dtype=torch.bool))
        if arm is None:
            scores = base.log_scores(model, bridge, inputs, cfg)
        else:
            scores = training_scores(model, bridge, cfg, inputs, arm)
        values.append(scores.float().cpu())
    return torch.cat(values)


def smoke(model, train, cfg):
    guard = parameter_versions(model)
    cfg0 = cfg["wiring"]
    ids = torch.arange(cfg0["pairs"])
    flags = torch.zeros(len(train["pairs"]), dtype=torch.bool)
    table, opt = initialize(model, cfg)
    before = audit.model_hash(table)

    def current():
        scores = measure(model, table, train, cfg, ids, "direct")
        return float(objective(scores.double(), cfg, "direct").mean())

    initial = current()
    for _ in range(cfg0["steps"]):
        step(model, table, train, ids, flags, cfg, opt, "direct")
    final = current()
    after = audit.model_hash(table)
    fresh, _ = initialize(model, cfg)
    if (
        not 0 <= final < initial
        or after == before
        or audit.model_hash(fresh) != before
        or guard != parameter_versions(model)
    ):
        raise ValueError("Failed table-only training or reset")
    return {
        "initial": initial,
        "final": final,
        "before": before,
        "after": after,
        "reset": True,
        "pairs": len(ids),
        "steps": cfg0["steps"],
    }


@torch.no_grad()
def probe(model, table, data, cfg):
    ids = data["audio"][:1]
    ids = ids[:, ids[0] != cfg["pad"]]
    tokens, lengths = greedy_tokens(
        model,
        ids,
        cfg["pad"],
        cfg["stops"],
        min(3, cfg["max_new_tokens"]),
        table,
        data["codes"][:1],
    )
    return tokens.cpu(), lengths.cpu()


def restore(model, path):
    record = torch.load(path, weights_only=True, map_location="cpu")
    return AffectTokens.restore(record).to(model.get_input_embeddings().weight.device)


def fit(model, train, dev, name, cfg, out):
    table, opt = initialize(model, cfg)
    before = audit.model_hash(table)
    n = len(train["pairs"])
    sample = dev_indices(dev)
    epochs, validation, training, swaps = [], [], [], []
    best = None
    path = out / f"{name}.pt"
    started = time.perf_counter()
    for epoch in range(1, cfg["epochs"] + 1):
        order = torch.randperm(n, generator=torch.Generator().manual_seed(cfg["seed"] + epoch))
        flags = (
            base.exchange(n, epoch, cfg["seed"])
            if name == "reverse"
            else torch.zeros(n, dtype=torch.bool)
        )
        swaps.append(int(flags.sum()))
        total = 0.0
        for batch in order.split(cfg["batch_pairs"]):
            total += len(batch) * step(model, table, train, batch, flags, cfg, opt, name)
        training.append(total / n)
        scores = measure(model, table, dev, cfg, sample)
        cost = float(base.objective(scores.double(), cfg).mean())
        if not np.isfinite(cost):
            raise FloatingPointError("Nonfinite validation risk")
        if best is None or cost < validation[best]:
            best = epoch - 1
            choose = table.export()
            expected = probe(model, table, dev, cfg)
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
    torch.save(choose, path)
    np.save(out / f"{name}_dev.npy", torch.stack(epochs).numpy(), allow_pickle=False)
    final = restore(model, path)
    replay = measure(model, final, dev, cfg, sample)
    error = float((replay - epochs[best]).abs().max())
    generated = probe(model, final, dev, cfg)
    if (
        not error <= audit.MAX_ERROR
        or not all(torch.equal(x, y) for x, y in zip(generated, expected, strict=True))
        or final.trainable != cfg["parameters"]
        or not torch.equal(final.export()["codes"], choose["codes"])
    ):
        raise ValueError("Changed restored development predictions")
    return {
        "epoch": best + 1,
        "validation": validation,
        "training": training,
        "swaps": swaps,
        "initial": before,
        "greedy_identical": True,
        "replay_error": error,
        "parameters": final.trainable,
        "rms": final.rms,
    }


def experiment(model, plan, manifest, root, out):
    cfg = settings(plan, manifest)
    initial = parameter_versions(model)
    frozen = audit.model_hash(model)
    train, dev = [load(root, manifest["files"][p], p, cfg) for p in ("train", "val")]
    wiring = smoke(model, train, cfg)
    arms = {}
    for arm in ARMS:
        record = fit(model, train, dev, arm, cfg, out)
        if record["initial"] != wiring["before"] or initial != parameter_versions(model):
            raise ValueError("Unmatched initial state or changed backbone")
        arms[arm] = record
    held = cross(load(root, manifest["files"]["test"], "test", cfg))
    for arm in plan["test_bank"]["conditions"]:
        if arm == "text":
            result = base.translation.evaluate(model, held, cfg, "text")
        else:
            table = restore(model, out / (("direct" if arm == "zero" else arm) + ".pt"))
            result = base.translation.evaluate(
                model, held, cfg, "constant" if arm == "zero" else "codes", table
            )
        if not all(np.isfinite(v).all() for v in result.values()):
            raise FloatingPointError("Nonfinite reply output")
        np.savez(out / f"{arm}.npz", **result)
    if parameter_versions(model) != initial or audit.model_hash(model) != frozen:
        raise ValueError("Changed frozen model")
    return {
        "wiring": wiring,
        "arms": arms,
        "frozen": frozen,
        "crosses": len(held["codes"]),
        "dev_pairs": len(dev_indices(dev)),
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
    if qa.digest(marker) != source:
        raise ValueError("Study source mismatch")
    signature = json.loads(marker.read_bytes())
    plan, stamp = configuration(root, signature, study)
    device = torch.cuda.get_device_name()
    hardware.check(signature["hardware"], device, torch.cuda.is_bf16_supported())
    if "T4" not in device or transformers.__version__ != plan["backbone"]["transformers"]:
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
        "plan": signature["design"],
        "inputs": signature["files"]["inputs.json"],
    }
    print(info, flush=True)
    model = qa.load_model(plan["backbone"], signature)
    info["load_seconds"] = time.perf_counter() - start
    info["parameters"] = sum(p.numel() for p in model.parameters())
    info.update(experiment(model, plan, stamp, root, out))
    info["outputs"] = {p.name: qa.digest(p) for p in sorted(out.iterdir())}
    info["peak_bytes"] = torch.cuda.max_memory_allocated()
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
