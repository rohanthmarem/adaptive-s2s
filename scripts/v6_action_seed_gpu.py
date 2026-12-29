import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from inkling_duplex import action_seed as seeds
from inkling_duplex.acoustic_generation import greedy_tokens, sequence_log_probabilities

if __package__:
    from scripts import v6_native_code_gpu as native
else:
    import v6_native_code_gpu as native

qa = native.qa
hardware = native.hardware
STUDY = "action_seed_validation"
PARTS = ("train", "val")
SOURCE = (
    "adaptive_s2s/audio_hnet.py",
    "adaptive_s2s/utterance_tokens.py",
    "inkling_duplex/qwen_audio_bridge.py",
    "inkling_duplex/acoustic_generation.py",
    "inkling_duplex/utterance_bridge.py",
    "inkling_duplex/timed_bridge.py",
    "inkling_duplex/affect_tokens.py",
    "inkling_duplex/action_seed.py",
)
PROGRAMS = (
    "v6_contrast_loss",
    "v6_decoder_device",
    "v6_prosem_qwen_gpu",
    "v6_reply_gpu",
    "v6_reply_reduction",
    "v6_translate_gpu",
    "v6_native_code_gpu",
    "v6_action_seed_gpu",
)
FILES = {
    *SOURCE,
    *(p + ".py" for p in PROGRAMS),
    "settings.json",
    "initial.npz",
    "inputs.json",
    *(p + "_code.npz" for p in PARTS),
}

OUTPUTS = (*seeds.ARMS, "untrained", "zero")


def settings(plan, manifest):
    if set(plan) != {"study", "labels", "training", "backbone", "decoding", "rotate"}:
        raise ValueError("Unexpected configuration")
    cfg = plan["training"] | plan["backbone"] | plan["decoding"]
    stops = manifest["stops"]
    if (
        plan["study"] != STUDY
        or plan["labels"] != list(seeds.AFFECTS)
        or set(manifest["files"]) != set(PARTS)
        or set(cfg["examples"]) != set(PARTS)
        or plan["rotate"] != [1, 2, 3, 4, 0]
        or cfg["arms"] != list(seeds.ARMS)
        or cfg["parameters"] != len(seeds.AFFECTS) * seeds.SLOTS * cfg["embedding_dimension"]
        or cfg["audio_start_pad_end"] != [248070, 248076, 248071]
        or len(stops) != 2
        or stops[0] == stops[1]
        or cfg["pad"] != stops[-1]
        or cfg["epochs"] <= 0
        or cfg["batch"] < len(seeds.AFFECTS)
        or not 0 < cfg["micro_pairs"] <= cfg["batch_pairs"]
        or cfg["method"] != "greedy"
    ):
        raise ValueError("Unexpected decoder, validation splits or response table")
    return cfg | {"rotate": plan["rotate"], "stops": stops}


def configuration(root, signature, study):
    hashes = signature["files"]
    if (
        set(hashes) != FILES
        or study != STUDY
        or signature["study"] != STUDY
        or signature["trainer"] != hashes[Path(__file__).name]
        or any(
            Path(k).is_absolute() or ".." in Path(k).parts or qa.digest(root / k) != v
            for k, v in hashes.items()
        )
    ):
        raise ValueError("Changed training payload")
    plan = json.loads((root / "settings.json").read_bytes())
    manifest = json.loads((root / "inputs.json").read_bytes())
    if (
        set(manifest) != {"design", "files", "stops", "initial"}
        or manifest["design"] != signature["design"]
        or manifest["initial"]["sha"] != hashes["initial.npz"]
        or set(manifest["files"]) != set(PARTS)
        or any(manifest["files"][p]["sha"] != hashes[p + "_code.npz"] for p in PARTS)
    ):
        raise ValueError("Changed numeric inputs")
    settings(plan, manifest)
    return plan, manifest


def scenarios(data):
    if set(data) != {"audio", "target", "codes", "pairs"}:
        raise ValueError("Unexpected development fields")
    n = len(data["codes"])
    if not n or len(data["target"]) != n or len(data["audio"]) != n:
        raise ValueError("Unmatched scripts or references")
    native.validate_pairs(data, n, len(data["pairs"]))
    codes = torch.arange(len(seeds.AFFECTS))
    starts = torch.where(data["codes"] == 0)[0].tolist()
    banks = []
    for first, end in zip(starts, starts[1:] + [n], strict=True):
        prompts = data["audio"][first:end]
        if not (prompts == prompts[0]).all():
            raise ValueError("Interleaved scenarios")
        banks.append(
            {
                "audio": prompts[:1].expand(len(codes), -1),
                "candidates": data["target"][first:end].expand(len(codes), -1, -1),
                "codes": codes,
            }
        )
    return banks


def initialize(model, bank, name, cfg):
    weights = model.get_input_embeddings().weight
    if weights.shape[1] != cfg["embedding_dimension"]:
        raise ValueError("Incorrect embedding width")
    return seeds.table(weights, bank, name, cfg["rotate"], cfg["seed"])


def wiring(model, bank, train, cfg):
    versions = native.parameter_versions(model)
    spec = cfg["wiring"]
    picks = torch.arange(spec["pairs"])
    keep = torch.zeros(len(train["pairs"]), dtype=torch.bool)
    table = initialize(model, bank, "action", cfg)
    opt = native.base.optimizer_for(table, cfg)
    before = native.audit.model_hash(table)

    def risk():
        scores = native.measure(model, table, train, cfg, picks, "direct")
        return float(native.objective(scores.double(), cfg, "direct").mean())

    initial = risk()
    for _ in range(spec["steps"]):
        native.step(model, table, train, picks, keep, cfg, opt, "direct")
    final = risk()
    after = native.audit.model_hash(table)
    if (
        not 0 <= final < initial
        or before == after
        or versions != native.parameter_versions(model)
        or native.audit.model_hash(initialize(model, bank, "action", cfg)) != before
    ):
        raise ValueError("Failed supervision or table reset")
    return {
        "before": before,
        "after": after,
        "initial": initial,
        "final": final,
        "steps": spec["steps"],
        "pairs": len(picks),
        "reset": True,
    }


def fit(model, train, dev, name, cfg, out, bank):
    table = initialize(model, bank, name, cfg)
    opt = native.base.optimizer_for(table, cfg)
    method = "reverse" if name == "exchange" else "direct"
    before = native.audit.model_hash(table)
    n = len(train["pairs"])
    sample = native.dev_indices(dev)
    epochs, validation, training, swaps = [], [], [], []
    best = None
    path = out / f"{name}.pt"
    started = time.perf_counter()
    for epoch in range(1, cfg["epochs"] + 1):
        order = torch.randperm(n, generator=torch.Generator().manual_seed(cfg["seed"] + epoch))
        flags = (
            native.base.exchange(n, epoch, cfg["seed"])
            if name == "exchange"
            else torch.zeros(n, dtype=torch.bool)
        )
        swaps.append(int(flags.sum()))
        total = 0.0
        for batch in order.split(cfg["batch_pairs"]):
            total += len(batch) * native.step(model, table, train, batch, flags, cfg, opt, method)
        training.append(total / n)
        scores = native.measure(model, table, dev, cfg, sample)
        cost = float(native.base.objective(scores.double(), cfg).mean())
        if not np.isfinite(cost):
            raise FloatingPointError("Nonfinite validation risk")
        if best is None or cost < validation[best]:
            best = epoch - 1
            choose = table.export()
            expected = native.probe(model, table, dev, cfg)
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
    final = native.restore(model, path)
    replay = native.measure(model, final, dev, cfg, sample)
    error = float((replay - epochs[best]).abs().max())
    generated = native.probe(model, final, dev, cfg)
    if (
        not error <= native.audit.MAX_ERROR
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


@torch.no_grad()
def evaluate(model, table, banks, cfg, zero):
    table.eval()
    tokens = []
    lengths = []
    scores = []
    for panel in banks:
        ids = panel["audio"]
        codes = panel["codes"]
        prompts = ids[:, ids[0] != cfg["pad"]]
        words, size = greedy_tokens(
            model, prompts, cfg["pad"], cfg["stops"], cfg["max_new_tokens"], table, codes, zero
        )
        tokens.append(words.cpu().numpy().astype(np.int32))
        lengths.append(size.cpu().numpy().astype(np.int32))
        choices = panel["candidates"]
        grid = torch.empty(choices.shape[:2], dtype=torch.float32)
        for col in range(choices.shape[1]):
            grid[:, col] = sequence_log_probabilities(
                model,
                ids,
                choices[:, col],
                cfg["pad"],
                table,
                codes,
                zero,
                chunk=cfg["vocab_chunk"],
            ).cpu()
        scores.append(grid.numpy())
    return {
        "generated": np.stack(tokens),
        "lengths": np.stack(lengths),
        "logp": np.concatenate(scores, axis=1),
    }


def read_bank(root, meta):
    path = root / "initial.npz"
    if meta["file"] != path.name or qa.digest(path) != meta["sha"]:
        raise ValueError("Wrong initialization checksum")
    arrays = qa.verified(path, meta["sha"])
    if set(arrays) != {"ids"} or {"ids": list(arrays["ids"].shape)} != meta["shapes"]:
        raise ValueError("Changed initialization shapes")
    return torch.from_numpy(arrays["ids"])


def experiment(model, plan, manifest, root, out):
    cfg = settings(plan, manifest)
    initial = native.parameter_versions(model)
    bank = read_bank(root, manifest["initial"])
    frozen = native.audit.model_hash(model)
    train, dev = [native.load(root, manifest["files"][part], part, cfg) for part in PARTS]
    panels = scenarios(dev)
    checks = wiring(model, bank, train, cfg)
    trials = {}
    for arm in seeds.ARMS:
        info = fit(model, train, dev, arm, cfg, out, bank)
        if initial != native.parameter_versions(model) or (arm in ("action", "exchange")) != (
            info["initial"] == checks["before"]
        ):
            raise ValueError("Changed language model or initial assignment")
        trials[arm] = info
    if len({v["initial"] for v in trials.values()}) != len(trials) - 1:
        raise ValueError("Duplicate control initialization")
    for arm in OUTPUTS:
        table = (
            native.restore(model, out / f"{arm}.pt")
            if arm in seeds.ARMS
            else initialize(model, bank, "action", cfg)
        )
        result = evaluate(model, table, panels, cfg, arm == "zero")
        if not all(np.isfinite(v).all() for v in result.values()):
            raise FloatingPointError("Nonfinite validation grid")
        np.savez(out / f"{arm}.npz", **result)
    if initial != native.parameter_versions(model) or native.audit.model_hash(model) != frozen:
        raise ValueError("Frozen model changed")
    return {
        "arms": trials,
        "wiring": checks,
        "frozen": frozen,
        "crosses": len(panels) * len(seeds.AFFECTS),
        "dev_pairs": len(native.dev_indices(dev)),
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
