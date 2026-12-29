import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from inkling_duplex.acoustic_generation import _lengths
from inkling_duplex.thinking_reft import AFFECTS, ARMS, MARKERS, PromptEdit, text_ids, train_anchor

if __package__:
    from scripts import v6_action_seed_gpu as baseline
else:
    import v6_action_seed_gpu as baseline


native, qa, hardware = baseline.native, baseline.qa, baseline.hardware
STUDY = "thinking_reft_validation"
PARTS = ("train", "val")
SOURCE = (*baseline.SOURCE, "inkling_duplex/thinking_reft.py")
PROGRAMS = (*baseline.PROGRAMS, "v6_thinking_reft_gpu")
FILES = {*SOURCE, *(p + ".py" for p in PROGRAMS), "settings.json", "inputs.json",
         *(p + "_code.npz" for p in PARTS)}
OUTPUTS = (*ARMS, "context_at_mean", "zero")


def settings(plan, manifest):
    cfg = plan["training"] | plan["backbone"] | plan["decoding"] | plan["intervention"]
    if (
        plan["study"] != STUDY or plan["split"] != list(PARTS) or plan["labels"] != list(AFFECTS)
        or set(manifest) != {"design", "files", "stops"} or set(manifest["files"]) != set(PARTS)
        or any(
            set(item) != {"file", "sha", "shapes"} or item["file"] != p + "_code.npz"
            or set(item["shapes"]) != {"audio", "target", "codes", "pairs"}
            for p, item in manifest["files"].items()
        )
        or cfg["examples"] != {"train": [34, 66], "val": [9, 16]}
        or cfg["arms"] != list(ARMS) or plan["validation"]["arms"] != list(OUTPUTS)
        or (cfg["rank"], cfg["embedding_dimension"], cfg["layer"], cfg["layers"]) != (2, 1024, 16, 24)
        or cfg["parameters"] != cfg["rank"] * (2 * cfg["embedding_dimension"] + len(AFFECTS))
        or cfg["audio_start_pad_end"] != list(MARKERS) or len(set(manifest["stops"])) != 2
        or len(manifest["stops"]) != 2 or manifest["stops"][-1] != cfg["pad"]
        or cfg["method"] != "greedy" or cfg["epochs"] != 12
    ):
        raise ValueError("Changed intervention, train/validation partitions or decoder")
    return cfg | {"stops": manifest["stops"]}


def configuration(root, signature, study):
    root = root.resolve()
    hashes = signature["files"]
    if (
        study != STUDY or signature["study"] != study or set(hashes) != FILES
        or signature["trainer"] != hashes[Path(__file__).name]
        or signature["design"] != hashes["settings.json"]
        or any((root / k).resolve() != root / k or qa.digest(root / k) != v for k, v in hashes.items())
    ):
        raise ValueError("Changed worker or unexpected files")
    plan = json.loads((root / "settings.json").read_bytes())
    manifest = json.loads((root / "inputs.json").read_bytes())
    if plan["worker_pins"] != {k: v for k, v in hashes.items() if k.endswith(".py")}:
        raise ValueError("Worker differs from preregistered source")
    settings(plan, manifest)
    if manifest["design"] != signature["design"] or any(
        manifest["files"][p]["sha"] != hashes[p + "_code.npz"] for p in PARTS
    ):
        raise ValueError("Changed anonymous token files")
    return plan, manifest


def language(root, manifest, part, cfg):
    if part not in PARTS:
        raise ValueError("Train and validation only")
    items = native.load(root, manifest["files"][part], part, cfg)
    items["audio"] = text_ids(items["audio"], cfg["pad"])
    n, pairs = cfg["examples"][part]
    native.validate_pairs(items, n, pairs)
    if set(items["codes"].tolist()) != set(range(len(AFFECTS))):
        raise ValueError("Missing delivery codes")
    return items


def alignment(items):
    return {
        "codes": torch.bincount(items["codes"], minlength=len(AFFECTS)).tolist(),
        "pairs": len(items["pairs"]),
        "text_and_targets": native.audit.hash_tensors(sorted(items.items())),
    }


def new_edit(model, cfg, arm, anchor):
    edit = PromptEdit(arm, cfg["layer"], cfg["pad"], anchor, cfg["rank"], cfg["seed"])
    edit.to(model.get_input_embeddings().weight.device)
    if sum(p.numel() for p in edit.parameters() if p.requires_grad) != cfg["parameters"]:
        raise ValueError("Unexpected trainable count")
    return edit


def fit(model, edit, train, cfg, path):
    opt = native.base.optimizer_for(edit, cfg)
    n = len(train["pairs"])
    method = "reverse" if edit.arm == "exchange" else "direct"
    losses, swaps = [], []
    with edit.attached(model) as trace:
        for epoch in range(1, cfg["epochs"] + 1):
            order = torch.randperm(n, generator=torch.Generator().manual_seed(cfg["seed"] + epoch))
            flags = (
                native.base.exchange(n, epoch, cfg["seed"])
                if edit.arm == "exchange"
                else torch.zeros(n, dtype=torch.bool)
            )
            swaps.append(int(flags.sum()))
            total = 0.0
            for batch in order.split(cfg["batch_pairs"]):
                total += len(batch) * native.step(model, edit, train, batch, flags, cfg, opt, method)
            losses.append(total / n)
            print(edit.arm, epoch, round(losses[-1], 6), flush=True)
    final_positions = _lengths(train["audio"], cfg["pad"]) - 1
    expected_positions = 2 * int(final_positions[train["pairs"]].sum()) * cfg["epochs"]
    if (
        trace["teacher"] != 4 * n * cfg["epochs"] or trace["teacher_positions"] != expected_positions
        or trace["greedy"] or trace["bypass"] or trace["cached"]
    ):
        raise ValueError("Incomplete training intervention")
    torch.save({k: v.detach().cpu() for k, v in edit.state_dict().items()}, path)
    final = new_edit(model, cfg, edit.arm, edit.anchor)
    final.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"), strict=True)
    digest = native.audit.model_hash(final)
    if digest != native.audit.model_hash(edit) or not torch.equal(final.anchor, edit.anchor):
        raise ValueError("Changed reloaded intervention")
    return final, {"training": losses, "swaps": swaps, "positions": trace, "trained": digest}


class Unmodified(torch.nn.Module):
    def inject(self, ids, embeddings, slots, zero):
        return embeddings


def interaction(deltas):
    first, second = deltas
    difference = second - first
    return float((difference[1:] - difference[:1]).square().mean().sqrt())


def evaluate(model, edit, panels, cfg, bypass=False):
    deltas = []

    def observe(module, args, output):
        if module.cached_batch:
            deltas.append(output.detach())

    with edit.attached(model) as trace, edit.register_forward_hook(observe):
        result = baseline.evaluate(model, edit, panels, cfg, bypass)
    expected = dict.fromkeys(trace, 0)
    for panel, lengths in zip(panels, result["lengths"], strict=True):
        rows, targets = panel["candidates"].shape[:2]
        positions = int((_lengths(panel["audio"], cfg["pad"]) - 1).sum())
        expected["greedy"] += rows
        expected["teacher"] += rows * targets
        expected["greedy_positions"] += positions
        expected["teacher_positions"] += positions * targets
        expected["cached"] += rows * (int(lengths.max()) - 1)
    if bypass:
        expected["bypass"] = expected["teacher"] + expected["greedy"]
    if trace != expected or not np.isfinite(result["logp"]).all():
        raise ValueError("Incorrect prompt positions or nonfinite grid")
    effect = None if bypass else interaction(deltas)
    return result, trace, effect


def verify_zero(reference, zero):
    error = float(np.max(np.abs(reference["logp"] - zero["logp"])))
    if not error <= native.audit.MAX_ERROR or any(
        not np.array_equal(reference[k], zero[k]) for k in ("generated", "lengths")
    ):
        raise ValueError("Disabled intervention changed the text baseline")
    return {"greedy_identical": True, "max_logp_error": error}


def wiring(model, train, cfg, anchor):
    edit = new_edit(model, cfg, "context", anchor)
    initial = native.audit.model_hash(edit)
    spec = cfg["wiring"]
    picks = torch.arange(spec["pairs"])
    flags = torch.zeros(len(train["pairs"]), dtype=torch.bool)
    opt = native.base.optimizer_for(edit, cfg)

    def risk():
        scores = native.measure(model, edit, train, cfg, picks, "direct")
        return float(native.objective(scores.double(), cfg, "direct").mean())

    with edit.attached(model):
        start = risk()
        for _ in range(spec["steps"]):
            native.step(model, edit, train, picks, flags, cfg, opt, "direct")
        end = risk()
    if not 0 <= end < start or native.audit.model_hash(edit) == initial:
        raise ValueError("Train-only intervention wiring failed")
    return {"before": initial, "initial": start, "final": end, **spec}


def experiment(model, plan, manifest, root, out):
    cfg = settings(plan, manifest)
    versions, frozen = native.parameter_versions(model), native.audit.model_hash(model)
    if (
        len(model.model.layers) != cfg["layers"]
        or model.get_input_embeddings().weight.shape[1] != cfg["embedding_dimension"]
    ):
        raise ValueError("Changed decoder layout")
    train = language(root, manifest, "train", cfg)
    prompts = train["audio"][train["codes"] == 0]
    if len(prompts) != plan["cohort"]["train"]["scripts"]:
        raise ValueError("Expected one anchor row per training script")
    anchor = train_anchor(model, cfg["layer"], prompts, cfg["pad"])
    checks = wiring(model, train, cfg, anchor)
    edits, trials = {}, {}
    for arm in ARMS:
        edit = new_edit(model, cfg, arm, anchor)
        if native.audit.model_hash(edit) != checks["before"]:
            raise ValueError("Unmatched initial state")
        edits[arm], trials[arm] = fit(model, edit, train, cfg, out / f"{arm}.pt")
        if versions != native.parameter_versions(model) or trials[arm]["trained"] == checks["before"]:
            raise ValueError("Unexpected parameter update")
    dev = language(root, manifest, "val", cfg)
    panels = baseline.scenarios(dev)
    seen = {tuple(ids[ids != cfg["pad"]].tolist()) for ids in prompts}
    validation = {tuple(row[row != cfg["pad"]].tolist()) for row in dev["audio"]}
    if len(panels) != plan["cohort"]["val"]["scripts"] or seen & validation:
        raise ValueError("Overlapping prompts or unexpected validation coverage")
    edits["context_at_mean"] = new_edit(model, cfg, "shift", anchor)
    edits["context_at_mean"].load_state_dict(edits["context"].state_dict(), strict=True)
    reference = baseline.evaluate(model, Unmodified(), panels, cfg, False)
    edits["zero"] = edits["context"]
    positions, effects = {}, {}
    for name in OUTPUTS:
        grid, positions[name], effects[name] = evaluate(model, edits[name], panels, cfg, name == "zero")
        if name == "zero":
            fallback = verify_zero(reference, grid)
        np.savez(out / f"{name}.npz", **grid)
    if native.parameter_versions(model) != versions or native.audit.model_hash(model) != frozen:
        raise ValueError("Backbone changed")
    return {
        "arms": trials, "frozen": frozen, "wiring": checks, "zero": fallback,
        "positions": positions, "interaction_rms": effects, "crosses": len(panels) * len(AFFECTS),
        "alignment": {"train": alignment(train), "val": alignment(dev)},
        "trainable": {name: p.numel() for name, p in edits["context"].named_parameters()},
        "anchor": native.audit.hash_tensors([("train_mean", anchor)]),
    }


def run(job, study, source, root, out):
    os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
                      HF_HUB_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false")
    import transformers

    start = time.perf_counter()
    marker = root / "source.json"
    if qa.digest(marker) != source:
        raise ValueError("Unmatched source receipt")
    signature = json.loads(marker.read_bytes())
    plan, manifest = configuration(root, signature, study)
    device = torch.cuda.get_device_name()
    hardware.check(signature["hardware"], device, torch.cuda.is_bf16_supported())
    if "T4" not in device or transformers.__version__ != plan["backbone"]["transformers"]:
        raise ValueError("Unmatched decoder environment")
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Prior intervention outputs")
    model = qa.load_model(plan["backbone"], signature)
    info = {
        "job": job, "study": study, "source": source, "plan": signature["design"],
        "inputs": signature["files"]["inputs.json"], "hardware": signature["hardware"],
        "device": device, "load_seconds": time.perf_counter() - start,
        "versions": {"transformers": transformers.__version__, "torch": str(torch.__version__)},
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    info.update(experiment(model, plan, manifest, root, out))
    info["outputs"] = {p.name: qa.digest(p) for p in sorted(out.iterdir())}
    info["peak_bytes"] = torch.cuda.max_memory_allocated()
    info["seconds"] = time.perf_counter() - start
    (out / "complete.json").write_text(json.dumps(info, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print("complete", job, round(info["seconds"], 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    parser.add_argument("--study", required=True)
    parser.add_argument("--source", required=True)
    args = parser.parse_args()
    run(args.job, args.study, args.source, Path("/content"), Path("/content/results"))
