import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from inkling_duplex import speech_centroids as acoustic
from inkling_duplex.speech_prompt import RADIUS, VARIANTS, SpeechPrompt

if __package__:
    from scripts import v6_context_reply_gpu as context
    from scripts import v6_native_code_gpu as native
else:
    import v6_context_reply_gpu as context
    import v6_native_code_gpu as native

STUDY = "speech_prompt_transfer"
EXTRA = {
    "transfer.json",
    "adapters.json",
    context.ARCHIVE,
    "centroids.npy",
    "centroids_inputs.json",
}
qa = native.qa
audit = native.audit


def conditions(plan):
    bank = plan["test_bank"]
    expected = [*VARIANTS, "initial", "zero", "text"]
    if (
        plan["study"] != STUDY
        or plan["primary"] != "wf_gated"
        or bank["conditions"] != expected
        or bank["codes"] != acoustic.TONES
        or bank["rows"] != 3
        or tuple(plan["labels"]) != acoustic.LABELS
        or acoustic.LABELS != native.AFFECTS
        or acoustic.BINS != native.SLOTS
    ):
        raise ValueError("Changed speech prompt comparison")
    return expected


def settings(plan, base, manifest):
    conditions(plan)
    old = native.settings(base, manifest)
    cfg = old | plan["training"]
    if (
        plan["backbone"] != base["backbone"]
        or plan["decoding"] != base["decoding"]
        or cfg["examples"] != old["examples"]
        or set(cfg["arms"]) != set(VARIANTS)
        or cfg["parameters"] != acoustic.TONES * cfg["embedding_dimension"]
        or cfg["shared"] != cfg["embedding_dimension"]
        or cfg["radius"] != RADIUS
        or cfg["optimizer"] != "AdamW"
        or cfg["epochs"] <= 0
        or not 0 < cfg["lr"] < 1
        or not 0 < cfg["micro_pairs"] <= cfg["batch_pairs"]
        or cfg["wiring"]["pairs"] > cfg["examples"]["train"][1]
        or cfg["prompts"] != plan["test_bank"]["rows"]
    ):
        raise ValueError("Changed frozen decoder or training contract")
    return cfg


def configuration(root, signature, study):
    files = signature["files"]
    if (
        study != STUDY
        or signature["study"] != study
        or signature["trainer"] != files[Path(__file__).name]
        or not EXTRA <= files.keys()
        or any(
            (root / k).is_symlink() or Path(k).is_absolute() or ".." in Path(k).parts for k in files
        )
        or any(qa.digest(root / k) != files[k] for k in EXTRA)
        or signature["design"] != files["transfer.json"]
    ):
        raise ValueError("Changed transfer payload")
    plan, adapter, centers = [
        json.loads((root / k).read_bytes())
        for k in ("transfer.json", "adapters.json", "centroids_inputs.json")
    ]
    pins = plan["pins"]
    if (
        files[context.ARCHIVE] != plan["ancestor_sha"]
        or files["centroids.npy"] != centers["table"]["sha"]
        or centers["table"]["file"] != "centroids.npy"
        or centers["table"]["shape"] != [acoustic.TONES, acoustic.BINS, acoustic.SIZE]
        or any(
            files[k] != pins["experiments/encoder_v6/" + name + ".json"]
            for k, name in (
                ("inputs.json", "native_code_inputs"),
                ("adapters.json", "reply_lora_plan"),
                ("centroids_inputs.json", "speech_centroids_inputs"),
            )
        )
    ):
        raise ValueError("Unmatched acoustic parents")
    parent = {
        "files": {k: v for k, v in files.items() if k not in EXTRA},
        "study": native.STUDY,
        "trainer": files["v6_native_code_gpu.py"],
        "design": pins["experiments/encoder_v6/native_code_plan.json"],
    }
    base, manifest = native.configuration(root, parent, native.STUDY)
    cfg = settings(plan, base, manifest)
    return plan, adapter, manifest, cfg


@torch.no_grad()
def project(model, bridge, centroids):
    acoustic.check(centroids)
    weights = model.get_input_embeddings().weight
    prior = bridge(centroids.to(weights.device))
    if (
        prior.shape != (acoustic.TONES, acoustic.BINS, weights.shape[1])
        or not torch.isfinite(prior).all()
    ):
        raise ValueError("Malformed projected speech templates")
    return prior.detach().float().clone()


def table_hash(layer):
    return audit.hash_tensors(layer.state_dict().items())


def smoke(model, source, train, cfg):
    guard = native.parameter_versions(model)
    ids = torch.arange(cfg["wiring"]["pairs"])
    flags = torch.zeros(len(train["pairs"]), dtype=torch.bool)
    table = SpeechPrompt(source, "transfer")
    opt = native.base.optimizer_for(table, cfg)
    before = table_hash(table)

    def objective():
        scores = native.measure(model, table, train, cfg, ids, "direct")
        return float(native.objective(scores.double(), cfg, "direct").mean())

    initial = objective()
    for _ in range(cfg["wiring"]["steps"]):
        native.step(model, table, train, ids, flags, cfg, opt, "direct")
    final = objective()
    after = table_hash(table)
    fresh = SpeechPrompt(source, "transfer")
    if (
        not 0 <= final < initial
        or not np.isfinite(initial)
        or after == before
        or table_hash(fresh) != before
        or not torch.equal(source, fresh.values())
        or guard != native.parameter_versions(model)
    ):
        raise ValueError("Failed prompt-only training or reset")
    return {
        "initial": initial,
        "final": final,
        "before": before,
        "after": after,
        "pairs": len(ids),
        "steps": cfg["wiring"]["steps"],
        "reset": True,
    }


def restore(root, source, name):
    if name not in VARIANTS:
        raise ValueError("Unknown speech prompt")
    record = torch.load(root / f"{name}.pt", map_location=source.device, weights_only=True)
    result = SpeechPrompt.restore(record)
    if result.variant != name or not torch.equal(result.source, source):
        raise ValueError("Variant or acoustic initialization changed")
    return result


@torch.no_grad()
def compare_reductions(model, chosen, device, dev, cfg, sample, scores, slots):
    original = SpeechPrompt.restore(chosen).to(device)
    other = original.values().cpu()
    replay = native.measure(model, original, dev, cfg, sample)
    print(
        "cpu_restore",
        chosen["variant"],
        "changed_half",
        int(torch.count_nonzero(slots.half() != other.half())),
        "max_slot",
        float((other - slots).abs().max()),
        "max_dev",
        float((replay - scores).abs().max()),
        flush=True,
    )


def fit(model, source, train, dev, name, cfg, out):
    table = SpeechPrompt(source, name)
    opt = native.base.optimizer_for(table, cfg)
    before = table_hash(table)
    mode = name if name in ("reverse", "uniform") else "direct"
    n = len(train["pairs"])
    sample = native.dev_indices(dev)
    epochs, validation, training, swaps = [], [], [], []
    best = None
    started = time.perf_counter()
    for epoch in range(cfg["epochs"] + 1):
        if epoch:
            order = torch.randperm(n, generator=torch.Generator().manual_seed(cfg["seed"] + epoch))
            flags = (
                native.base.exchange(n, epoch, cfg["seed"])
                if mode == "reverse"
                else torch.zeros(n, dtype=torch.bool)
            )
            total = 0.0
            for batch in order.split(cfg["batch_pairs"]):
                total += len(batch) * native.step(model, table, train, batch, flags, cfg, opt, mode)
            training.append(total / n)
            swaps.append(int(flags.sum()))
        scores = native.measure(model, table, dev, cfg, sample)
        cost = float(native.base.objective(scores.double(), cfg).mean())
        if not np.isfinite(cost):
            raise FloatingPointError("Nonfinite development objective")
        if best is None or cost < validation[best]:
            best = epoch
            chosen = table.export()
            expected_slots = table.values().detach().cpu().clone()
            expected = native.probe(model, table, dev, cfg)
        epochs.append(scores)
        validation.append(cost)
        print(
            name, epoch, round(cost, 7), best, round(time.perf_counter() - started, 1), flush=True
        )
    torch.save(chosen, out / f"{name}.pt")
    np.save(out / f"{name}_dev.npy", torch.stack(epochs).numpy(), allow_pickle=False)
    final = restore(out, source, name)
    actual = final.values().detach().cpu()
    if not torch.equal(actual, expected_slots):
        raise ValueError("Changed selected prompt values")
    np.save(out / f"{name}_slots.npy", actual.numpy(), allow_pickle=False)
    if source.is_cuda:
        compare_reductions(
            model, chosen, source.device, dev, cfg, sample, epochs[best], expected_slots
        )
    replay = native.measure(model, final, dev, cfg, sample)
    error = float((replay - epochs[best]).abs().max())
    generated = native.probe(model, final, dev, cfg)
    if not error <= audit.MAX_ERROR:
        raise ValueError(f"Restored speech prompt development error {error}")
    if not all(torch.equal(x, y) for x, y in zip(generated, expected, strict=True)):
        raise ValueError("Restored speech prompt changed greedy tokens")
    if final.trainable != cfg["shared" if name == "shared" else "parameters"]:
        raise ValueError("Restored speech prompt parameter count changed")
    if not torch.equal(final.export()["delta"], chosen["delta"]):
        raise ValueError("Restored speech prompt residual changed")
    return {
        "epoch": best,
        "validation": validation,
        "training": training,
        "swaps": swaps,
        "initial": before,
        "selected": table_hash(final),
        "slots": audit.hash_tensors([("slots", actual)]),
        "greedy_identical": True,
        "replay_error": error,
        "parameters": final.trainable,
    }


@torch.no_grad()
def evaluate(model, source, held, cfg, name, out):
    if name == "text":
        return native.base.translation.evaluate(model, held, cfg, "text")
    if name in ("initial", "zero"):
        table = SpeechPrompt(source, "transfer").eval()
    else:
        table = restore(out, source, name)
    return native.base.translation.evaluate(
        model, held, cfg, "constant" if name == "zero" else "codes", table
    )


def experiment(model, packed, root, out):
    plan, adapter, manifest, cfg = packed
    kinds = [block.block_type for block in model.model.layers]
    if (
        model.training
        or kinds
        != (["linear_attention"] * 3 + ["full_attention"]) * adapter["studies"]["small"]["full"]
    ):
        raise ValueError("Unexpected transformer architecture")
    joint = context.tuning.Joint.restore(
        model, adapter["train"], root / context.ARCHIVE
    ).requires_grad_(False)
    before = context.frozen_state(model, joint)
    train, dev = [
        native.load(root, manifest["files"][part], part, cfg) for part in ("train", "val")
    ]
    centroids = torch.from_numpy(np.load(root / "centroids.npy", allow_pickle=False))
    source = project(model, joint.bridge, centroids)
    guards = native.parameter_versions(model)
    arms = {}
    with joint.adapters.connected(model):
        wiring = smoke(model, source, train, cfg)
        for name in VARIANTS:
            record = fit(model, source, train, dev, name, cfg, out)
            if (
                native.parameter_versions(model) != guards
                or (name != "shared" and record["initial"] != wiring["before"])
                or not torch.equal(source, project(model, joint.bridge, centroids))
            ):
                raise ValueError("Unmatched speech prompt initialization or changed decoder")
            arms[name] = record
        held = native.cross(native.load(root, manifest["files"]["test"], "test", cfg))
        for name in conditions(plan):
            result = evaluate(model, source, held, cfg, name, out)
            if not all(np.isfinite(v).all() for v in result.values()):
                raise FloatingPointError("Nonfinite speech response")
            np.savez(out / f"{name}.npz", **result)
    if before != context.frozen_state(model, joint) or guards != native.parameter_versions(model):
        raise ValueError("Changed frozen decoder, adapter or speech bridge")
    return {
        "wiring": wiring,
        "arms": arms,
        "unchanged": before,
        "targets": joint.adapters.names,
        "layout": kinds,
        "crosses": len(held["codes"]),
        "dev_pairs": len(native.dev_indices(dev)),
        "basis": audit.hash_tensors([("source", source)]),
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
    packed = configuration(root, signature, study)
    plan = packed[0]
    device = torch.cuda.get_device_name()
    native.hardware.check(signature["hardware"], device, torch.cuda.is_bf16_supported())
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
    info.update(experiment(model, packed, root, out))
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
