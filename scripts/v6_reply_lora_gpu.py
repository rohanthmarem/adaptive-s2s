import argparse
import json
import os
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn

from inkling_duplex.reply_lora import ReplyAdapters
from inkling_duplex.timed_bridge import TimedBridge

if __package__:
    from scripts import v6_decoder_scale_gpu as decoder
    from scripts import v6_reply_gpu as gpu
    from scripts import v6_reply_reduction as audit
else:
    import v6_decoder_scale_gpu as decoder
    import v6_reply_gpu as gpu
    import v6_reply_reduction as audit


class Joint(nn.Module):
    def __init__(self, bridge, model, options):
        super().__init__()
        self.bridge = bridge
        self.adapters = ReplyAdapters(model, options)

    def inject(self, ids, embeddings, slots, zero):
        return self.bridge.inject(ids, embeddings, slots, zero)

    def export(self):
        return {"bridge": self.bridge.export(), "adapters": self.adapters.export()}

    @classmethod
    def restore(cls, model, options, path):
        state = torch.load(path, weights_only=True, map_location="cpu")
        bridge = TimedBridge.restore(state["bridge"]).to(model.get_input_embeddings().weight.device)
        joint = cls(bridge, model, options)
        joint.adapters.load_export(state["adapters"])
        return joint.eval()


def prepare(model, data, arm, cfg, options):
    joint = Joint(gpu.initialize(model, data, cfg, arm), model, options)
    if not options["weight_decay"] == cfg["weight_decay"] or options["seed"] != cfg["seed"]:
        raise ValueError("Unexpected optimizer settings")
    optimizer = torch.optim.AdamW(
        [
            {"params": joint.bridge.parameters(), "lr": cfg["lr"]},
            {"params": joint.adapters.parameters(), "lr": options["lr"]},
        ],
        weight_decay=cfg["weight_decay"],
    )
    return joint, optimizer


def smoke(model, train, cfg, options):
    arm = "paired"
    joint, optimizer = prepare(model, train, arm, cfg, options)
    indices = torch.arange(cfg["wiring"]["pairs"])
    swap = torch.zeros_like(indices, dtype=torch.bool)

    def outputs():
        return gpu.paired_predictions(model, joint, train, arm, cfg, indices)

    answers = gpu.examples(train, indices, arm, swap)[1]

    def readout():
        return audit.trace(model.get_output_embeddings(), answers, cfg["pad"], outputs)

    body = audit.model_hash(model)
    start_bridge = audit.hash_tensors(joint.bridge.state_dict().items())
    control = readout()
    with joint.adapters.connected(model):
        zero = audit.compare(control, readout(), "zero")
        start = float(gpu.objective(control.raw, cfg).mean())
        for _ in range(cfg["wiring"]["steps"]):
            gpu.train_step(model, joint, train, indices, swap, arm, cfg, optimizer)
        end = float(gpu.objective(outputs(), cfg).mean())
        coverage = joint.adapters.coverage()
        if (
            not all(coverage)
            or not end < start
            or any(p.grad is not None for p in model.parameters())
        ):
            raise ValueError("Projection or full-block adapter wiring failure")
    joint.bridge.load_state_dict(gpu.initialize(model, train, cfg, arm).state_dict())
    if start_bridge != audit.hash_tensors(joint.bridge.state_dict().items()):
        raise ValueError("Projection initialization changed")
    if body != audit.model_hash(model):
        raise ValueError("Frozen parameters changed")
    disabled = audit.compare(control, readout(), "disabled")
    print("wiring", start, end, len(coverage), flush=True)
    return {
        "initial": start,
        "final": end,
        "arm": arm,
        "gradient_paths": len(coverage),
        "exact_disable": True,
        "body": body,
        "bridge": start_bridge,
        "legacy_exact": zero["legacy_exact"] and disabled["legacy_exact"],
        "checks": {"zero": zero, "disabled": disabled},
    }


def fit(model, train, dev, arm, cfg, options, path):
    joint, optimizer = prepare(model, train, arm, cfg, options)
    count = len(train["pairs"])
    epochs, validation, training, swaps = [], [], [], []
    best = None
    state = None
    started = time.perf_counter()
    with joint.adapters.connected(model):
        for epoch in range(1, cfg["epochs"] + 1):
            order = torch.randperm(
                count, generator=torch.Generator().manual_seed(cfg["seed"] + epoch)
            )
            swap = gpu.exchange(count, epoch, cfg["seed"])
            swaps.append(int(swap.sum()) if gpu.ARMS[arm][1] == "randomized" else 0)
            total = 0.0
            for batch in order.split(cfg["batch_pairs"]):
                total += len(batch) * gpu.train_step(
                    model, joint, train, batch, swap, arm, cfg, optimizer
                )
            if not all(joint.adapters.coverage()):
                raise ValueError("Training did not reach every projection")
            scores = gpu.paired_predictions(model, joint, dev, arm, cfg)
            cost = float(gpu.objective(scores.double(), cfg).mean())
            if best is None or cost < validation[best]:
                best = epoch - 1
                state = joint.export()
            epochs.append(scores)
            validation.append(cost)
            training.append(total / count)
            print(
                arm,
                epoch,
                round(training[-1], 6),
                round(cost, 6),
                best + 1,
                round(time.perf_counter() - started, 1),
                flush=True,
            )
    torch.save(state, path)
    stats = {
        "epoch": best + 1,
        "training": training,
        "validation": validation,
        "swaps": swaps,
        "parameters": sum(p.numel() for p in joint.parameters()),
        "projection": joint.bridge.trainable,
        "targets": joint.adapters.names,
    }
    del optimizer, joint, state
    restored = Joint.restore(model, options, path)
    with restored.adapters.connected(model):
        replay = gpu.paired_predictions(model, restored, dev, arm, cfg)
    error = float((replay - epochs[best]).abs().max())
    if not error <= 0.005 or not torch.equal(
        epochs[best][::2] > epochs[best][1::2], replay[::2] > replay[1::2]
    ):
        raise ValueError("Changed validation preferences on restore")
    return torch.stack(epochs).numpy(), stats | {"replay_error": error}


def configure(base, scale, plan, study):
    settings = deepcopy(base) if study == "small" else decoder.configure(base, scale)
    runtime = plan["studies"][study]
    old = settings["training"]
    if (
        settings["arms"] != gpu.ARMS
        or plan["arms"] != ["paired", "shuffled", "timing"]
        or plan["controls"]
        != ["text", "constant", "disabled", "plain_tuned_shuffle", "plain_tuned_timing"]
        or runtime["mode"] != settings["frozen"]["weights"]
        or runtime["batch"] != settings["decoding"]["batch"]
        or any(old[k] != runtime[k] for k in ("micro_pairs", "vocab_chunk"))
        or any(old[k] != plan["train"][k] for k in ("seed", "weight_decay"))
    ):
        raise ValueError("Incompatible training settings")
    settings["studies"] = {study: plan["arms"]}
    return settings


def experiment(model, settings, manifest, plan, root, out, study):
    runtime = plan["studies"][study]
    options = plan["train"]
    kinds = [block.block_type for block in model.model.layers]
    if (
        len(kinds) != runtime["blocks"]
        or kinds.count("full_attention") != runtime["full"]
        or set(kinds) != {"full_attention", "linear_attention"}
    ):
        raise ValueError("Transformer layout changed")
    cfg = (
        settings["frozen"]
        | settings["training"]
        | settings["decoding"]
        | {"stops": manifest["stops"]}
    )
    train, dev = [gpu.loaded(root, k, study, manifest, settings) for k in ("train", "val")]
    wiring = smoke(model, train, cfg, options)
    results = {}
    for arm in plan["arms"]:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        epochs, info = fit(model, train, dev, arm, cfg, options, out / (arm + ".pt"))
        np.save(out / (arm + "_dev.npy"), epochs, allow_pickle=False)
        results[arm] = info | {
            "seconds": time.perf_counter() - start,
            "peak_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
        }
    held = gpu.loaded(root, "test", study, manifest, settings)
    produced = []

    def evaluate(name, arm, bridge, control=None):
        output = gpu.predictions(model, held, cfg, arm, bridge, control)
        np.savez(out / (name + ".npz"), **output)
        produced.append(name)
        print("predicted", name, flush=True)

    for arm in plan["arms"]:
        restored = Joint.restore(model, options, out / (arm + ".pt"))
        with restored.adapters.connected(model):
            evaluate(arm, arm, restored)
            if arm == "paired":
                evaluate("text", arm, restored, "text")
                evaluate("constant", arm, restored, "constant")
            elif arm == "shuffled":
                evaluate("plain_tuned_shuffle", arm, restored, "text")
            elif arm == "timing":
                evaluate("plain_tuned_timing", arm, restored, "text")
        if arm == "paired":
            evaluate("disabled", arm, restored.bridge)
        del restored
    if sorted(produced) != sorted(plan["arms"] + plan["controls"]) or any(
        p.grad is not None for p in model.parameters()
    ):
        raise ValueError("Missing comparison or changed backbone")
    result = {
        "wiring": wiring,
        "arms": results,
        "layout": kinds,
        "body_after": audit.model_hash(model),
    }
    audit.verify(result, cfg["wiring"]["pairs"])
    return result


def run(job, study, root, out, source):
    os.environ.update(
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        TOKENIZERS_PARALLELISM="false",
    )
    import transformers

    started = time.perf_counter()
    receipt = root / "source.json"
    if gpu.qa.digest(receipt) != source:
        raise ValueError("Changed run manifest")
    signature = json.loads(receipt.read_bytes())
    hashes = signature["files"]
    if signature["study"] != study or any(gpu.qa.digest(root / k) != v for k, v in hashes.items()):
        raise ValueError("Changed low rank payload")
    plan, base, scale, manifest, tokens = [
        json.loads((root / name).read_bytes())
        for name in ("adapters.json", "plan.json", "scale.json", "inputs.json", "tokens.json")
    ]
    settings = configure(base, scale, plan, study)
    runtime = plan["studies"][study]
    device = torch.cuda.get_device_name()
    compute = decoder.hardware.check(signature["hardware"], device, torch.cuda.is_bf16_supported())
    versions = {"transformers": transformers.__version__}
    if (
        (study == "small" and runtime["device"] not in device)
        or transformers.__version__ != base["frozen"]["transformers"]
        or hashes["plan.json"] != manifest["design"]
        or hashes["scale.json"] != tokens["design"]
        or hashes["inputs.json"] != scale["base"]["reply_inputs"]
        or hashes["plan.json"] != scale["base"]["reply_plan"]
    ):
        raise ValueError("Incompatible adapter training environment")
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Expected empty output directory")
    info = {
        "job": job,
        "source": source,
        "inputs": hashes["inputs.json"],
        "plan": hashes["adapters.json"],
        "study": study,
        "versions": versions,
        "torch": str(torch.__version__),
        "device": device,
        "hardware": signature["hardware"],
    }
    print(info, flush=True)
    if study == "large":
        import accelerate
        import bitsandbytes

        versions.update(accelerate=accelerate.__version__, bitsandbytes=bitsandbytes.__version__)
        cfg = scale["backbone"]
        if versions != cfg["libraries"] or tokens["tokenizer"] != cfg["tokenizer_sha256"]:
            raise ValueError("Incompatible QLoRA environment")
        model, info["model"] = decoder.quantized_model(cfg, tokens, compute)
    else:
        model = gpu.qa.load_model(base["frozen"], manifest)
        info["model"] = {"parameters": sum(p.numel() for p in model.parameters())}
    info["load_seconds"] = time.perf_counter() - started
    print("loaded", study, round(info["load_seconds"], 1), flush=True)
    info.update(experiment(model, settings, manifest, plan, root, out, study))
    info["outputs"] = {x.name: gpu.qa.digest(x) for x in sorted(out.iterdir())}
    info["seconds"] = time.perf_counter() - started
    (out / "complete.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    print("complete", job, round(info["seconds"], 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    parser.add_argument("--study", choices=["small", "large"], required=True)
    parser.add_argument("--source", required=True)
    args = parser.parse_args()
    run(args.job, args.study, Path("/content"), Path("/content/results"), args.source)
