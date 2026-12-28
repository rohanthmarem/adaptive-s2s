import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

if __package__:
    from scripts import v6_resolution_reply_gpu as prior
else:
    import v6_resolution_reply_gpu as prior


tuning = prior.tuning
WIDTHS = {"compact": 8, "anchor": 8, "converted": 8, "raw": 1088, "random": 8, "timing": 8}
FAMILIES = tuple(WIDTHS)
STUDY = "causal_listener_reply"


def assignment(name):
    if name not in WIDTHS:
        raise ValueError("Unknown listener treatment")
    if name in ("random", "timing"):
        return "compact", "shuffled" if name == "random" else "timing"
    return name, "paired"


def output_names(plan):
    if (
        plan["training"] != list(FAMILIES)
        or plan["primary"] != "compact"
        or plan["acoustic"]["widths"] != WIDTHS
        or plan["study"] != STUDY
    ):
        raise ValueError("Invalid listener reply protocol")
    return [*FAMILIES, *("text_" + arm for arm in FAMILIES), "constant", "disabled"]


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
            "listener.json",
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
        f"{part}_{family}.npz"
        for part in plan["cohort"]
        for family in ("compact", "anchor", "converted", "raw", "language")
    }
    if (
        hashes["plan.json"] != stamp["design"]
        or hashes["plan.json"] != scale["base"]["reply_plan"]
        or hashes["inputs.json"] != scale["base"]["reply_inputs"]
        or hashes["listener.json"]
        != meta["sources"]["experiments/encoder_v6/listener_reply_plan.json"]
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
        or plan["cohort"] != base["cohort"]
        or set(slots["parts"]) != set(plan["cohort"])
        or {name for name in hashes if name.endswith(".npz")} != expected
    ):
        raise ValueError("Mismatched acoustic, language or speaker inputs")
    settings = tuning.configure(base, scale, adapter, "small")
    return plan, adapter, settings, stamp, slots


def load(root, packed, part, name):
    _, _, base, stamp, slots = packed
    family, _ = assignment(name)
    width = WIDTHS[name]
    entry = slots["parts"][part][family]
    language = stamp["inputs"][part]["data"]["language"]

    def fetch(row, kind):
        key = f"{part}_{kind}.npz"
        if row["file"] != key:
            raise ValueError("Wrong speech partition or encoder")
        raw = tuning.gpu.qa.verified(root / key, row["sha"])
        if {k: list(v.shape) for k, v in raw.items()} != row["shape"]:
            raise ValueError("Utterance tensor shape changed")
        return raw

    data = prior.renamed(family, fetch(entry, family), width)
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


def experiment(model, packed, root, out):
    plan, adapter, settings, stamp, _ = packed
    options = adapter["train"]
    expected = ["linear_attention"] * 3 + ["full_attention"]
    kinds = [b.block_type for b in model.model.layers]
    if (
        model.training
        or any(p.requires_grad for p in model.parameters())
        or kinds != expected * adapter["studies"]["small"]["full"]
    ):
        raise ValueError("Frozen model layout or gradient state changed")
    cfg = (
        settings["frozen"] | settings["training"] | settings["decoding"] | {"stops": stamp["stops"]}
    )
    wiring = tuning.smoke(model, load(root, packed, "train", "compact"), cfg, options)
    report = {}
    for name in plan["training"]:
        _, mode = assignment(name)
        train, dev = [load(root, packed, split, name) for split in ("train", "val")]
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        print("fit", name, mode, flush=True)
        trace, details = tuning.fit(model, train, dev, mode, cfg, options, out / (name + ".pt"))
        np.save(out / (name + "_dev.npy"), trace, allow_pickle=False)
        report[name] = details | {
            "seconds": time.perf_counter() - start,
            "peak_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
        }
        del train, dev
    produced = []

    def evaluate(name, data, mode, bridge, control=None):
        prediction = tuning.gpu.predictions(model, data, cfg, mode, bridge, control)
        np.savez(out / (name + ".npz"), **prediction)
        produced.append(name)
        print("predicted", name, flush=True)

    for name in plan["training"]:
        data = load(root, packed, "test", name)
        _, mode = assignment(name)
        joint = tuning.Joint.restore(model, options, out / (name + ".pt"))
        with joint.adapters.connected(model):
            evaluate(name, data, mode, joint)
            evaluate("text_" + name, data, mode, joint, "text")
            if name == "compact":
                evaluate("constant", data, mode, joint, "constant")
        if name == "compact":
            evaluate("disabled", data, mode, joint.bridge)
        del joint
    if sorted(produced) != sorted(output_names(plan)) or any(
        p.grad is not None for p in model.parameters()
    ):
        raise ValueError("Incomplete readout or changed model")
    outcome = {
        "wiring": wiring,
        "arms": report,
        "layout": kinds,
        "body_after": tuning.audit.model_hash(model),
    }
    tuning.audit.verify(outcome, cfg["wiring"]["pairs"])
    return outcome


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
        "plan": signature["files"]["listener.json"],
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
