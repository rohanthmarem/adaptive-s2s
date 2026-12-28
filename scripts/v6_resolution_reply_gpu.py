import argparse
import json
import os
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

if __package__:
    from scripts import v6_reply_lora_gpu as tuning
else:
    import v6_reply_lora_gpu as tuning

FAMILIES = ("ordered", "mean", "shuffled", "wide", "continued", "small", "random", "timing")
STUDY = "resolution"
PREVIOUS = ("wide", "continued", "small")


def assignment(name):
    if name in ("random", "timing"):
        return "ordered", "shuffled" if name == "random" else "timing"
    if name not in (*FAMILIES, "reversed"):
        raise ValueError("Unknown intervention")
    return name, "paired"


def output_names(plan):
    if (
        plan["training"] != list(FAMILIES)
        or plan["controls"] != ["reversed", "constant", "disabled"]
        or plan["primary"] != "ordered"
    ):
        raise ValueError("Invalid training or prediction order")
    return [*FAMILIES, *("text_" + n for n in FAMILIES), *plan["controls"]]


def settings_for(config, name, width):
    family, _ = assignment(name)
    expected = config["widths"][family if family in PREVIOUS else "wide"]
    if width != expected:
        raise ValueError("Unexpected representation width")
    result = deepcopy(config)
    result["widths"]["small"] = width
    return result


def renamed(family, arrays, width):
    key = family if family in PREVIOUS else "small"
    if set(arrays) != {key}:
        raise ValueError("Only acoustic features may be supplied")
    values = arrays[key]
    if (
        values.dtype != np.float32
        or values.ndim != 3
        or values.shape[-1] != width + 4
        or not np.isfinite(values).all()
    ):
        raise ValueError("Acoustic array mismatch")
    return {"small": torch.from_numpy(values)}


def configuration(root, signature, study):
    hashes = signature["files"]
    if (
        study != STUDY
        or study != signature["study"]
        or any(tuning.gpu.qa.digest(root / k) != v for k, v in hashes.items())
    ):
        raise ValueError("Incorrect resolution payload")
    plan, original, base, scale, stamp, slots = [
        json.loads((root / k).read_bytes())
        for k in (
            "resolution.json",
            "adapters.json",
            "plan.json",
            "scale.json",
            "inputs.json",
            "slots.json",
        )
    ]
    output_names(plan)
    meta = slots["metadata"]
    if (
        hashes["plan.json"] != stamp["design"]
        or hashes["plan.json"] != scale["base"]["reply_plan"]
        or hashes["inputs.json"] != scale["base"]["reply_inputs"]
        or hashes["inputs.json"] != meta["inputs"]
        or hashes["resolution.json"] != meta["design"]
        or meta["width"] != base["widths"]["wide"]
        or plan["device"] != "T4"
        or set(plan["eval_widths"]) != set(FAMILIES)
        or sum(c["clips"] for c in base["cohort"].values()) != plan["clips"]
    ):
        raise ValueError("Inconsistent panel, design or parent")
    settings = tuning.configure(base, scale, original, "small")
    for name in FAMILIES:
        settings_for(settings, name, plan["eval_widths"][name])
    return plan, original, settings, stamp, slots


def load(root, packed, part, name):
    plan, _, base, manifest, slots = packed
    family, _ = assignment(name)
    width = plan["eval_widths"]["ordered" if name == "reversed" else name]
    settings = settings_for(base, name, width)
    records = manifest["inputs"][part]["data"]
    entry = records[family] if family in PREVIOUS else slots["parts"][part][family]

    def fetch(row):
        expected = f"{part}_{family}.npz" if row is entry else f"{part}_language.npz"
        if row["file"] != expected:
            raise ValueError("Invalid split or feature identity")
        raw = tuning.gpu.qa.verified(root / expected, row["sha"])
        if {k: list(v.shape) for k, v in raw.items()} != row["shape"]:
            raise ValueError("Input shape mismatch")
        return raw

    data = renamed(family, fetch(entry), width)
    language = fetch(records["language"])
    keys = {"audio", "fixed_audio", "text"} | (
        {"candidates"} if part == "test" else {"pairs", "target"}
    )
    if set(language) != keys or any(a.dtype not in (np.int32, np.int64) for a in language.values()):
        raise ValueError("Unexpected language fields or supervision")
    data.update({k: torch.from_numpy(a).long() for k, a in language.items()})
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
    wiring = tuning.smoke(model, load(root, packed, "train", "ordered"), cfg, options)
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
            if name == "ordered":
                evaluate("constant", data, mode, joint, "constant")
                evaluate("reversed", load(root, packed, "test", "reversed"), mode, joint)
        if name == "ordered":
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
    plan, _, base, stamp, _ = packed
    device = torch.cuda.get_device_name()
    tuning.decoder.hardware.check(signature["hardware"], device, torch.cuda.is_bf16_supported())
    if plan["device"] not in device or transformers.__version__ != base["frozen"]["transformers"]:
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
        "plan": signature["files"]["resolution.json"],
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
