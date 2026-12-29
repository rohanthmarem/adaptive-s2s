import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from inkling_duplex import speech_direction as steering

if __package__:
    from scripts import v6_context_reply_gpu as context
else:
    import v6_context_reply_gpu as context

tuning = context.tuning
gpu = tuning.gpu
STUDY = "speech_direction"
PRIMARY = "wf_gated"
READERS = [
    "guided_medium232",
    "mv_small",
    "mv_speech",
    "mv_wide",
    "mv_continued",
    "wf_gated",
    "wf_raw",
    "wf_project",
]
CONTROLS = ["legacy", "permuted", "reverse", "double", "hard", "replace", "text"]
ARCHIVE = context.ARCHIVE


def output_names(plan):
    if (
        plan["study"] != STUDY
        or plan["primary"] != PRIMARY
        or plan["arms"] != READERS + CONTROLS
        or plan["evidence"]["readers"] != READERS
        or plan["execution"]["training"] is not False
        or plan["decoding"]["batch"] != 8
        or tuple(plan["choice"]) != steering.CHOICE
        or tuple(plan["labels"]) != steering.LABELS
    ):
        raise ValueError("Changed direction study")
    return tuple(plan["arms"])


def configuration(root, signature, study):
    hashes = signature["files"]
    if (
        study != STUDY
        or signature["study"] != STUDY
        or any(gpu.qa.digest(root / file) != sha for file, sha in hashes.items())
    ):
        raise ValueError("Changed direction inputs")
    plan, adapter, base, scale, stamp, slots = [
        json.loads((root / name).read_bytes())
        for name in (
            "direction.json",
            "adapters.json",
            "plan.json",
            "scale.json",
            "inputs.json",
            "slots.json",
        )
    ]
    output_names(plan)
    record = slots["payload"]
    expected = {"test_small.npz", "test_language.npz", "direction.npz"}
    if (
        hashes["plan.json"] != stamp["design"]
        or hashes["plan.json"] != scale["base"]["reply_plan"]
        or hashes["inputs.json"] != scale["base"]["reply_inputs"]
        or hashes["direction.json"] != slots["design"]
        or slots["parent"] != plan["ancestor_sha"]
        or hashes[ARCHIVE] != slots["parent"]
        or record["file"] != "direction.npz"
        or hashes["direction.npz"] != record["sha"]
        or {k for k in hashes if k.endswith(".pt")} != {ARCHIVE}
        or {k for k in hashes if k.endswith(".npz")} != expected
        or plan["decoding"] != base["decoding"]
        or plan["backbone"] != base["frozen"]
        or plan["cohort"] != base["cohort"]
    ):
        raise ValueError("Unregistered speech, backbone or distribution pack")
    settings = tuning.configure(base, scale, adapter, "small")
    return plan, adapter, settings, stamp, slots


def load(root, packed):
    plan, _, settings, stamp, receipt = packed
    held = gpu.loaded(root, "test", "small", stamp, settings)
    spec = receipt["payload"]
    values = gpu.qa.verified(root / spec["file"], spec["sha"])
    if set(values) != {*READERS, "center", "axes", "hard"} or spec["shape"] != {
        k: list(x.shape) for k, x in values.items()
    }:
        raise ValueError("Missing or extra direction tensors")
    n = plan["cohort"]["test"]["clips"]
    bank = {k: torch.from_numpy(x) for k, x in values.items()}
    for name in [*READERS, "hard"]:
        steering.require_posterior(bank[name], n)
    for k, shape in [("center", (1024,)), ("axes", (4, 1024))]:
        z = bank[k]
        if z.shape != shape or z.dtype != torch.float32 or not torch.isfinite(z).all():
            raise ValueError("Malformed training contrast")
    return held, bank


def intervention(parent, data, bank, name):
    if name not in [*READERS, *CONTROLS]:
        raise ValueError("Unknown delivery condition")
    if name in ("legacy", "text"):
        return data, parent, "text" if name == "text" else None
    scores = bank[name if name in READERS or name == "hard" else PRIMARY]
    if name == "permuted":
        scores = scores[context.permutation(data["text"])]
    bridge = steering.SpeechDirection(
        parent,
        bank["center"],
        bank["axes"],
        gain={"reverse": -1, "double": 2}.get(name, 1),
        overwrite=name == "replace",
    )
    return data | {"small": steering.condition(data["small"], scores)}, bridge, None


@torch.no_grad()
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
        settings["frozen"] | settings["training"] | settings["decoding"] | {"stops": stamp["stops"]}
    )
    parent = tuning.Joint.restore(model, adapter["train"], root / ARCHIVE).requires_grad_(False)
    before = context.frozen_state(model, parent)
    data, bank = load(root, packed)
    report = {}
    with parent.adapters.connected(model):
        for name in output_names(plan):
            start = time.perf_counter()
            fields, module, control = intervention(parent.bridge, data, bank, name)
            pred = gpu.predictions(model, fields, cfg, "paired", module, control)
            np.savez(out / (name + ".npz"), **pred)
            report[name] = {
                "seconds": time.perf_counter() - start,
                "rows": len(pred["lengths"]),
                "peak_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
            }
            print("predicted", name, round(report[name]["seconds"], 1), flush=True)
            if name == "legacy":
                direct = pred
        fields, module, _ = intervention(parent.bridge, data, bank, PRIMARY)
        identity = context.recheck(
            gpu.predictions(model, fields, cfg, "paired", context.Disabled(module)), direct
        )
    if before != context.frozen_state(model, parent):
        raise ValueError("Original network changed")
    return {
        "layout": kinds,
        "arms": report,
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
        "plan": signature["files"]["direction.json"],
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
