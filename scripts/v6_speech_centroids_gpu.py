import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from inkling_duplex import speech_centroids as c

if __package__:
    from scripts import v6_direction_gpu as parent
else:
    import v6_direction_gpu as parent

context = parent.context
gpu = parent.gpu
tuning = parent.tuning
STUDY = "speech_centroids"
ARCHIVE = parent.ARCHIVE
PRIMARY = parent.PRIMARY
NAMES = [
    "wf_gated",
    "legacy",
    "permuted",
    "uniform",
    "text",
    "guided_medium232",
    "mv_wide",
    "wf_raw",
    "soft",
    "clocked",
    "time_reversed",
    "energy_only",
    "flattened",
    "oracle",
]
GRIDS = ("grid", "energy_only", "time_reversed", "flattened")
FULL = ("legacy", "text", "uniform", "soft", "clocked")
SCRIPTS = 3


def rows(name):
    if name in GRIDS:
        return SCRIPTS * c.TONES
    if name in FULL:
        return 110
    raise ValueError("Expected a direct prediction file")


def output_names(plan):
    if (
        plan["study"] != STUDY
        or plan["arms"] != NAMES
        or plan["primary"] != PRIMARY
        or plan["design_parent"] != parent.STUDY
        or plan["execution"]["training"] is not False
        or plan["execution"]["batch"] != 8
        or plan["inference"]["bins"] != c.BINS
        or plan["inference"]["seconds_per_slot"] != c.SECONDS
        or tuple(plan["labels"]) != c.LABELS
        or plan["backbone"]["audio_start_pad_end"] != [248070, 248076, 248071]
        or plan["decoding"]["batch"] != 8
        or plan["decoding"]["max_new_tokens"] != 40
        or plan["decoding"]["method"] != "greedy"
        or plan["cohort"]["test"]["scripts"] != SCRIPTS
        or plan["cohort"]["test"]["clips"] != rows("text")
    ):
        raise ValueError("Changed centroid experiment")
    return FULL + GRIDS


def table(root, record):
    path = root / "centroids.npy"
    if (
        record["file"] != path.name
        or path.is_symlink()
        or record["shape"] != [c.TONES, c.BINS, c.SIZE]
        or gpu.qa.digest(path) != record["sha"]
    ):
        raise ValueError("Unverified training centroids")
    result = torch.from_numpy(np.load(path, allow_pickle=False))
    c.check(result)
    return result


def configuration(root, signature, study):
    hashes = signature["files"]
    required = {
        "centroids.json",
        "centroids_inputs.json",
        "v6_speech_centroids_gpu.py",
        "inkling_duplex/speech_centroids.py",
        "v6_direction_gpu.py",
    }
    if (
        study != STUDY
        or signature["study"] != study
        or not required.issubset(hashes)
        or signature["trainer"] != hashes["v6_speech_centroids_gpu.py"]
        or {k for k in hashes if k.endswith(".npy")} != {"centroids.npy"}
    ):
        raise ValueError("Changed centroid payload")
    ancestor, *rest = parent.configuration(root, signature | {"study": parent.STUDY}, parent.STUDY)
    plan = json.loads((root / "centroids.json").read_bytes())
    receipt = json.loads((root / "centroids_inputs.json").read_bytes())
    output_names(plan)
    if (
        any(
            plan[k] != ancestor[k]
            for k in ("labels", "cohort", "decoding", "backbone", "ancestor_sha")
        )
        or plan["pins"]["experiments/encoder_v6/direction_plan.json"] != hashes["direction.json"]
        or plan["pins"]["experiments/encoder_v6/direction_inputs.json"] != hashes["slots.json"]
        or plan["pins"]["scripts/v6_direction_gpu.py"] != hashes["v6_direction_gpu.py"]
        or receipt["source"]["experiments/encoder_v6/speech_centroids_plan.json"]
        != hashes["centroids.json"]
        or receipt["source"]["src/inkling_duplex/speech_centroids.py"]
        != hashes["inkling_duplex/speech_centroids.py"]
        or receipt["table"]["sha"] != hashes["centroids.npy"]
        or sum(receipt["clips"]) != 647
    ):
        raise ValueError("Changed paired parent inputs or training source")
    table(root, receipt["table"])
    return plan, *rest


def templates(root):
    return table(root, json.loads((root / "centroids_inputs.json").read_bytes())["table"])


def grid(data, centroids):
    c.check(centroids)
    text = data["text"]
    fixed = data["fixed_audio"]
    choices = data["candidates"]
    if (
        text.ndim != 2
        or fixed.ndim != 2
        or choices.ndim != 3
        or any(
            x.dtype != torch.long or len(x) != len(text) or not x.numel()
            for x in (text, fixed, choices)
        )
        or not ((fixed == 248076).sum(1) == c.BINS).all()
    ):
        raise ValueError("Malformed script, fixed prompt or reply alternatives")
    scripts, group = torch.unique(text, dim=0, sorted=True, return_inverse=True)
    if len(scripts) != SCRIPTS or len(torch.unique(fixed, dim=0)) != SCRIPTS:
        raise ValueError("Expected one independent prompt per script")
    first = torch.stack([torch.where(group == i)[0][0] for i in range(SCRIPTS)])
    if any(not torch.equal(x[first[group]], x) for x in (fixed, choices)):
        raise ValueError("Prompts and alternatives must be identical within each script")
    return {
        "audio": fixed[first].repeat_interleave(c.TONES, 0),
        "candidates": choices[first].repeat_interleave(c.TONES, 0),
        "small": centroids.repeat(SCRIPTS, 1, 1),
    }, group * c.TONES


def inputs(name, data, centroids, posterior):
    if name in ("legacy", "text"):
        return data, "text" if name == "text" else None
    if name in GRIDS:
        selected = centroids if name == "grid" else c.ablate(centroids, name)
        return grid(data, selected)[0], None
    if name == "clocked":
        return data | {"small": c.clocked(centroids, posterior, data["small"])}, None
    if name in ("uniform", "soft"):
        mixture = torch.full_like(posterior, 1 / c.TONES) if name == "uniform" else posterior
        return data | {
            "audio": data["fixed_audio"],
            "small": c.render(centroids, mixture, soft=True),
        }, None
    raise ValueError("Logical selections run after sealing the predictions")


def uniform(model, data, cfg, bridge):
    _, first, group = np.unique(
        data["text"].numpy(), axis=0, return_index=True, return_inverse=True
    )
    group = group.reshape(-1)
    fields = {key: data[key][first] for key in ("audio", "candidates", "small")}
    if len(first) != SCRIPTS or any(not torch.equal(data[k], x[group]) for k, x in fields.items()):
        raise ValueError("Expected identical uniform prompts and slots for a given script")
    predictions = gpu.predictions(model, fields, cfg, "paired", bridge)
    return {key: x[group] for key, x in predictions.items()}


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
    frozen = tuning.Joint.restore(model, adapter["train"], root / ARCHIVE).requires_grad_(False)
    before = context.frozen_state(model, frozen)
    data, bank = parent.load(root, packed)
    centroids = templates(root)
    report = {}
    with frozen.adapters.connected(model):
        for name in output_names(plan):
            start = time.perf_counter()
            fields, control = inputs(name, data, centroids, bank[PRIMARY])
            pred = (
                uniform(model, fields, cfg, frozen.bridge)
                if name == "uniform"
                else gpu.predictions(model, fields, cfg, "paired", frozen.bridge, control)
            )
            if len(pred["lengths"]) != rows(name):
                raise ValueError("Changed centroid prediction count")
            np.savez(out / (name + ".npz"), **pred)
            report[name] = {
                "seconds": time.perf_counter() - start,
                "rows": len(pred["lengths"]),
                "peak_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
            }
            print("predicted", name, round(report[name]["seconds"], 1), flush=True)
            if name == "legacy":
                direct = pred
        identity = context.recheck(
            gpu.predictions(model, data, cfg, "paired", frozen.bridge), direct
        )
    if before != context.frozen_state(model, frozen):
        raise ValueError("Original network changed")
    return {
        "layout": kinds,
        "arms": report,
        "unchanged": before,
        "original": identity,
        "targets": frozen.adapters.names,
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
        "plan": signature["files"]["centroids.json"],
        "inputs": signature["files"]["centroids_inputs.json"],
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
