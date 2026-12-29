import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from inkling_duplex.anchored_prompt import AnchoredPrompt

if __package__:
    from scripts import v6_speech_prompt_gpu as previous
else:
    import v6_speech_prompt_gpu as previous

native = previous.native
qa = previous.qa
STUDY = "prompt_precision"
CONDITIONS = (*previous.VARIANTS, "initial", "zero", "text")
ARCHIVES = {
    "test_code.npz",
    "frozen.pt",
    "centroids.npy",
    "centroids_inputs.json",
    "settings.json",
    "inputs.json",
    "adapters.json",
    "transfer.json",
    "precision.json",
    "stop.json",
    *(k + ".pt" for k in previous.VARIANTS),
}


def names():
    return {"old_bridge.npz"} | {
        prefix + k + ".npz" for prefix in ("", "cached_", "repeat_") for k in CONDITIONS
    }


def configuration(root, signature, study):
    files = signature["files"]
    if (
        study != STUDY
        or signature["study"] != STUDY
        or {k for k in files if not k.endswith(".py")} != ARCHIVES
        or signature["trainer"] != files[Path(__file__).name]
        or signature["design"] != files["precision.json"]
        or any(
            Path(k).is_absolute()
            or ".." in Path(k).parts
            or (root / k).is_symlink()
            or qa.digest(root / k) != v
            for k, v in files.items()
        )
    ):
        raise ValueError("Unregistered projection replay payload")
    design, stop, transfer, base, adapter, centers, manifest = [
        json.loads((root / (k + ".json")).read_bytes())
        for k in (
            "precision",
            "stop",
            "transfer",
            "settings",
            "adapters",
            "centroids_inputs",
            "inputs",
        )
    ]
    bind = {
        "transfer": "speech_prompt_plan",
        "stop": "speech_prompt_replay_stop",
        "inputs": "native_code_inputs",
        "adapters": "reply_lora_plan",
        "centroids_inputs": "speech_centroids_inputs",
    }
    if (
        design["study"] != STUDY
        or stop["job"] != design["job"]
        or stop["score"] is not None
        or stop["status"] != "blocked"
        or stop["design"] != files["transfer.json"]
        or any(
            files[k + ".json"] != design["pins"]["experiments/encoder_v6/" + name + ".json"]
            for k, name in bind.items()
        )
        or any(files[k + ".pt"] != stop["outputs"][k + ".pt"] for k in previous.VARIANTS)
        or files["frozen.pt"] != transfer["ancestor_sha"]
        or files["centroids.npy"] != centers["table"]["sha"]
        or files["test_code.npz"] != manifest["files"]["test"]["sha"]
        or manifest["design"] != transfer["pins"]["experiments/encoder_v6/native_code_plan.json"]
        or design["controls"]["same_margin"] != transfer["decoding"]["margin"]
        or design["execution"]["new_fit"] is not False
    ):
        raise ValueError("Changed frozen projection or trial identity")
    return transfer, adapter, manifest, previous.settings(transfer, base, manifest), stop


def geometry(held, cfg):
    cap = cfg["batch"]
    pad = cfg["pad"]
    prompts, answers, codes = held["audio"], held["candidates"], held["codes"]
    if (
        cap != 8
        or prompts.ndim != 2
        or len(prompts) != 15
        or answers.ndim != 3
        or answers.shape[:2] != (15, 5)
        or (answers[:, :, 0] == pad).any()
        or (prompts == pad).all(1).any()
        or not torch.equal(codes, torch.arange(5).repeat(3))
    ):
        raise ValueError("Projection probes require every script, delivery and answer")
    sizes = (prompts != pad).sum(1)
    row = torch.where(answers[:, :, 0] != pad)[0]
    return {
        "greedy": [
            codes[chunk]
            for size in sizes.unique()
            for chunk in torch.where(sizes == size)[0].split(cap)
        ],
        "scores": [codes[chunk] for chunk in row.split(cap)],
    }


def difference(bridge, centroids, source, ids):
    indices = ids.to(centroids.device)
    prior = source.index_select(0, indices)
    actual = bridge(centroids.index_select(0, indices))
    if (
        not torch.isfinite(actual).all()
        or not torch.isfinite(actual.half()).all()
        or not torch.isfinite(prior.half()).all()
        or prior.shape != actual.shape
    ):
        raise ValueError("Projection changed geometry or overflowed")
    return {
        "size": len(ids),
        "values": actual.numel(),
        "float_changed": int((actual != prior).sum()),
        "half_changed": int((actual.half() != prior.half()).sum()),
        "max_abs": float((actual - prior).abs().max()),
    }


def save(out, key, arrays):
    filename = key + ".npz"
    if (
        filename not in names()
        or set(arrays) != {"generated", "logp", "lengths"}
        or any(not np.isfinite(v).all() for v in arrays.values())
    ):
        raise ValueError("Invalid projection replay bank")
    with (out / filename).open("xb") as stream:
        np.savez(stream, **arrays)
    print("saved", key, flush=True)


@torch.no_grad()
def experiment(model, packed, root, out):
    plan, adapter, manifest, cfg, stop = packed
    joint = previous.context.tuning.Joint.restore(
        model, adapter["train"], root / "frozen.pt"
    ).requires_grad_(False)
    before = previous.context.frozen_state(model, joint)
    versions = native.parameter_versions(model)
    held = native.cross(native.load(root, manifest["files"]["test"], "test", cfg))
    table = torch.from_numpy(np.load(root / "centroids.npy", allow_pickle=False))
    source = previous.project(model, joint.bridge, table)
    centers = table.to(source.device)
    groups = geometry(held, cfg)
    groups["probes"] = [torch.arange(n) % 5 for n in (1, 3, 5, 8)]
    diagnostics = {
        k: [difference(joint.bridge, centers, source, x) for x in batches]
        for k, batches in groups.items()
    }
    with joint.adapters.connected(model):
        direct = native.base.predictions(
            model, held | {"small": table.repeat(3, 1, 1)}, cfg, "paired", joint.bridge
        )
        save(out, "old_bridge", direct)
        for name in previous.conditions(plan):
            save(out, "cached_" + name, previous.evaluate(model, source, held, cfg, name, root))
        for prefix in ("", "repeat_"):
            for name in CONDITIONS:
                if name in ("zero", "text"):
                    result = previous.evaluate(model, source, held, cfg, name, root)
                else:
                    frozen = (
                        previous.SpeechPrompt(source, "transfer").eval()
                        if name == "initial"
                        else previous.restore(root, source, name)
                    ).requires_grad_(False)
                    dynamic = AnchoredPrompt(joint.bridge, centers, frozen)
                    result = native.base.translation.evaluate(model, held, cfg, "codes", dynamic)
                save(out, prefix + name, result)
    if before != previous.context.frozen_state(
        model, joint
    ) or versions != native.parameter_versions(model):
        raise ValueError("Changed frozen decoder, adapter or encoder")
    return {
        "unchanged": before,
        "targets": joint.adapters.names,
        "layout": [b.block_type for b in model.model.layers],
        "basis": previous.audit.hash_tensors([("source", source)]),
        "previous": stop["job"],
        "diagnostics": diagnostics,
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
    if (
        "T4" not in device
        or transformers.__version__ != plan["backbone"]["transformers"]
        or str(torch.__version__) != packed[-1]["versions"]["torch"]
    ):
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
