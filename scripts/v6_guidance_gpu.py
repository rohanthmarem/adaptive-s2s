import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from inkling_duplex import acoustic_generation as decode
from inkling_duplex import acoustic_guidance as guide

if __package__:
    from scripts import v6_direction_gpu as parent
else:
    import v6_direction_gpu as parent

context = parent.context
gpu = parent.gpu
tuning = parent.tuning
STUDY = "speech_guidance"
ARCHIVE = parent.ARCHIVE
PRIMARY = parent.PRIMARY
NAMES = [
    "wf_gated",
    "legacy",
    "small_contrast",
    "direction",
    "guided_medium232",
    "mv_wide",
    "permuted",
    "reverse",
    "exchanged",
    "clock",
    "silent",
    "text",
    "isolated",
]


def output_names(plan):
    if (
        plan["study"] != STUDY
        or plan["arms"] != NAMES
        or plan["primary"] != PRIMARY
        or plan["design_parent"] != parent.STUDY
        or plan["execution"]["training"] is not False
        or plan["execution"]["batch"] != 8
        or plan["inference"]["alpha"] != 1
        or plan["inference"]["relative_probability"] != 0.1
        or plan["decoding"]["batch"] != 8
        or plan["decoding"]["max_new_tokens"] != 40
        or plan["decoding"]["method"] != "greedy"
    ):
        raise ValueError("Changed guidance experiment")
    return tuple(NAMES)


def configuration(root, signature, study):
    hashes = signature["files"]
    required = {
        "guidance.json",
        "v6_guidance_gpu.py",
        "inkling_duplex/acoustic_guidance.py",
        "v6_direction_gpu.py",
    }
    if (
        study != STUDY
        or signature["study"] != study
        or not required.issubset(hashes)
        or signature["trainer"] != hashes["v6_guidance_gpu.py"]
    ):
        raise ValueError("Changed guidance payload")
    ancestor, *rest = parent.configuration(root, signature | {"study": parent.STUDY}, parent.STUDY)
    plan = json.loads((root / "guidance.json").read_bytes())
    output_names(plan)
    if (
        any(
            plan[k] != ancestor[k]
            for k in ("labels", "cohort", "decoding", "backbone", "ancestor_sha")
        )
        or plan["pins"]["experiments/encoder_v6/direction_plan.json"] != hashes["direction.json"]
        or plan["pins"]["experiments/encoder_v6/direction_inputs.json"] != hashes["slots.json"]
        or plan["pins"]["scripts/v6_direction_gpu.py"] != hashes["v6_direction_gpu.py"]
    ):
        raise ValueError("Changed paired parent inputs")
    return plan, *rest


def evaluate(lm, data, cfg, active, reference, rule):
    branches = guide.Branches(active, reference)
    decoder = guide.GuidedLM(lm, rule, True)
    grader = guide.GuidedLM(lm, rule, False)
    prompt = data["audio"]
    slots = data["small"]
    candidates = data["candidates"]
    pad = cfg["pad"]
    n = len(prompt)
    batch = cfg["batch"]
    cap = cfg["max_new_tokens"]
    if (
        len(slots) != n
        or len(candidates) != n
        or not n
        or not (candidates[:, :, 0] != pad).any(1).all()
    ):
        raise ValueError("Missing utterance, acoustic prefix or reference answers")
    sizes = (prompt != pad).sum(1)
    lengths = torch.zeros(n, dtype=torch.long)
    generated = torch.full((n, cap), pad, dtype=torch.long)
    for size in sizes.unique():
        for idx in torch.where(sizes == size)[0].split(batch):
            words, used = decode.greedy_tokens(
                decoder, prompt[idx, : int(size)], pad, cfg["stops"], cap, branches, slots[idx]
            )
            generated[idx], lengths[idx] = words.cpu(), used.cpu()
    logp = torch.zeros(candidates.shape[:2], dtype=torch.float32)
    row, col = torch.where(candidates[:, :, 0] != pad)
    for r, c in zip(row.split(batch), col.split(batch), strict=True):
        logp[r, c] = decode.sequence_log_probabilities(
            grader, prompt[r], candidates[r, c], pad, branches, slots[r], chunk=cfg["vocab_chunk"]
        ).cpu()
    for current in range(1, candidates.shape[1]):
        for earlier in range(current):
            same = (candidates[:, current] == candidates[:, earlier]).all(1)
            logp[same, current] = logp[same, earlier]
    return {
        "generated": generated.numpy().astype(np.int32),
        "lengths": lengths.numpy().astype(np.int32),
        "logp": logp.numpy(),
    }


def swap_audio(data):
    order = context.permutation(data["text"])
    if (
        not torch.equal(data["text"][order], data["text"])
        or not torch.equal(data["candidates"][order], data["candidates"])
        or torch.any(order == torch.arange(len(order)))
    ):
        raise ValueError("Exchange must preserve script and candidates and move every turn")
    return data | {k: data[k][order] for k in ("audio", "small")}


def predict(lm, data, bank, cfg, bridge, name, rule):
    if name not in NAMES:
        raise ValueError("Unknown conditioned arm")
    if name in ("legacy", "text", "direction"):
        key = PRIMARY if name == "direction" else name
        fields, module, control = parent.intervention(bridge, data, bank, key)
        return gpu.predictions(lm, fields, cfg, "paired", module, control)
    anchor = guide.Reference(bridge, {"silent": "silent", "isolated": "audio"}.get(name, "clock"))
    if name == "clock":
        return gpu.translation.evaluate(lm, data, cfg, "small", anchor)
    active = bridge
    if name != "small_contrast":
        source = PRIMARY if name in ("silent", "exchanged", "isolated") else name
        data, active, _ = parent.intervention(bridge, data, bank, source)
    if name == "exchanged":
        data = swap_audio(data)
    return evaluate(lm, data, cfg, active, anchor, rule)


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
    rule = guide.Rule(plan["inference"]["alpha"], plan["inference"]["relative_probability"])
    report = {}
    with frozen.adapters.connected(model):
        for name in output_names(plan):
            start = time.perf_counter()
            pred = predict(model, data, bank, cfg, frozen.bridge, name, rule)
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
            predict(model, data, bank, cfg, frozen.bridge, "small_contrast", guide.Rule(0)), direct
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
        "plan": signature["files"]["guidance.json"],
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
