import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from inkling_duplex.certainty_tokens import CertaintyTokens
from inkling_duplex.timed_bridge import TimedBridge, validate_mask

if __package__:
    from scripts import v6_reply_gpu as reply
else:
    import v6_reply_gpu as reply

ARMS = [
    "small",
    "small_shuffled",
    "small_clock",
    "wide",
    "wide_shuffled",
    "codebook",
    "codebook_shuffled",
]


def settings(design, crema):
    task = design["reply"]
    base = crema["frozen"]
    if (
        task["order"] != ["tentative", "firm"]
        or task["token_id"] != base["audio_start_pad_end"][1]
        or task["codebook"]["entries"] != 2
        or task["codebook"]["slots"] != 8
        or task["codebook"]["width"] != base["embedding_dimension"]
        or task["core"] != ARMS[:5]
        or task["init"] != ["paired", "paired", "paired", "wide", "wide"]
        or task["train"]["body_trainable"]
    ):
        raise ValueError("Incompatible English and certainty protocols")
    return (
        base
        | crema["training"]
        | task["train"]
        | {
            "arms": ARMS,
            "table_lr": task["codebook"]["lr"],
            "widths": {k: crema["widths"][k] for k in ("small", "wide")},
        }
    )


def schedule(epoch, seed):
    if not 1 <= epoch <= 8:
        raise ValueError("Expected a registered epoch")
    gen = torch.Generator().manual_seed(seed + epoch)
    order = torch.randperm(24, generator=gen)
    flips = torch.randperm(24, generator=gen) < 12
    plain = torch.randperm(6, generator=gen) + 48
    return [
        (ids.tolist(), flips[ids].tolist(), extra.tolist())
        for ids, extra in zip(order.split(6), plain.split([2, 1, 2, 1]), strict=True)
    ]


def validate(x, cfg):
    start, audio, end = cfg["audio_start_pad_end"]
    pad = cfg["pad"]
    if set(x) != {"small", "wide", "pairs", "target", "fixed_audio", "audio"}:
        raise ValueError("Unexpected public training arrays")
    pairs = x["pairs"]
    if pairs.dtype != torch.long or not torch.equal(pairs, torch.arange(48).reshape(24, 2).flip(1)):
        raise ValueError("Expected ordered requested tentative and firm pairs")
    for key in ("audio", "fixed_audio", "target"):
        u = x[key]
        if (
            u.ndim != 2
            or len(u) != 54
            or u.dtype != torch.long
            or u.min() < 0
            or u.shape[1] > cfg["max_reply" if key == "target" else "max_prompt"]
            or (u[:, 0] == pad).any()
            or ((u[:, 1:] != pad) & (u[:, :-1] == pad)).any()
        ):
            raise ValueError("Malformed right-padded prompts or targets")
    for key, width in cfg["widths"].items():
        contents = x[key]
        if (
            contents.ndim != 3
            or len(contents) != 54
            or contents.shape[2] != width + 4
            or contents.dtype != torch.float32
            or not torch.equal(validate_mask(contents).sum(1), (x["audio"] == audio).sum(1))
        ):
            raise ValueError("Invalid acoustic clock or representation")
    if not torch.equal(x["small"][..., -4:], x["wide"][..., -4:]):
        raise ValueError("Unmatched clocks across compared models")
    stripped = []
    for i in range(54):
        prompts = []
        for key in ("audio", "fixed_audio"):
            values = x[key][i]
            tokens = values[values != pad].tolist()
            n = tokens.count(audio)
            if (
                tokens.count(start) != 1
                or tokens.count(end) != 1
                or n < 1
                or key == "fixed_audio"
                and n != 8
            ):
                raise ValueError("Unexpected acoustic prefix")
            p = tokens.index(start)
            if tokens[p : p + n + 2] != [start] + [audio] * n + [end]:
                raise ValueError("Non-contiguous acoustic prefix")
            prompts.append(tokens[:p] + tokens[p + n + 2 :])
        if prompts[0] != prompts[1] or i < 48 and i % 2 and prompts[0] != stripped[-1]:
            raise ValueError("Language changed under acoustic intervention")
        stripped.append(prompts[0])
        seq = x["target"][i]
        ids = seq[seq != pad].tolist()
        if (
            len(ids) < 2
            or ids[-1] != cfg["stops"][0]
            or set(ids[:-1]) & {start, audio, end, *cfg["stops"]}
        ):
            raise ValueError("Unexpected reserved token or reply ending")
    if (x["target"][:48:2] == x["target"][1:48:2]).all(1).any():
        raise ValueError("Two identical candidate completions")


def batch_data(x, arm, batch):
    if arm not in ARMS:
        raise ValueError("Unknown arm")
    indices, flags, extra = batch
    pairs = x["pairs"][indices]
    gold = pairs
    if arm.endswith("_shuffled"):
        gold = torch.where(torch.tensor(flags, dtype=torch.bool)[:, None], pairs.flip(1), pairs)
    extras = torch.tensor(extra, dtype=torch.long)
    rows = torch.cat([pairs.flatten().repeat_interleave(2), extras])
    targets = torch.cat([gold[:, [0, 1, 1, 0]].flatten(), extras])
    if arm.startswith("codebook"):
        probabilities = torch.eye(2)[[0, 0, 1, 1] * len(indices) + [0] * len(extra)]
        return x["fixed_audio"][rows], x["target"][targets], probabilities
    features = x[arm.split("_")[0]][rows]
    if arm == "small_clock":
        features[..., :-4] = 0
    return x["audio"][rows], x["target"][targets], features


def decode(arm, weights):
    if arm not in ARMS:
        raise ValueError("Unknown certainty model")
    if arm.startswith("codebook"):
        return CertaintyTokens.restore(weights)
    return TimedBridge.restore(weights)


def update(lm, bridge, optimizer, data, batch, arm, cfg):
    optimizer.zero_grad(set_to_none=True)
    ids, flipped, plain = batch
    loss = 0.0
    for start in range(0, len(ids), cfg["micro_pairs"]):
        span = slice(start, start + cfg["micro_pairs"])
        inputs = batch_data(data, arm, (ids[span], flipped[span], []))
        scores = reply.log_scores(lm, bridge, inputs, cfg)
        part = reply.objective(scores, cfg).sum() / (2 * len(ids))
        part.backward()
        loss += float(part.detach())
    examples = batch_data(data, arm, ([], [], plain))
    penalty = -0.25 * reply.log_scores(lm, bridge, examples, cfg).mean()
    penalty.backward()
    torch.nn.utils.clip_grad_norm_(bridge.parameters(), cfg["clip"], error_if_nonfinite=True)
    optimizer.step()
    return loss + float(penalty.detach())


def experiment(lm, data, init, cfg, out):
    validate(data, cfg)
    if (
        lm.training
        or any(p.requires_grad for p in lm.parameters())
        or set(init) != {"small", "wide"}
    ):
        raise ValueError("Frozen language model and both CREMA adapters required")
    embeddings = lm.get_input_embeddings().weight
    device = embeddings.device
    rms = float(embeddings[:4096].float().square().mean().sqrt())
    result = {}
    for arm in cfg["arms"]:
        torch.manual_seed(cfg["seed"])
        coded = arm.startswith("codebook")
        net = (
            (
                CertaintyTokens(embeddings.shape[1], rms, cfg["audio_start_pad_end"][1])
                if coded
                else decode(arm, init[arm.split("_")[0]])
            )
            .to(device)
            .train()
        )
        before = [p.detach().clone() for p in net.parameters()]
        lr = cfg["table_lr"] if coded else cfg["lr"]
        optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=cfg["weight_decay"])
        losses = []
        swaps = []
        updates = 0
        for e in range(1, cfg["epochs"] + 1):
            batches = schedule(e, cfg["seed"])
            flips = sum(sum(x[1]) for x in batches) if arm.endswith("_shuffled") else 0
            swaps.append(flips)
            values = [update(lm, net, optimizer, data, b, arm, cfg) for b in batches]
            losses.append(sum(values) / len(values))
            updates += len(batches)
            print(arm, e, round(losses[-1], 6), flush=True)
        path = out / (arm + ".pt")
        torch.save(net.export(), path)
        restored = (
            decode(arm, torch.load(path, map_location="cpu", weights_only=True)).eval().to(device)
        )
        with torch.no_grad():
            inputs = batch_data(data, arm, ([0], [False], [48]))
            scores = reply.log_scores(lm, net.eval(), inputs, cfg)
            check = reply.log_scores(lm, restored, inputs, cfg)
            error = float((scores - check).abs().max())
            delta = max(
                float((a - b).abs().max()) for a, b in zip(before, net.parameters(), strict=True)
            )
        if (
            not math.isfinite(error)
            or error > 0.005
            or not math.isfinite(delta)
            or delta <= 0
            or any(p.grad is not None for p in lm.parameters())
            or not np.isfinite(losses).all()
        ):
            raise ValueError("Training, replay or frozen-parameter check failed")
        result[arm] = {
            "updates": updates,
            "paired": 24,
            "overrides": 6,
            "losses": losses,
            "swaps": swaps,
            "replay_error": error,
            "delta": delta,
            "trainable": sum(p.numel() for p in net.parameters()),
        }
    return result


def tensors(arrays):
    converted = {}
    for k, v in arrays.items():
        if v.dtype not in (np.float32, np.int32, np.int64):
            raise ValueError("Unexpected training dtype")
        converted[k] = torch.from_numpy(v) if v.dtype == np.float32 else torch.LongTensor(v)
    return converted


def bundle(folder, job):
    request = json.loads((folder / "request.json").read_bytes())
    assets = request["files"]
    if (
        request["job"] != job
        or request["study"] != "firm_adapt"
        or any(reply.qa.digest(folder / name) != sha for name, sha in assets.items())
    ):
        raise ValueError("Changed certainty training inputs")
    prepared = json.loads((folder / "inputs.json").read_bytes())
    model = json.loads((folder / "crema.json").read_bytes())
    protocol = json.loads((folder / "plan.json").read_bytes())
    if (
        prepared["rows"] != 54
        or prepared["data"] != assets["training.npz"]
        or prepared["plan"] != assets["plan.json"]
        or protocol["reply_plan_sha256"] != assets["crema.json"]
        or prepared["crema"] != {k + ".pt": assets[k + ".pt"] for k in ("small", "wide")}
    ):
        raise ValueError("Wrong public features or initial models")
    cfg = settings(protocol, model) | {"stops": prepared["stops"]}
    packed = reply.qa.verified(folder / "training.npz", prepared["data"])
    data = tensors(packed)
    validate(data, cfg)
    weights = {}
    for key, width in cfg["widths"].items():
        source = torch.load(folder / (key + ".pt"), map_location="cpu", weights_only=True)
        bridge = TimedBridge.restore(source)
        if (
            bridge.cfg.width != width + 4
            or bridge.cfg.embedding != cfg["embedding_dimension"]
            or bridge.cfg.pad != cfg["audio_start_pad_end"][1]
            or bridge.cfg.slots != 1
        ):
            raise ValueError("Conflicting source bridge topology")
        weights[key] = source
    return cfg, prepared, data, weights


def run(job, folder, out):
    os.environ.update(
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
    )
    import transformers

    started = time.monotonic()
    cfg, prepared, data, weights = bundle(folder, job)
    device = torch.cuda.get_device_name()
    if "T4" not in device or transformers.__version__ != cfg["transformers"]:
        raise ValueError("Unexpected accelerator or language library")
    lm = reply.qa.load_model(cfg, prepared)
    out.mkdir(exist_ok=True)
    study = experiment(lm, data, weights, cfg, out)
    record = {
        "job": job,
        "spec": reply.qa.digest(folder / "request.json"),
        "device": device,
        "transformers": transformers.__version__,
        "torch": str(torch.__version__),
        "train": study,
        "parameters": sum(p.numel() for p in lm.parameters()),
        "peak": torch.cuda.max_memory_allocated(),
        "outputs": {a.name: reply.qa.digest(a) for a in sorted(out.iterdir())},
        "seconds": time.monotonic() - started,
    }
    (out / "complete.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print("complete", job, round(record["seconds"], 2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--job", required=True)
    run(cli.parse_args().job, Path("/content"), Path("/content/results"))
