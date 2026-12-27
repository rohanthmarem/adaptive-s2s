import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from inkling_duplex.delivery_tokens import DELIVERIES, SLOTS, DeliveryTokens

if __package__:
    from scripts import v6_reply_gpu as reply
else:
    import v6_reply_gpu as reply

qa = reply.qa


def alias(study):
    if study not in ("requested", "randomized"):
        raise ValueError("Unknown delivery study")
    return "paired" if study == "requested" else "shuffled"


def validate(arrays, cfg, n):
    if set(arrays) != {"pairs", "small", "audio", "target"} or type(n) is not int or n < 1:
        raise ValueError("Invalid training payload")
    inputs = {}
    for name, array in arrays.items():
        dtype = np.float32 if name == "small" else np.int32
        if (
            array.dtype != dtype
            or array.ndim != 2
            or not array.size
            or array.shape[0] != (n if name == "pairs" else 2 * n)
            or not np.isfinite(array).all()
            or (array < 0).any()
        ):
            raise ValueError("Invalid training array")
        value = torch.from_numpy(array)
        inputs[name] = value if name == "small" else value.long()
    pairs = inputs["pairs"]
    kinds = inputs["small"]
    if (
        not torch.equal(pairs, torch.arange(2 * n).reshape(n, 2))
        or kinds.shape != (2 * n, len(DELIVERIES))
        or not torch.all((kinds == 0) | (kinds == 1))
        or torch.any(kinds.sum(1) != 1)
        or torch.any((kinds[::2] == kinds[1::2]).all(1))
    ):
        raise ValueError("Expected two distinct requested readings per pair")
    prompt = inputs["audio"]
    targets = inputs["target"]
    pad = cfg["pad"]
    start, slot, end = cfg["audio_start_pad_end"]
    if (
        not torch.equal(prompt[::2], prompt[1::2])
        or prompt.size(1) > cfg["max_prompt"]
        or targets.size(1) > cfg["max_reply"]
        or torch.any((prompt == slot).sum(1) != SLOTS)
        or torch.any((prompt == start).sum(1) != 1)
        or torch.any((prompt == end).sum(1) != 1)
    ):
        raise ValueError("Unmatched wording or invalid conditioning length")
    spans = prompt.unfold(1, SLOTS + 2, 1)
    pattern = torch.tensor([start] + [slot] * SLOTS + [end])
    if not torch.all((spans == pattern).all(-1).any(1)):
        raise ValueError("Split audio marker span")
    for seq in (prompt, targets):
        if torch.any(seq[:, 0] == pad) or torch.any((seq[:, :-1] == pad) & (seq[:, 1:] != pad)):
            raise ValueError("Expected right padding")
    length = (targets != pad).sum(1)
    total = (length + (prompt != pad).sum(1)).reshape(-1, 2).sum(1)
    forbidden = torch.tensor([start, slot, end, *cfg["stops"][1:]])
    if (
        torch.any(length < 2)
        or torch.any((targets != pad) & torch.isin(targets, forbidden))
        or torch.any(total > cfg["max_training_pair_tokens"])
        or torch.any((targets == cfg["stops"][0]).sum(1) != 1)
        or torch.any(targets[torch.arange(2 * n), length - 1] != cfg["stops"][0])
    ):
        raise ValueError("Invalid student target or pair budget")
    return inputs


def loaded(root, part, manifest, cfg):
    if part not in ("train", "validation"):
        raise ValueError("Only language supervision can be loaded here")
    info = manifest["inputs"][part]
    expected = cfg["expected_train_pairs"] if part == "train" else cfg["expected_dev_pairs"]
    if (part == "validation" and info["over_limit"]) or info["pairs"] + len(
        set(info["over_limit"])
    ) != expected:
        raise ValueError("Changed development or training size")
    arrays = qa.verified(root / (part + ".npz"), info["sha256"])
    values = validate(arrays, cfg, info["pairs"])
    answers = values["target"]
    if (
        int((answers[::2] == answers[1::2]).all(1).sum()) != info["duplicates"]
        or answers.size(1) != info["max_reply"]
        or values["audio"].size(1) != info["max_prompt"]
    ):
        raise ValueError("Language metadata disagrees with arrays")
    return values


def initialize(lm, cfg):
    weights = lm.get_input_embeddings().weight
    if weights.shape[1] != cfg["embedding_dimension"]:
        raise ValueError("Vocabulary embedding width mismatch")
    rms = float(weights[:4096].float().square().mean().sqrt())
    torch.manual_seed(cfg["seed"])
    model = DeliveryTokens(weights.shape[1], rms)
    if model.cfg.pad != cfg["audio_start_pad_end"][1]:
        raise ValueError("Wrong audio token")
    return model.to(weights.device)


def fingerprint(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def smoke(lm, train, cfg):
    settings = cfg["wiring"]
    indices = torch.arange(settings["pairs"])
    if len(indices) > len(train["pairs"]):
        raise ValueError("Too few training pairs for verification")
    bridge = initialize(lm, cfg)
    optimizer = reply.optimizer_for(bridge, cfg)
    unchanged = torch.zeros(len(indices), dtype=torch.bool)

    def cost():
        scores = reply.paired_predictions(lm, bridge, train, "paired", cfg, indices)
        return float(reply.objective(scores, cfg).mean())

    start = cost()
    for _ in range(settings["steps"]):
        reply.train_step(lm, bridge, train, indices, unchanged, "paired", cfg, optimizer)
    end = cost()
    if not end < start or any(p.grad is not None for p in lm.parameters()):
        raise ValueError("Failed to train audio tokens with the frozen model")
    print("wiring", start, end, flush=True)
    return {"initial": start, "final": end}


def fit(lm, train, dev, study, cfg, path):
    arm = alias(study)
    bridge = initialize(lm, cfg)
    signature = fingerprint(bridge.codes)
    opt = reply.optimizer_for(bridge, cfg)
    n = len(train["pairs"])
    epochs, validation, training, orders, swaps = [], [], [], [], []
    state = None
    best = None
    started = time.perf_counter()
    for epoch in range(1, cfg["epochs"] + 1):
        order = torch.randperm(n, generator=torch.Generator().manual_seed(cfg["seed"] + epoch))
        swap = reply.exchange(n, epoch, cfg["seed"])
        orders.append(fingerprint(order))
        swaps.append(int(swap.sum()) if study == "randomized" else 0)
        total = 0.0
        for step, batch in enumerate(order.split(cfg["batch_pairs"]), 1):
            total += len(batch) * reply.train_step(lm, bridge, train, batch, swap, arm, cfg, opt)
            if step % 40 == 0:
                print(study, epoch, step, round(time.perf_counter() - started, 1), flush=True)
        training.append(total / n)
        scores = reply.paired_predictions(lm, bridge, dev, arm, cfg)
        cost = float(reply.objective(scores.double(), cfg).mean())
        if best is None or cost < validation[best]:
            best = epoch - 1
            state = bridge.export()
        epochs.append(scores)
        validation.append(cost)
        print(
            study,
            epoch,
            round(total / n, 6),
            round(cost, 6),
            best + 1,
            round(time.perf_counter() - started, 1),
            flush=True,
        )
    torch.save(state, path)
    final = DeliveryTokens.restore(torch.load(path, weights_only=True, map_location="cpu")).to(
        bridge.codes.device
    )
    replay = reply.paired_predictions(lm, final, dev, arm, cfg)
    error = float((replay - epochs[best]).abs().max())
    if error > cfg["restore_tolerance"] or not torch.equal(
        torch.sign(epochs[best][::2] - epochs[best][1::2]), torch.sign(replay[::2] - replay[1::2])
    ):
        raise ValueError("Validation preference changed after restore")
    return torch.stack(epochs), {
        "epoch": best + 1,
        "training": training,
        "validation": validation,
        "swaps": swaps,
        "orders": orders,
        "initial": signature,
        "rms": bridge.rms,
        "parameters": bridge.trainable,
        "replay_error": error,
    }


def experiment(lm, plan, manifest, root, out, study):
    alias(study)
    if (
        lm.training
        or any(p.requires_grad for p in lm.parameters())
        or set(manifest["inputs"]) != {"train", "validation"}
        or plan["table"]["posterior_order"] != list(DELIVERIES)
        or plan["table"]["dimensions"]
        != [len(DELIVERIES), SLOTS, plan["frozen"]["embedding_dimension"]]
    ):
        raise ValueError("Invalid model, vocabulary or language split")
    cfg = plan["frozen"] | plan["training"] | {"stops": manifest["stops"]}
    train, dev = [loaded(root, k, manifest, cfg) for k in ("train", "validation")]
    wiring = smoke(lm, train, cfg)
    epochs, info = fit(lm, train, dev, study, cfg, out / "table.pt")
    np.save(out / "validation.npy", epochs.numpy(), allow_pickle=False)
    return {"wiring": wiring, "fit": info}


def run(job, study, root, out, source):
    os.environ.update(
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
    )
    import transformers

    started = time.perf_counter()
    if qa.digest(root / "source.json") != source:
        raise ValueError("Changed upload manifest")
    signatures = json.loads((root / "source.json").read_bytes())
    if (
        signatures["study"] != study
        or qa.digest(Path(__file__)) != signatures["trainer"]
        or any(qa.digest(root / k) != v for k, v in signatures["files"].items())
    ):
        raise ValueError("Changed training payload")
    manifest = json.loads((root / "inputs.json").read_bytes())
    plan = json.loads((root / "plan.json").read_bytes())
    device = torch.cuda.get_device_name()
    if (
        "T4" not in device
        or transformers.__version__ != plan["frozen"]["transformers"]
        or manifest["design"] != qa.digest(root / "plan.json")
    ):
        raise ValueError("Unexpected GPU, library or experimental design")
    out.mkdir(exist_ok=True)
    lm = qa.load_model(plan["frozen"], manifest)
    info = {
        "job": job,
        "source": source,
        "study": study,
        "inputs": qa.digest(root / "inputs.json"),
        "plan": manifest["design"],
        "device": device,
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "lm_parameters": sum(p.numel() for p in lm.parameters()),
    }
    print(info, flush=True)
    info.update(experiment(lm, plan, manifest, root, out, study))
    info["peak_bytes"] = torch.cuda.max_memory_allocated()
    info["outputs"] = {x.name: qa.digest(x) for x in sorted(out.iterdir())}
    info["seconds"] = time.perf_counter() - started
    (out / "complete.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    print("complete", job, round(info["seconds"], 1), flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--job", required=True)
    args.add_argument("--study", choices=["requested", "randomized"], required=True)
    args.add_argument("--source", required=True)
    parsed = args.parse_args()
    run(parsed.job, parsed.study, Path("/content"), Path("/content/results"), parsed.source)
