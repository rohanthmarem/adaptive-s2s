import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

if __package__:
    from scripts import v6_reply_lora_gpu as tuning
else:
    import v6_reply_lora_gpu as tuning

STUDY = "grounded_reply"
FITS = {
    "core_first": ["core_first", "paired"],
    "core_last": ["core_last", "paired"],
    "shuffled": ["core_first", "shuffled"],
    "timing": ["core_first", "timing"],
}
ARMS = [
    "original",
    "original_text",
    "core_first",
    "core_first_text",
    "core_last",
    "core_last_text",
    "shuffled",
    "timing",
    "constant",
]


def lengths(ids, pad):
    if ids.ndim != 2 or ids.dtype != torch.long or not ids.numel() or ids.min() < 0:
        raise ValueError("Invalid tokens")
    valid = ids != pad
    if not valid[:, 0].all() or torch.any((~valid[:, :-1]) & valid[:, 1:]):
        raise ValueError("Only right padding allowed")
    return valid.long().sum(1)


def validate(train, val, cfg):
    if set(train) != {"small", "audio", "pairs", "core_first", "core_last"} or set(val) != {
        "small",
        "audio",
        "text",
    }:
        raise ValueError("Unexpected language or acoustic fields")
    pad = cfg["pad"]
    start, slot, end = cfg["audio_start_pad_end"]
    for split in (train, val):
        prompts = split["audio"]
        items = split["small"]
        n = lengths(prompts, pad)
        if (
            items.ndim != 3
            or items.shape[0] != len(n)
            or items.shape[2] != cfg["width"] + 4
            or items.dtype != torch.float32
            or not torch.isfinite(items).all()
        ):
            raise ValueError("Malformed slot data")
        counts = tuning.gpu.validate_mask(items).sum(1)
        origin = (prompts == start).long().argmax(1)
        positions = torch.arange(prompts.shape[1])[None, :] - origin[:, None]
        if not (
            torch.all((prompts == start).sum(1) == 1)
            and torch.equal(prompts == slot, (positions > 0) & (positions <= counts[:, None]))
            and torch.equal(prompts == end, positions == counts[:, None] + 1)
            and torch.all(origin + counts + 1 < n)
            and counts.min() > 0
        ):
            raise ValueError("Unaligned audio sequence")
    if (
        len(lengths(val["text"], pad)) != len(val["small"])
        or torch.isin(val["text"], torch.tensor([start, slot, end])).any()
    ):
        raise ValueError("Text control leaks acoustics")
    pairs = train["pairs"]
    count = len(train["small"])
    if (
        pairs.ndim != 2
        or pairs.shape[1] != 2
        or pairs.dtype != torch.long
        or not len(pairs)
        or pairs.min() < 0
        or pairs.max() >= count
        or len(torch.unique(pairs)) != count
        or torch.any(pairs[:, 0] == pairs[:, 1])
    ):
        raise ValueError("Invalid training pairs")
    first, last = train["core_first"], train["core_last"]
    if first.shape != last.shape or len(first) != count or not torch.all((first != last).any(1)):
        raise ValueError("Missing order contrast")
    expected = lengths(first, pad)
    if expected.max() > cfg["max_new_tokens"]:
        raise ValueError("Reply batch too wide")
    for target in (first, last):
        sizes = lengths(target, pad)
        q, p = pairs.unbind(1)
        if (
            not torch.equal(sizes, expected)
            or not torch.equal(sizes[q], sizes[p])
            or not torch.all((target[q] != target[p]).any(1))
            or torch.any(torch.isin(target, torch.tensor([start, slot, end])))
            or not torch.equal(
                target == cfg["stops"][0],
                torch.arange(target.shape[1])[None, :] == sizes[:, None] - 1,
            )
        ):
            raise ValueError("Invalid contrast or stop position")


def inputs(train, arm):
    if arm not in FITS:
        raise ValueError("Unknown intervention")
    target, mode = FITS[arm]
    return {
        "audio": train["audio"],
        "small": train["small"],
        "pairs": train["pairs"],
        "target": train[target],
    }, mode


def fit(model, train, cfg, options, name, path):
    data, arm = inputs(train, name)
    gpu = tuning.gpu
    joint, optimizer = tuning.prepare(model, data, arm, cfg, options)
    count = len(data["pairs"])
    if cfg["epochs"] != 2:
        raise ValueError("Fixed epoch-two comparison")
    init = tuning.audit.hash_tensors(joint.state_dict().items())
    losses = []
    swaps = []
    orders = []
    steps = 0
    start = time.perf_counter()
    with joint.adapters.connected(model):
        for epoch in range(1, cfg["epochs"] + 1):
            order = torch.randperm(
                count, generator=torch.Generator().manual_seed(cfg["seed"] + epoch)
            )
            swap = gpu.exchange(count, epoch, cfg["seed"])
            orders.append(tuning.audit.hash_tensors([("ids", order)]))
            swaps.append(int(swap.sum()) if arm == "shuffled" else 0)
            total = 0.0
            for batch in order.split(cfg["batch_pairs"]):
                total += len(batch) * gpu.train_step(
                    model, joint, data, batch, swap, arm, cfg, optimizer
                )
                steps += 1
            if not all(joint.adapters.coverage()) or not np.isfinite(total):
                raise ValueError("Incomplete layer coverage or objective")
            losses.append(total / count)
            print(
                name, epoch, round(losses[-1], 6), round(time.perf_counter() - start, 1), flush=True
            )
    snapshot = tuning.audit.hash_tensors(joint.state_dict().items())
    torch.save(joint.export(), path)
    record = {
        "epoch": cfg["epochs"],
        "init": init,
        "steps": steps,
        "losses": losses,
        "swaps": swaps,
        "orders": orders,
        "state": snapshot,
        "teacher_sequences": 4 * count * cfg["epochs"],
        "parameters": sum(p.numel() for p in joint.parameters()),
        "projection": joint.bridge.trainable,
        "targets": joint.adapters.names,
    }
    del joint, optimizer
    restored = tuning.Joint.restore(model, options, path)
    if tuning.audit.hash_tensors(restored.state_dict().items()) != snapshot or init == snapshot:
        raise ValueError("Adapter reload or training failed")
    return record


@torch.no_grad()
def generate(model, joint, data, cfg, mode, control=None):
    if control not in ("text", "constant", None) or mode not in ("paired", "timing", "shuffled"):
        raise ValueError("Unknown presentation")
    text_only = control == "text"
    ids = data["text" if text_only else "audio"]
    acoustic = None if text_only else tuning.gpu.features(data, mode)
    if control:
        _, order, inverse = np.unique(ids.numpy(), axis=0, return_index=True, return_inverse=True)
        order = torch.from_numpy(order)
    else:
        order = torch.arange(len(ids))
        inverse = np.arange(len(ids))
    sizes = lengths(ids[order], cfg["pad"])
    number = cfg["max_new_tokens"]
    tokens = torch.empty((len(order), number), dtype=torch.long)
    taken = torch.zeros(len(order), dtype=torch.long)
    for length in sizes.unique():
        indices = torch.where(sizes == length)[0]
        for selected in indices.split(cfg["batch"]):
            rows = order[selected]
            result, stop = tuning.gpu.translation.greedy_tokens(
                model,
                ids[rows, : int(length)],
                cfg["pad"],
                cfg["stops"],
                number,
                None if text_only else joint,
                None if text_only else acoustic[rows],
                control == "constant",
            )
            tokens[selected] = result.cpu()
            taken[selected] = stop.cpu()
    if (taken < 1).any() or (taken > number).any():
        raise ValueError("Incomplete development generations")
    return {
        k: v.numpy()[inverse.reshape(-1)].astype(np.int32)
        for k, v in (("generated", tokens), ("lengths", taken))
    }


def experiment(model, original, out, train, val, cfg, options):
    if any(out.iterdir()):
        raise FileExistsError("Nonempty trial directory")
    validate(train, val, cfg)
    if model.training or any(p.requires_grad or p.grad is not None for p in model.parameters()):
        raise ValueError("Expected frozen body")
    wiring = tuning.smoke(model, inputs(train, "core_first")[0], cfg, options)
    arms = {}
    for name in FITS:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        stats = fit(model, train, cfg, options, name, out / (name + ".pt"))
        arms[name] = stats | {
            "seconds": time.perf_counter() - start,
            "peak_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
        }
    if (
        len({r["init"] for k, r in arms.items() if k != "timing"}) != 1
        or len({tuple(r["orders"]) for r in arms.values()}) != 1
    ):
        raise ValueError("Unmatched initialization or training order")
    decoded = {}
    for name in ("original", *FITS):
        mode = FITS[name][1] if name in FITS else "paired"
        src = original if name == "original" else out / (name + ".pt")
        joint = tuning.Joint.restore(model, options, src)
        if (
            name != "original"
            and tuning.audit.hash_tensors(joint.state_dict().items()) != arms[name]["state"]
        ):
            raise ValueError("Changed inference checkpoint")
        with joint.adapters.connected(model):
            for condition in ARMS:
                owner = "core_first" if condition == "constant" else condition.removesuffix("_text")
                if owner != name:
                    continue
                control = (
                    "text"
                    if condition.endswith("_text")
                    else ("constant" if condition == "constant" else None)
                )
                started = time.perf_counter()
                values = generate(model, joint, val, cfg, mode, control)
                decoded[condition] = {
                    "seconds": time.perf_counter() - started,
                    "rows": len(values["lengths"]),
                }
                np.savez(out / (condition + ".npz"), **values)
                print("generated", condition, flush=True)
        del joint
    if sorted(decoded) != sorted(ARMS) or any(p.grad is not None for p in model.parameters()):
        raise ValueError("Incomplete generation or unexpected gradient")
    outcome = {
        "wiring": wiring,
        "arms": arms,
        "decoded": decoded,
        "body_after": tuning.audit.model_hash(model),
    }
    tuning.audit.verify(outcome, cfg["wiring"]["pairs"])
    return outcome


FIELDS = {
    "train": {"small", "audio", "pairs", "core_first", "core_last"},
    "val": {"small", "audio", "text"},
}


def numeric_packet(path, expected, part):
    if (
        part not in FIELDS
        or path.name != part + ".npz"
        or path.is_symlink()
        or tuning.gpu.qa.digest(path) != expected
    ):
        raise ValueError("Unknown or altered partition")
    result = {}
    with np.load(path, allow_pickle=False) as packet:
        if len(packet.files) != len(FIELDS[part]) or set(packet.files) != FIELDS[part]:
            raise ValueError("Unexpected packet fields")
        for key in packet.files:
            data = packet[key]
            if key == "small":
                if data.dtype != np.float32:
                    raise ValueError("Wrong acoustic precision")
                result[key] = torch.from_numpy(data)
            else:
                if data.dtype not in (np.int32, np.int64):
                    raise ValueError("Nonintegral tokens or indices")
                result[key] = torch.from_numpy(data).long()
    return result


SCRIPTS = (
    "v6_prosem_qwen_gpu",
    "v6_translate_gpu",
    "v6_reply_gpu",
    "v6_decoder_device",
    "v6_decoder_scale_gpu",
    "v6_reply_lora_gpu",
    "v6_reply_reduction",
    "v6_grounded_gpu",
)
MODULES = (
    "adaptive_s2s/audio_hnet",
    "adaptive_s2s/utterance_tokens",
    "inkling_duplex/qwen_audio_bridge",
    "inkling_duplex/acoustic_generation",
    "inkling_duplex/utterance_bridge",
    "inkling_duplex/timed_bridge",
    "inkling_duplex/reply_lora",
)
PAYLOAD = {"trial.json", "train.npz", "val.npz", "original.pt"}
SOURCES = {k + ".py" for k in SCRIPTS + MODULES}
OUTPUTS = {x + ".pt" for x in FITS} | {x + ".npz" for x in ARMS}


def configuration(root, study, source):
    digest = tuning.gpu.qa.digest
    marker = root / "source.json"
    if study != STUDY or digest(marker) != source:
        raise ValueError("Unexpected grounded study or source digest")
    signature = json.loads(marker.read_bytes())
    files = signature["files"]
    if (
        signature["study"] != STUDY
        or set(files) != PAYLOAD | SOURCES
        or any((root / k).is_symlink() or digest(root / k) != v for k, v in files.items())
        or signature["trainer"] != files["v6_grounded_gpu.py"]
    ):
        raise ValueError("Unexpected grounded study files")
    trial = json.loads((root / "trial.json").read_bytes())
    cfg = trial["cfg"]
    if (
        trial["targets"] != signature["targets"]
        or trial["original"] != files["original.pt"]
        or trial["arms"] != ARMS
        or trial["fits"] != FITS
        or cfg["epochs"] != 2
        or cfg["width"] != 320
        or cfg["max_new_tokens"] != 40
        or cfg["stops"] != [248046, 248044]
        or cfg["seed"] != trial["options"]["seed"]
        or cfg["seed"] != 25104
        or set(trial["model"]) != {"config.json"}
    ):
        raise ValueError("Changed fixed training configuration")
    return signature, trial


def run(job, study, source, root, out):
    os.environ.update(
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        TOKENIZERS_PARALLELISM="false",
    )
    import transformers

    started = time.perf_counter()
    signature, trial = configuration(root, study, source)
    cfg = trial["cfg"]
    device = torch.cuda.get_device_name()
    tuning.decoder.hardware.check(signature["hardware"], device, torch.cuda.is_bf16_supported())
    if (
        "T4" not in device.split()
        or transformers.__version__ != cfg["transformers"]
        or str(torch.__version__) != trial["torch"]
    ):
        raise ValueError("Changed control hardware or software")
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Cannot overwrite an earlier run")
    train, val = [
        numeric_packet(root / (k + ".npz"), signature["files"][k + ".npz"], k)
        for k in ("train", "val")
    ]
    if len(train["small"]) != 647 or len(train["pairs"]) != 405 or len(val["small"]) != 50:
        raise ValueError("Changed training or evaluation population")
    validate(train, val, cfg)
    model = tuning.gpu.qa.load_model(cfg, {"tokenizer": trial["model"]})
    if tuning.audit.model_hash(model) != trial["body"]:
        raise ValueError("Frozen control changed before training")
    info = {
        "job": job,
        "source": source,
        "study": study,
        "hardware": signature["hardware"],
        "device": device,
        "versions": {"transformers": transformers.__version__, "torch": str(torch.__version__)},
        "load_seconds": time.perf_counter() - started,
        "targets": trial["targets"],
        "order": trial["order"],
    }
    print("loaded", job, round(info["load_seconds"], 2), flush=True)
    info.update(experiment(model, root / "original.pt", out, train, val, cfg, trial["options"]))
    info["outputs"] = {p.name: tuning.gpu.qa.digest(p) for p in sorted(out.iterdir())}
    if set(info["outputs"]) != OUTPUTS:
        raise ValueError("Unexpected output inventory")
    info["seconds"] = time.perf_counter() - started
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
