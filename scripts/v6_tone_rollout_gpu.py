import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from inkling_duplex import tone_branch as branch

if __package__:
    from scripts import v6_tone_gpu as parent
else:
    import v6_tone_gpu as parent


STUDY = "tone_rollout"
PROGRAMS = (*parent.PROGRAMS, "v6_tone_rollout_gpu")
SOURCE = (*parent.SOURCE, "inkling_duplex/tone_branch.py")
PARTS = ("train", "initial")
PUBLIC = {"context.pt", "inputs.json", "settings.json", *(p + "_tone.npz" for p in PARTS)}
FILES = PUBLIC | set(SOURCE) | {k + ".py" for k in PROGRAMS}
ARTIFACTS = {"paths.npz", "teacher.npz"}
ANCHOR = "617badb6eb35a80d8e783bb5e855a0fb1ea144b1c7edbef356fd327df42b0271"
MODEL = "e65b8cf77b76236bbe3b9e3c3e7c8826e849798ea4c46fff9d82e3a5d3cfdf6d"


def ordinary(cfg, device):
    mask = branch.ordinary_mask(
        cfg["ordinary_exclusions"], cfg["stops"], size=cfg["vocab"], device=device
    )
    mask[cfg["reserved_start"] :] = False
    return mask


def packed(module, states, selection):
    active = selection.step.ge(0)
    embedded = module.weight.index_select(0, selection.ids.clamp_min(0).flatten())
    return {
        **selection._asdict(),
        "hidden": states.masked_fill(~active[:, None], 0),
        "embeddings": embedded.view(*selection.ids.shape, -1).masked_fill(
            selection.ids.lt(0)[..., None], 0
        ),
    }


def first_sites(module, states, logits, mask, live):
    picked = branch.first_eligible(logits, mask, live)
    rows = torch.arange(len(states), device=states.device)
    h = states[rows, picked.step.clamp_min(0)]
    return packed(module, h, picked)


def projections(bank, layer, head, support, n, cfg):
    chunk = cfg["head_chunk"]
    start = -chunk
    block = None
    aligned = []
    for group in bank.offsets.split(cfg["micro_groups"]):
        rows = group[group >= 0]
        values = group[..., :n].reshape(-1)
        indices = values.masked_fill(values < 0, rows[0])
        slots = torch.searchsorted(rows, indices)
        corrections = layer(bank.hidden.index_select(0, rows)).index_select(0, slots)
        first, last = rows[[0, -1]].tolist()
        z = head.weight.new_empty((len(indices), len(head.weight)))
        for index in range(first // chunk, last // chunk + 1):
            offset = index * chunk
            if offset != start:
                block = head(bank.hidden[offset : offset + chunk])
                aligned.append(
                    (block.index_select(1, support) == bank.base[offset : offset + chunk]).all()
                )
                start = offset
            selected = (indices >= offset) & (indices < offset + chunk)
            z[selected] = block.index_select(0, indices[selected] - offset)
        yield z.view(len(group) * 4, n, -1), corrections.view(len(group) * 4, n, 4, -1)
    if not torch.stack(aligned).all():
        raise ValueError("Teacher head replay mismatch")


def dense_error(z, labels, expected, live):
    gold = z.log_softmax(-1).gather(1, labels.clamp_min(0).reshape(-1, 1)).view_as(labels)
    return (gold - expected).abs().masked_fill(~live, 0).amax()


def teacher_window(
    bank, layer, head, offsets, labels, expected, support, ordinary_mask, full, correction, diagnose
):
    count, n = offsets.shape
    indices = offsets.clamp_min(0).flatten()
    live = offsets >= 0
    h = bank.hidden.index_select(0, indices)
    z = full.flatten(0, 1).float()
    base = bank.base.index_select(0, indices).float()
    corrections = correction.flatten(0, 1)
    if diagnose:
        subset = head(h).float()
        alternate = layer(h)
    result = []
    errors = []
    for code in range(4):
        ref_logits = base + corrections[:, code]
        z[:, support] = ref_logits
        target = expected[:, code]
        row = [dense_error(z, labels, target, live)]
        if diagnose:
            subset[:, support] = ref_logits
            row.append(dense_error(subset, labels, target, live))
            both = base + alternate[:, code]
            z[:, support] = both
            row.append(dense_error(z, labels, target, live))
            subset[:, support] = both
            row.append(dense_error(subset, labels, target, live))
            z[:, support] = ref_logits
        errors.append(torch.stack(row))
        record = first_sites(head, h.view(count, n, -1), z.view(count, n, -1), ordinary_mask, live)
        ref = labels.gather(1, record["step"].clamp_min(0)[:, None])
        match = (ref == record["ids"]) & (record["ids"] >= 0)
        record["slot"] = match.long().argmax(1).masked_fill(~match.any(1), -1)
        result.append(record)
    return {k: torch.stack([r[k] for r in result], dim=1) for k in result[0]}, torch.stack(
        errors
    ).amax(dim=0)


def teacher(model, layer, batch, support, cfg, *, diagnose=False):
    head = parent.cache.tied(model)
    device = head.weight.device
    start = parent.clock(device)
    bank = parent.teacher(model, batch, support, cfg)
    stats = parent.describe(bank, parent.clock(device) - start)
    if not 0 <= bank.max_error <= cfg["subset_normalization_max_abs"]:
        raise ValueError("Teacher normalization mismatch")
    token = torch.from_numpy(parent.score(bank, layer, cfg)).to(device)
    lengths = bank.offsets.ge(0).sum(-1)
    q, _, cap = bank.offsets.shape
    n = min(branch.WINDOW, cap)
    offsets = bank.offsets[..., :n].reshape(-1, n)
    labels = batch["targets"][..., :n].reshape(-1, n).to(device)
    reference = token[..., :n].transpose(1, 2).reshape(q * 4, 4, n)
    mask = ordinary(cfg, device)
    support = support.to(device)
    records = []
    errors = []
    begin = 0
    for dense, correction in projections(bank, layer, head, support, n, cfg):
        for i in range(0, len(dense), 8):
            section = slice(begin + i, begin + min(i + 8, len(dense)))
            r, err = teacher_window(
                bank,
                layer,
                head,
                offsets[section],
                labels[section],
                reference[section],
                support,
                mask,
                dense[i : i + 8],
                correction[i : i + 8],
                diagnose,
            )
            records.append(r)
            errors.append(err)
        begin += len(dense)
    if begin != len(offsets):
        raise ValueError("Missed teacher windows")
    checks = torch.stack(errors).amax(dim=0).tolist()
    if diagnose:
        stats["projection_replay"] = dict(
            zip(("original", "alternate_head", "alternate_readout", "both"), checks, strict=True)
        )
    error = checks[0]
    if not 0 <= error <= cfg["subset_normalization_max_abs"]:
        raise ValueError(f"Dense teacher score mismatch {error}")
    result = {}
    for name in records[0]:
        flat = torch.cat([r[name] for r in records])
        result[name] = flat.view(q, 4, 4, *flat.shape[2:]).transpose(1, 2).contiguous()
    result["anchor"] = token.sum(-1) / lengths[:, None]
    result["lengths"] = lengths
    stats.update(
        selected_gold_error=error,
        positions_checked=int((offsets >= 0).sum()) * 4,
        opportunities=int((result["step"] >= 0).sum()),
        all_seconds=parent.clock(device) - start,
    )
    return {k: t.cpu() for k, t in result.items()}, stats


def empty_sites(head):
    device = head.weight.device
    valid = torch.zeros(4, 4, device=device, dtype=torch.bool)
    valid[:, 0] = True
    return {
        "step": torch.full((4,), -1, device=device, dtype=torch.long),
        "ids": torch.full((4, 4), -1, device=device, dtype=torch.long),
        "logp": torch.zeros(4, 4, device=device, dtype=torch.float64),
        "valid": valid,
        "hidden": head.weight.new_zeros(4, head.weight.shape[1]),
        "embeddings": head.weight.new_zeros(4, 4, head.weight.shape[1]),
    }


def fork_once(sites, head, hidden, logits, ordinary_mask, step, live, tokens):
    selection = branch.first_eligible(
        logits[:4, None, :], ordinary_mask, live[:, None], offset=step
    )
    activated = selection.step >= 0
    record = packed(head, hidden[:4], selection)
    for k, a in record.items():
        sites[k].copy_(torch.where(activated.view(4, *([1] * (a.ndim - 1))), a, sites[k]))
    if (activated & (selection.ids[:, 0] != tokens[:4])).any():
        raise ValueError("Unstable greedy pivot")
    alternatives = selection.ids.T
    actions = tokens[:16].view(4, 4)
    if ((actions != actions[:1]) & live).any():
        raise ValueError("Anchor drift before an intervention")
    actions.copy_(torch.where(alternatives >= 0, alternatives, actions))


@torch.no_grad()
def explore(model, layer, prompt, support, cfg):
    head = model.get_output_embeddings()
    embed = model.get_input_embeddings()
    device = head.weight.device
    ids = support.to(device)
    mask = ordinary(cfg, device)
    codes = torch.arange(4, device=device)
    prompt = prompt[prompt >= 0].to(device)
    hidden_input = embed(prompt[None].expand(17, -1))
    stops = torch.tensor(cfg["stops"], device=device)
    done = torch.zeros(17, dtype=torch.bool, device=device)
    emitted = torch.full((17, cfg["cap"]), -1, dtype=torch.long, device=device)
    site = empty_sites(head)
    cache = None
    for j in range(cfg["cap"]):
        out = model.model(inputs_embeds=hidden_input, cache=cache, use_cache=True)
        cache = out.cache
        if cache is None:
            raise ValueError("Missing autoregressive cache")
        h = out.last_hidden_state[:, -1]
        z = head(h).float()
        correction = torch.cat([layer(group)[codes, codes] for group in h[:16].split(4)])
        z[:16, ids] += correction
        z[-1, ids] += layer(h[-1:].expand(4, -1))[0, 0]
        if not torch.isfinite(z).all():
            raise ValueError("Nonfinite rollout logits")
        tokens = z.argmax(-1)
        if j < branch.WINDOW:
            live = ~done[:4] & (site["step"] == -1)
            fork_once(site, head, h, z, mask, j, live, tokens)
        emitted[:, j] = tokens.masked_fill(done, -1)
        done |= (tokens[:, None] == stops).any(-1)
        if done.all():
            break
        hidden_input = embed(tokens[:, None])
    if not torch.equal(emitted[0], emitted[-1]):
        raise ValueError("Anchor duplicate mismatch")
    paths = emitted[:16].view(4, 4, -1).transpose(0, 1).contiguous()
    site["generated"] = paths.masked_fill(~site["valid"][..., None], -1)
    return {k: t.cpu() for k, t in site.items()}


def serialize(data, output):
    with output.open("xb") as f:
        np.savez(f, **{k: v.contiguous().cpu().numpy() for k, v in data.items()})


CONFIG_SHA = "1fb403075308957140f232537ac4dc33ff5a883ff3a82ceca80a5ea1edc21a96"
INPUTS = {
    "train": {
        "file": "train_tone.npz",
        "sha": "7f426c664c1d4aec65b687e08d3e597cb27128dd8bd7581beb3f5dc9880d8a0c",
        "shapes": {"prompts": [271, 224], "targets": [271, 4, 192], "shuffled": [271, 4]},
    },
    "initial": {
        "file": "initial_tone.npz",
        "sha": "b13c161774517181b1f6e2944340b51a4e8fde492c38579a8763a3bff1084bff",
        "shapes": {"support": [4096], "A": [8, 1024], "b": [8], "G": [4, 8], "B": [4096, 8]},
    },
}


def settings(plan, manifest):
    import hashlib

    canonical = (
        json.dumps(plan, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    if (
        hashlib.sha256(canonical.encode()).hexdigest() != CONFIG_SHA
        or set(manifest) != {"stops", "files", "cap", "ordinary_exclusions"}
        or manifest["files"] != INPUTS
        or manifest["cap"] != 192
        or type(manifest["cap"]) is not int
        or manifest["stops"] != [248046, 248044]
    ):
        raise ValueError("Changed readout design or training inputs")
    excluded = manifest["ordinary_exclusions"]
    if (
        not isinstance(excluded, list)
        or any(type(v) is not int or not 0 <= v < branch.VOCAB for v in excluded)
        or excluded != sorted(set(excluded))
        or not set(manifest["stops"]).issubset(excluded)
    ):
        raise ValueError("Invalid tokenizer exclusions")
    adapted = {k: manifest[k] for k in ("cap", "stops")}
    adapted["files"] = manifest["files"] | {
        "dev": {"file": "dev_tone.npz", "shapes": {}, "sha": None}
    }
    return parent.settings(plan, adapted) | {"ordinary_exclusions": excluded}


def configuration(root, signature, study):
    files = signature["files"]
    root = root.resolve()
    if (
        study != STUDY
        or signature["study"] != study
        or set(files) != FILES
        or files[Path(__file__).name] != signature["trainer"]
        or files["context.pt"] != ANCHOR
        or files["settings.json"] != CONFIG_SHA
        or any(files[item["file"]] != item["sha"] for item in INPUTS.values())
        or any(
            (root / k).resolve() != root / k or parent.qa.digest(root / k) != v
            for k, v in files.items()
        )
    ):
        raise ValueError("Unregistered source or train-only payload")
    plan = json.loads((root / "settings.json").read_bytes())
    meta = json.loads((root / "inputs.json").read_bytes())
    return plan, settings(plan, meta)


def prepare(root, cfg, device):
    _, support = parent.initial(parent.tensors(root, INPUTS["initial"]), cfg)
    train = parent.tensors(root, INPUTS["train"])
    parent.validate(train, "train", cfg)
    if len(train["prompts"]) != 271 or not ordinary(cfg, "cpu")[support].all():
        raise ValueError("Changed lexical set or training query count")
    state = torch.load(root / "context.pt", map_location="cpu", weights_only=True)
    layer = parent.restore(state, "context", cfg, device).eval().requires_grad_(False)
    return layer, train, support


@torch.no_grad()
def collect(model, layer, batch, support, cfg):
    device = model.get_input_embeddings().weight.device
    start = parent.clock(device)
    samples = []
    for i, prompt in enumerate(batch["prompts"]):
        result = explore(model, layer, prompt, support, cfg)
        if not i:
            reference = parent.greedy(
                model, dict.fromkeys(parent.ARMS, layer), prompt, support, cfg
            )
            if not np.array_equal(result["generated"][:, 0].numpy(), reference["context"]):
                raise ValueError("Replay of first greedy anchor disagrees")
        samples.append(result)
        if (i + 1) % 10 == 0:
            print("paths", i + 1, len(batch["prompts"]), flush=True)
    elapsed = parent.clock(device) - start
    data = {k: torch.stack([x[k] for x in samples]) for k in samples[0]}
    chosen = data["generated"][data["valid"]]
    states = data["step"] >= 0
    lengths = (chosen >= 0).sum(-1)
    stop = torch.isin(chosen, torch.tensor(cfg["stops"]))
    if (
        len(chosen) > 4336
        or not (lengths > 0).all()
        or ((~stop.any(-1)) & (lengths != cfg["cap"])).any()
        or (chosen >= 0).logical_xor(torch.arange(cfg["cap"])[None, :] < lengths[:, None]).any()
        or (stop[:, :-1] & (chosen[:, 1:] >= 0)).any()
    ):
        raise ValueError("Malformed training continuations")
    stats = {
        "queries": len(samples),
        "replayed": len(samples),
        "paths": len(chosen),
        "opportunities": int(states.sum()),
        "altered": len(chosen) - 4 * len(samples),
        "empty": int(stop[:, 0].sum()),
        "at_cap": int((~stop.any(-1)).sum()),
        "generated_tokens": int(lengths.sum()),
        "seconds": elapsed,
    }
    return data, stats


@torch.no_grad()
def experiment(model, cfg, root, out):
    head = parent.cache.tied(model)
    device = head.weight.device
    if tuple(head.weight.shape) != (cfg["vocab"], cfg["width"]):
        raise ValueError("Wrong language head")
    layer, train, support = prepare(root, cfg, device)
    model_sha = parent.audit.model_hash(model)
    if model_sha != MODEL:
        raise ValueError("Frozen model mismatch")
    before = parent.stamp(model), parent.stamp(layer)
    anchor_sha = parent.audit.model_hash(layer)
    fidelity = parent.cache.fidelity(
        model, train["prompts"][0], train["targets"][0], cfg["prefix_hidden_relative_l2"]
    )
    selected, stats = teacher(model, layer, train, support, cfg, diagnose=True)
    print("teacher", stats, flush=True)
    serialize(selected, out / "teacher.npz")
    del selected
    if device.type == "cuda":
        torch.cuda.empty_cache()
    samples, rollouts = collect(model, layer, train, support, cfg)
    if (
        before != (parent.stamp(model), parent.stamp(layer))
        or parent.audit.model_hash(model) != MODEL
        or parent.audit.model_hash(layer) != anchor_sha
    ):
        raise ValueError("Frozen decoder changed")
    serialize(samples, out / "paths.npz")
    if {p.name for p in out.iterdir()} != ARTIFACTS:
        raise ValueError("Unexpected outputs")
    return {
        "teacher": stats,
        "rollouts": rollouts,
        "fidelity": fidelity,
        "model_sha": model_sha,
        "unchanged": True,
        "greedy_replay": True,
        "context_sha": ANCHOR,
        "context_parameters": anchor_sha,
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
    if parent.qa.digest(marker) != source:
        raise ValueError("Unmatched source receipt")
    signature = json.loads(marker.read_bytes())
    plan, cfg = configuration(root, signature, study)
    device = torch.cuda.get_device_name()
    parent.hardware.check(signature["hardware"], device, torch.cuda.is_bf16_supported())
    if "T4" not in device or transformers.__version__ != plan["backbone"]["transformers"]:
        raise ValueError("Unmatched decoder environment")
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Prior intervention outputs")
    model = parent.qa.load_model(plan["backbone"], signature)
    info = {
        "job": job,
        "study": study,
        "source": source,
        "plan": signature["design"],
        "inputs": signature["files"]["inputs.json"],
        "hardware": signature["hardware"],
        "device": device,
        "load_seconds": time.perf_counter() - start,
        "versions": {"transformers": transformers.__version__, "torch": str(torch.__version__)},
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    info.update(experiment(model, cfg, root, out))
    info["outputs"] = {p.name: parent.qa.digest(p) for p in sorted(out.iterdir())}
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
