import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from inkling_duplex.tone_readout import ToneReadout, assignment_loss

if __package__:
    from scripts import v6_decoder_device as hardware
    from scripts import v6_prosem_qwen_gpu as qa
    from scripts import v6_reply_reduction as audit
    from scripts import v6_tone_cache as cache
else:
    import v6_decoder_device as hardware
    import v6_prosem_qwen_gpu as qa
    import v6_reply_reduction as audit
    import v6_tone_cache as cache


STUDY = "tone_readout"
ARMS = ("context", "static", "shuffled", "diagonal")
OUTPUTS = (*ARMS, "zero")
PARTS = ("train", "dev", "initial")
SOURCE = (
    "inkling_duplex/tone_readout.py",
    "adaptive_s2s/audio_hnet.py",
    "adaptive_s2s/utterance_tokens.py",
    "inkling_duplex/qwen_audio_bridge.py",
    "inkling_duplex/utterance_bridge.py",
)
PROGRAMS = (
    "v6_decoder_device",
    "v6_prosem_qwen_gpu",
    "v6_reply_reduction",
    "v6_tone_cache",
    "v6_tone_gpu",
)
FILES = {
    *SOURCE,
    *(p + ".py" for p in PROGRAMS),
    "inputs.json",
    "settings.json",
    *(p + "_tone.npz" for p in PARTS),
}
ARTIFACTS = {*(arm + ".pt" for arm in ARMS), *(arm + ".npz" for arm in OUTPUTS)}


def settings(plan, manifest):
    if (
        set(plan)
        != {"study", "backbone", "intervention", "training", "decoding", "checks", "prompt"}
        or plan["study"] != STUDY
        or set(manifest) != {"cap", "stops", "files"}
        or set(manifest["files"]) != set(PARTS)
        or any(
            set(v) != {"file", "sha", "shapes"} or v["file"] != part + "_tone.npz"
            for part, v in manifest["files"].items()
        )
    ):
        raise ValueError("Unexpected worker configuration")
    cfg = (
        plan["training"]
        | {k: plan["decoding"][k] for k in ("teacher_pack", "head_chunk", "default_change")}
        | plan["intervention"]
        | plan["checks"]
        | plan["backbone"]
    )
    cfg.update(prompt=plan["prompt"], cap=manifest["cap"], stops=manifest["stops"])
    if (
        cfg["arms"] != list(ARMS)
        or plan["decoding"]["temperature"] is not None
        or plan["decoding"]["method"] != "greedy_argmax_full_vocabulary_first_index"
        or cfg["temperature"] != 0.04
        or cfg["bypass"] != "zero"
        or cfg["classes"] != 4
        or cfg["width"] != cfg["embedding_dimension"]
        or cfg["pad"] != cfg["reserved_start"]
        or cfg["stops"] != [248046, 248044]
        or cfg["cap"] not in (40, 64, 96, 128, 192, 256)
        or cfg["default_change"]
        or cfg["selection"] != "last_no_dev_selection"
        or cfg["weights"] != "float16"
    ):
        raise ValueError("Incompatible model or training design")
    return cfg


def configuration(root, signature, study):
    hashes = signature["files"]
    root = root.resolve()
    if (
        study != STUDY
        or signature["study"] != study
        or set(hashes) != FILES
        or signature["trainer"] != hashes[Path(__file__).name]
        or any(
            (root / k).resolve() != root / k or qa.digest(root / k) != digest
            for k, digest in hashes.items()
        )
    ):
        raise ValueError("Unexpected source or numeric dependencies")
    plan = json.loads((root / "settings.json").read_bytes())
    manifest = json.loads((root / "inputs.json").read_bytes())
    settings(plan, manifest)
    if any(v["sha"] != hashes[v["file"]] for v in manifest["files"].values()):
        raise ValueError("Unmatched worker payloads")
    return plan, manifest


def tensors(root, item):
    items = qa.verified(root / item["file"], item["sha"])
    if {k: list(v.shape) for k, v in items.items()} != item["shapes"]:
        raise ValueError("Numeric shapes changed")
    return {k: torch.from_numpy(x) for k, x in items.items()}


def validate(batch, part, cfg):
    expected = {"prompts", "targets"}
    if part == "train":
        expected.add("shuffled")
    if set(batch) != expected or part not in ("train", "dev"):
        raise ValueError("Unexpected code mapping or partition")
    prompts, targets = batch["prompts"], batch["targets"]
    n = len(prompts)
    if not n or prompts.shape != (n, cfg["prompt"]) or targets.shape != (n, 4, cfg["cap"]):
        raise ValueError("Missing complete language groups")
    cache.lengths(prompts, cfg["vocab"])
    lengths = cache.lengths(targets, cfg["vocab"])
    last = targets.gather(-1, (lengths - 1)[..., None])
    if (
        lengths.min() < 2
        or not (last == cfg["stops"][0]).all()
        or (targets >= cfg["reserved_start"]).sum() != 4 * n
        or any(len(torch.unique(answers, dim=0)) != 4 for answers in targets)
    ):
        raise ValueError("Nonlexical, duplicate, or truncated reply")
    if part == "train":
        order = batch["shuffled"]
        if (
            order.shape != (n, 4)
            or order.dtype != torch.long
            or not (order.sort(-1).values == torch.arange(4)).all()
        ):
            raise ValueError("Each training query requires its own permutation")


def initial(items, cfg):
    shape = {
        "A": (cfg["rank"], cfg["width"]),
        "b": (cfg["rank"],),
        "G": (4, cfg["rank"]),
        "B": (cfg["size"], cfg["rank"]),
    }
    if set(items) != {*shape, "support"}:
        raise ValueError("Unexpected readout keys")
    support = items["support"]
    if (
        support.shape != (cfg["size"],)
        or support.dtype != torch.long
        or support.min() < 0
        or support.max() >= cfg["reserved_start"]
        or len(support.unique()) != len(support)
        or any(
            items[k].shape != s
            or items[k].dtype != torch.float32
            or not torch.isfinite(items[k]).all()
            for k, s in shape.items()
        )
        or items["B"].any()
        or items["b"].any()
    ):
        raise ValueError("Unexpected initial readout or lexical subset")
    return {k: items[k] for k in shape}, support


def restore(state, arm, cfg, device):
    if arm == "zero":
        return None
    if arm not in ARMS:
        raise ValueError("Unexpected model")
    layer = ToneReadout(
        cfg["width"], cfg["rank"], cfg["size"], cfg["initial_seed"], static=arm == "static"
    )
    if sum(p.numel() for p in layer.parameters()) != cfg["parameters"]:
        raise ValueError("Unexpected adapter capacity")
    if any(v.dtype != torch.float32 or not torch.isfinite(v).all() for v in state.values()):
        raise ValueError("Invalid readout parameters")
    layer.load_state_dict(state, strict=True)
    return layer.to(device)


def schedule(n, width, epochs, seed):
    rng = torch.Generator(device="cpu").manual_seed(seed)
    return [torch.randperm(n, generator=rng).split(width) for _ in range(epochs)]


def reorder(scores, permutations, arm):
    if arm != "shuffled":
        return scores
    return scores.gather(1, permutations[:, :, None].expand_as(scores))


def teacher(model, batch, support, cfg):
    return cache.build(
        model,
        batch["prompts"],
        batch["targets"],
        support,
        pad=cfg["pad"],
        batch=cfg["teacher_pack"],
        chunk=cfg["head_chunk"],
    )


def adam(layer, cfg):
    return torch.optim.AdamW(layer.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])


def update(optimizer, layer, loss, cfg):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(layer.parameters(), cfg["clip"], error_if_nonfinite=True)
    optimizer.step()
    return norm.detach()


def smoke(bank, start, cfg):
    layer = restore(start, "context", cfg, bank.hidden.device)
    optimizer = adam(layer, cfg)
    ids = torch.arange(2, device=bank.hidden.device)

    def value():
        return assignment_loss(bank.scores(layer, ids), cfg["weight"], cfg["temperature"])

    with torch.no_grad():
        if layer(bank.hidden[:32]).count_nonzero():
            raise ValueError("Nonzero initialization")
        first = value().item()
    for _ in range(cfg["smoke_steps"]):
        update(optimizer, layer, value(), cfg)
    with torch.no_grad():
        end = value().item()
    if not math.isfinite(end) or not end < first:
        raise ValueError("Overfit control failed")
    return {"start": first, "end": end, "steps": cfg["smoke_steps"], "reset": True}


@torch.no_grad()
def replay(layer, start, arm, path, cfg, bank):
    current = audit.model_hash(layer)
    if current == audit.hash_tensors(start.items()):
        raise ValueError("Unchanged readout")
    layer.eval().requires_grad_(False)
    with path.open("xb") as file:
        torch.save({k: v.cpu() for k, v in layer.state_dict().items()}, file)
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    ref = restore(loaded, arm, cfg, bank.hidden.device).eval().requires_grad_(False)
    ids = torch.arange(2, device=bank.hidden.device)
    if (
        audit.model_hash(ref) != current
        or not torch.equal(bank.tokens(layer, ids), bank.tokens(ref, ids))
        or not torch.equal(layer(bank.hidden[:32]), ref(bank.hidden[:32]))
    ):
        raise ValueError("Changed readout after checkpoint reload")
    return ref


def fit(bank, shuffle, start, arm, cfg, path):
    device = bank.hidden.device
    layer = restore(start, arm, cfg, device)
    before = audit.model_hash(layer)
    optimizer = adam(layer, cfg)
    labels = shuffle.to(device)
    rounds = schedule(len(shuffle), cfg["micro_groups"], cfg["epochs"], cfg["seed"])
    weight = 0 if arm == "diagonal" else cfg["weight"]
    seen = 0
    curve = []
    norms = []
    for epoch in rounds:
        total = torch.zeros((), device=device, dtype=torch.float64)
        for source in epoch:
            ids = source.to(device)
            scores = reorder(bank.scores(layer, ids), labels[ids], arm)
            objective = assignment_loss(scores, weight, cfg["temperature"])
            norms.append(update(optimizer, layer, objective, cfg))
            total += objective.detach() * len(ids)
            seen += len(ids)
        value = total.item() / len(shuffle)
        if not math.isfinite(value):
            raise ValueError("Nonfinite loss")
        curve.append(value)
    restored = replay(layer, start, arm, path, cfg, bank)
    return restored, {
        "weight": weight,
        "loss": curve,
        "steps": len(norms),
        "seen": seen,
        "peak_grad": torch.stack(norms).max().item(),
        "initial": before,
        "final": audit.model_hash(restored),
        "replay": True,
    }


@torch.no_grad()
def score(bank, layer, cfg):
    ids = torch.arange(len(bank.offsets), device=bank.hidden.device)
    output = torch.cat([bank.tokens(layer, part) for part in ids.split(cfg["micro_groups"])])
    if not torch.isfinite(output).all() or output.max() > 1e-5:
        raise ValueError("Invalid conditional log probabilities")
    return output.cpu().numpy()


@torch.no_grad()
def greedy(lm, layers, prompt, support, cfg):
    if tuple(layers) != ARMS:
        raise ValueError("Expected all four interventions")
    device = lm.get_input_embeddings().weight.device
    q = prompt[prompt >= 0].to(device)
    state = None
    live = 4 * len(layers)
    rows = live + 1
    done = torch.zeros(rows, dtype=torch.bool, device=device)
    emitted = torch.full((rows, cfg["cap"]), -1, device=device, dtype=torch.long)
    stop = torch.tensor(cfg["stops"], device=device)
    ids = support.to(device)
    codes = torch.arange(4, device=device)
    x = lm.get_input_embeddings()(q[None].expand(rows, -1))
    for j in range(cfg["cap"]):
        outputs = lm.model(inputs_embeds=x, cache=state, use_cache=True)
        state = outputs.cache
        if state is None:
            raise ValueError("Missing incremental cache")
        h = outputs.last_hidden_state[:, -1]
        logits = lm.get_output_embeddings()(h).float()
        corrections = torch.cat(
            [
                adapter(group)[codes, codes]
                for adapter, group in zip(layers.values(), h[:live].split(4), strict=True)
            ]
        )
        logits[:live, ids] += corrections
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite greedy logits")
        token = logits.argmax(-1)
        emitted[:, j] = token.masked_fill(done, -1)
        done |= (token[:, None] == stop).any(-1)
        if done.all():
            break
        x = lm.get_input_embeddings()(token[:, None])
    out = emitted.cpu().numpy()
    return {a: out[i * 4 : (i + 1) * 4] for i, a in enumerate(ARMS)} | {
        "zero": np.repeat(out[-1:], 4, axis=0)
    }


def compile_inputs(root, manifest, cfg):
    tables = {part: tensors(root, manifest["files"][part]) for part in PARTS}
    start, support = initial(tables.pop("initial"), cfg)
    for part, batch in tables.items():
        validate(batch, part, cfg)
    train, dev = tables["train"], tables["dev"]
    seen = {tuple(row.tolist()) for row in train["prompts"]}
    if seen & {tuple(row.tolist()) for row in dev["prompts"]}:
        raise ValueError("Repeated prompts across partitions")
    return start, support, train, dev


def stamp(model):
    return tuple(
        (id(p), p._version, p.requires_grad, p.grad is not None) for p in model.parameters()
    )


def describe(bank, seconds):
    return {
        "seconds": seconds,
        "tokens": len(bank.hidden),
        "queries": len(bank.offsets),
        "max_error": bank.max_error,
        "cache_bytes": sum(
            v.nelement() * v.element_size()
            for v in vars(bank).values()
            if isinstance(v, torch.Tensor)
        ),
    }


def clock(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def experiment(model, plan, manifest, root, out):
    cfg = settings(plan, manifest)
    device = cache.tied(model).weight.device
    if tuple(model.get_input_embeddings().weight.shape) != (cfg["vocab"], cfg["width"]):
        raise ValueError("Unexpected decoder dimensions")
    start, support, train, dev = compile_inputs(root, manifest, cfg)
    original = stamp(model)
    fingerprint = audit.model_hash(model)
    control = cache.fidelity(
        model, train["prompts"][0], train["targets"][0], cfg["prefix_hidden_relative_l2"]
    )
    mark = clock(device)
    bank = teacher(model, train, support, cfg)
    groups = {"train": describe(bank, clock(device) - mark)}
    print("training cache", groups["train"], flush=True)
    mark = clock(device)
    probe = smoke(bank, start, cfg)
    probe["seconds"] = clock(device) - mark
    layers = {}
    history = {}
    for arm in ARMS:
        mark = clock(device)
        layer, stats = fit(bank, train["shuffled"], start, arm, cfg, out / (arm + ".pt"))
        stats["seconds"] = clock(device) - mark
        history[arm] = stats
        layers[arm] = layer
        print("checkpoint", arm, stats["steps"], round(stats["seconds"], 2), flush=True)
    if (
        len({s["initial"] for s in history.values()}) != 1
        or len({s["final"] for s in history.values()}) != len(ARMS)
        or any(s["initial"] == s["final"] for s in history.values())
    ):
        raise ValueError("Inconsistent intervention states")
    del bank
    if device.type == "cuda":
        torch.cuda.empty_cache()
    mark = clock(device)
    bank = teacher(model, dev, support, cfg)
    groups["dev"] = describe(bank, clock(device) - mark)
    print("validation cache", groups["dev"], flush=True)
    mark = clock(device)
    predictions = {name: score(bank, layers.get(name), cfg) for name in OUTPUTS}
    del bank
    teacher_seconds = clock(device) - mark
    mark = clock(device)
    sample = train["prompts"][0]
    active = greedy(model, layers, sample, support, cfg)
    copies = {
        name: restore(
            torch.load(out / (name + ".pt"), map_location="cpu", weights_only=True),
            name,
            cfg,
            device,
        )
        .eval()
        .requires_grad_(False)
        for name in ARMS
    }
    trial = greedy(model, copies, sample, support, cfg)
    if any(not np.array_equal(active[k], trial[k]) for k in OUTPUTS):
        raise ValueError("Generation drift on reload")
    reload_seconds = clock(device) - mark
    mark = clock(device)
    replies = []
    for i, prompt in enumerate(dev["prompts"]):
        replies.append(greedy(model, layers, prompt, support, cfg))
        if (i + 1) % 10 == 0:
            print("generated", i + 1, len(dev["prompts"]), flush=True)
    generation_seconds = clock(device) - mark
    if stamp(model) != original or audit.model_hash(model) != fingerprint:
        raise ValueError("Frozen language model changed")
    emitted = 0
    for name in OUTPUTS:
        generated = np.stack([item[name] for item in replies])
        emitted += int(((generated[:, :1] if name == "zero" else generated) >= 0).sum())
        with (out / (name + ".npz")).open("xb") as file:
            np.savez(file, token_logp=predictions[name], generated=generated)
    if {p.name for p in out.iterdir()} != ARTIFACTS:
        raise ValueError("Unexpected inference outputs")
    return {
        "batches": groups,
        "training": history,
        "smoke": probe,
        "fidelity": control,
        "model_sha": fingerprint,
        "unchanged": True,
        "teacher_seconds": teacher_seconds,
        "reload_seconds": reload_seconds,
        "greedy_replay": True,
        "generation_seconds": generation_seconds,
        "tokens": emitted,
        "tokens_per_second": emitted / generation_seconds,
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
        raise ValueError("Unmatched source receipt")
    signature = json.loads(marker.read_bytes())
    plan, manifest = configuration(root, signature, study)
    device = torch.cuda.get_device_name()
    hardware.check(signature["hardware"], device, torch.cuda.is_bf16_supported())
    if "T4" not in device or transformers.__version__ != plan["backbone"]["transformers"]:
        raise ValueError("Unmatched decoder environment")
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Prior intervention outputs")
    model = qa.load_model(plan["backbone"], signature)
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
    info.update(experiment(model, plan, manifest, root, out))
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
