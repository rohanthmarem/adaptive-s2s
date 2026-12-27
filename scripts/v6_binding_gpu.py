import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from adaptive_s2s.utterance_tokens import ProductVocabulary
from inkling_duplex.utterance_bridge import UtteranceBridge

if __package__:
    from scripts import reasoning_prosem_contrasts as prompt
    from scripts import v6_prosem_qwen_gpu as qa
else:
    import reasoning_prosem_contrasts as prompt
    import v6_prosem_qwen_gpu as qa


CODE_FIELDS = {
    "small": ("small", "mix"),
    "pq": ("small", "pq"),
    "continued": ("continued", "mix"),
    "wide": ("wide", "mix"),
}


def variants(part):
    if part == "test":
        return (*prompt.variants(part), prompt.variants("train")[0])
    if part == "dev":
        return prompt.variants(part)[:1]
    return prompt.variants(part)


def roles(part):
    return ("audio", "text", "wh", "yn") if part == "test" else ("audio",)


def check_ids(ids, count, cfg, n):
    start, pad, end = cfg["audio_start_pad_end"]
    visible = ids != cfg["pad"]
    if (
        ids.ndim != 3
        or ids.shape[:2] != (n, 2)
        or not 1 <= ids.shape[2] <= 144
        or ids.dtype != np.int32
        or ids.min() < 0
        or not visible[:, :, 0].all()
        or np.any(visible[:, :, 1:] & ~visible[:, :, :-1])
    ):
        raise ValueError("Expected nonempty, right-padded, paired prompts")
    if any(
        np.any((ids == token).sum(-1) != length)
        for token, length in [(start, int(count > 0)), (pad, count), (end, int(count > 0))]
    ):
        raise ValueError("Incorrect audio token count")
    if count:
        ix = (ids == start).argmax(-1)
        if np.any(ix + count + 1 >= ids.shape[-1]):
            raise ValueError("Audio token span truncated")
        block = np.take_along_axis(ids, ix[:, :, None] + np.arange(count + 2), axis=-1)
        if not np.all(block == np.array([start, *([pad] * count), end])):
            raise ValueError("Audio markers are not contiguous")


def validate(rows, part, n, cfg):
    fields = {f"{kind}.{v}" for v in variants(part) for kind in roles(part)} | set(CODE_FIELDS)
    if part != "test":
        fields.add("pairs")
    if set(rows) != fields:
        raise ValueError("Unknown columns, incomplete split or target leak")
    for key, x in rows.items():
        if key == "pairs":
            if (
                x.ndim != 2
                or x.shape[1] != 2
                or x.dtype != np.int64
                or x.min() < 0
                or x.max() >= n
                or np.unique(x).size != x.size
            ):
                raise ValueError("Invalid paired question indices")
        elif key in CODE_FIELDS:
            if x.dtype != np.uint8 or x.shape != (n, cfg["slots"], 8) or x.max() >= 128:
                raise ValueError("Expected eight groups of seven-bit acoustic codes")
        else:
            check_ids(x, cfg["slots"] if key.startswith("audio.") else 0, cfg, n)
    if not np.array_equal(rows["small"][:, :, :4], rows["pq"][:, :, :4]):
        raise ValueError("Acoustic groups do not match")
    if part != "test":
        i, j = rows["pairs"].T
        for v in variants(part):
            ids = rows["audio." + v]
            if not np.array_equal(ids[i], ids[j]):
                raise ValueError("Paired text, padding or suffix changed")


def packed(root, plan, inputs, speaker, part):
    name = f"{speaker}_{part}.npz"
    spec = inputs["inputs"][name]
    rows = qa.verified(root / name, spec["sha"])
    counts = plan["dataset"]["splits"][part]
    if spec["name"] != name or spec["rows"] != counts["rows"]:
        raise ValueError("Changed split identity")
    validate(rows, part, spec["rows"], plan["qwen"])
    if part != "test" and len(rows["pairs"]) != counts["wh_yn"]:
        raise ValueError("Changed number of pairs")
    return {k: torch.from_numpy(x) for k, x in rows.items()}


def schedule(pairs, epoch, mode, settings):
    if mode not in {"balanced", "first_twice", "scrambled", "constant_first_four"}:
        raise ValueError("Unknown response training intervention")
    flipped = set()
    if mode == "scrambled":
        generator = np.random.default_rng(settings["swap_seed"])
        flipped = set(generator.choice(len(pairs), len(pairs) // 2, replace=False).tolist())
    rows = []
    for i, (wh, yn) in enumerate(pairs.tolist()):
        variant = prompt.train_variant(i, epoch)
        for label, record in ((prompt.WH, wh), (prompt.YN, yn)):
            sound = wh + yn - record if i in flipped else record
            for order in (0, 0) if mode == "first_twice" else (0, 1):
                rows.append((variant, order, record, sound, prompt.target(label, variant, order)))
    return rows


def minibatches(rows, codes, epoch, mode, settings, cfg):
    items = schedule(rows["pairs"], epoch, mode, settings)
    width = max(rows["audio." + v].shape[-1] for v in variants("train"))
    ids = torch.full((len(items), width), cfg["pad"], dtype=torch.int32)
    for i, (v, order, record, _, _) in enumerate(items):
        row = rows["audio." + v][record, order]
        ids[i, : len(row)] = row
    if (len(items) + cfg["batch"] - 1) // cfg["batch"] != settings["updates_per_epoch"]:
        raise ValueError("Unexpected number of training updates")
    return ids, codes[[item[3] for item in items]], torch.tensor([item[4] for item in items])


def logits(lm, ids, x, bridge, cfg):
    device = lm.get_input_embeddings().weight.device
    lengths = (ids != cfg["pad"]).sum(1)
    native = ids[:, : int(lengths.max())].to(device, dtype=torch.long)
    embeds = bridge.inject(native, lm.get_input_embeddings()(native), x.to(device))
    outputs = lm.model(inputs_embeds=embeds, use_cache=False).last_hidden_state
    selected = outputs[torch.arange(len(native), device=device), lengths.to(device) - 1]
    return lm.get_output_embeddings()(selected).float()


def update(lm, bridge, ids, x, gold, cfg, optimizer):
    device = next(bridge.parameters()).device
    bridge.train()
    loss = 0.0
    for batch in torch.randperm(len(ids)).split(cfg["batch"]):
        optimizer.zero_grad(set_to_none=True)
        for part in batch.split(cfg["microbatch"]):
            pred = logits(lm, ids[part], x[part], bridge, cfg)
            step = F.cross_entropy(pred, gold[part].to(device), reduction="sum")
            (step / len(batch)).backward()
            loss += float(step.detach())
        torch.nn.utils.clip_grad_norm_(
            bridge.parameters(), cfg.get("clip_norm", 1.0), error_if_nonfinite=True
        )
        optimizer.step()
    bridge.eval()
    return loss / len(ids)


def select(curve):
    if not curve:
        raise ValueError("Missing epoch results")
    return max(range(len(curve)), key=lambda i: (*curve[i], -i)) + 1


def measure(pairs, variant, scores, top):
    p = pairs.numpy()
    counts = prompt.evaluate(variant, p, scores, top)
    ids = prompt.choices(variant)
    correct = int(
        (top[p[:, 0]] == np.array(ids)).sum() + (top[p[:, 1]] == np.array(ids[::-1])).sum()
    )
    return [counts["free_both_orders_correct"], counts["both_orders_correct"], correct]


def predict(lm, rows, variant, role, cfg, bridge=None, codes=None):
    key = "audio" if role == "zero" else role
    ids = rows[key + "." + variant]
    qcfg = cfg | {"choices": list(prompt.choices(variant)), "batch": cfg["evaluation_batch"]}
    if (key == "audio") != (bridge is not None and codes is not None):
        raise ValueError("Invalid prompt and prefix pairing")
    paired = None if codes is None else codes.repeat_interleave(2, dim=0)
    result, tokens = qa.infer(lm, ids.flatten(0, 1), qcfg, bridge, paired, zero=role == "zero")
    return result.reshape(len(ids), 2, 2), tokens.reshape(len(ids), 2)


def inputs_for(row, arm):
    width, mode, condition = arm
    key = width if mode == "mix" else "pq"
    if CODE_FIELDS[key] != (width, mode):
        raise ValueError("Vocabulary does not match encoder")
    x = row[key]
    if condition == "constant_first_four":
        x = x.clone()
        x[:, :, :4] = 0
    return x


def fit(lm, plan, train, dev, vocab, arm, path):
    cfg = plan["qwen"]
    spec = plan["arms"][arm]
    x = inputs_for(train, spec)
    src = x[train["pairs"].flatten()]
    val = inputs_for(dev, spec)
    variant = cfg["dev_variant"]
    bridge = qa.initialize(lm, cfg, src, vocab)
    optimizer = torch.optim.AdamW(
        bridge.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    history = []
    development = []
    losses = []
    sample = {"audio": train["audio." + variants("train")[0]][:, 0], "codes": x}
    check = cfg | {"choices": list(prompt.choices(variants("train")[0]))}
    verify = qa.parity(lm, bridge, sample, "codes", check, vocab)
    for i in range(1, cfg["epochs"] + 1):
        ids, sound, gold = minibatches(train, x, i, spec[2], plan["train"], cfg)
        loss = update(lm, bridge, ids, sound, gold, cfg, optimizer)
        losses.append(loss)
        scores, top = predict(lm, dev, variant, "audio", cfg, bridge, val)
        development.append((scores, top))
        history.append(measure(dev["pairs"], variant, scores, top))
        if select(history) == i:
            best = bridge.export()
        print(path.name, i, round(loss, 5), history[-1], flush=True)
    torch.save(best, path.with_suffix(".pt"))
    saved = torch.load(path.with_suffix(".pt"), weights_only=True, map_location="cpu")
    model = UtteranceBridge.restore(saved).to(bridge.center.device)
    replay, native = predict(lm, dev, variant, "audio", cfg, model, val)
    epoch = select(history)
    ref, top = development[epoch - 1]
    error = float(np.abs(replay - ref).max())
    if (
        error > 0.005
        or not np.array_equal(replay.argmax(-1), ref.argmax(-1))
        or not np.array_equal(native, top)
    ):
        raise ValueError("Selected development predictions changed after export")
    np.savez(
        path.with_suffix(".dev.npz"),
        scores=np.stack([x[0] for x in development]),
        tokens=np.stack([x[1] for x in development]),
    )
    return model, {
        "history": history,
        "epoch": epoch,
        "loss": losses,
        "replay": error,
        "initial": verify,
        "selected": qa.parity(lm, model, sample, "codes", check, vocab),
        "parameters": model.trainable,
    }


def archive(lm, rows, cfg, role, path, model=None, codes=None):
    result = {}
    for variant in variants("test"):
        scores, top = predict(lm, rows, variant, role, cfg, model, codes)
        result[variant] = scores
        result[variant + ".top"] = top
    np.savez(path, **result)


def experiment(lm, plan, manifest, study, root, out):
    assigned = plan["jobs"][study]
    cfg = plan["qwen"]
    results = {}
    for source in plan["dataset"]["speakers"]:
        target = prompt.reader(source, "test")
        train, dev = [packed(root, plan, manifest, source, part) for part in ("train", "dev")]
        test = packed(root, plan, manifest, target, "test")
        if study == "mechanism":
            for role in ("text", "wh", "yn"):
                archive(lm, test, cfg, role, out / f"{source}_{role}.npz")
        for arm in assigned:
            start = time.monotonic()
            width, mode, _ = plan["arms"][arm]
            code = width if mode == "mix" else "pq"
            file = f"{source}_{code}.npz"
            vocab = ProductVocabulary(**qa.verified(root / file, manifest["vocabularies"][file]))
            key = source + "_" + arm
            model, info = fit(lm, plan, train, dev, vocab, arm, out / key)
            held = inputs_for(test, plan["arms"][arm])
            archive(lm, test, cfg, "audio", out / (key + ".npz"), model, held)
            if arm == "mix":
                archive(lm, test, cfg, "zero", out / f"{source}_zero.npz", model, held)
            results[key] = {
                "source": source,
                "target": target,
                "arm": arm,
                "seconds": time.monotonic() - start,
                **info,
            }
            print("verified", key, info["epoch"], round(results[key]["seconds"], 2), flush=True)
    return results


def run(job, study, root, out):
    os.environ.update(
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
    )
    import transformers

    started = time.monotonic()
    device = torch.cuda.get_device_name()
    plan = json.loads((root / "plan.json").read_bytes())
    manifest = json.loads((root / "inputs.json").read_bytes())["result"]
    cfg = plan["qwen"]
    if (
        manifest["plan"] != qa.digest(root / "plan.json")
        or "T4" not in device
        or transformers.__version__ != cfg["transformers"]
        or cfg["microbatch"] != qa.MICROBATCH
    ):
        raise ValueError("Plan or runtime mismatch")
    for path, expected in manifest["code"].items():
        remote = root / Path(path).name if path.startswith("scripts/") else root / path[4:]
        upload = path.startswith("src/") or remote.name in {
            "v6_prosem_qwen_gpu.py",
            "reasoning_prosem_contrasts.py",
        }
        if upload and qa.digest(remote) != expected:
            raise ValueError("Unexpected code version")
    out.mkdir(exist_ok=True)
    lm = qa.load_model(cfg, manifest)
    if any(p.requires_grad for p in lm.parameters()):
        raise ValueError("Language model is not frozen")
    info = {
        "job": job,
        "study": study,
        "plan": manifest["plan"],
        "inputs": qa.digest(root / "inputs.json"),
        "device": device,
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "parameters": sum(p.numel() for p in lm.parameters()),
    }
    print(info, flush=True)
    info["studies"] = experiment(lm, plan, manifest, study, root, out)
    info["outputs"] = {f.name: qa.digest(f) for f in sorted(out.iterdir())}
    info["peak_bytes"] = torch.cuda.max_memory_allocated()
    info["seconds"] = time.monotonic() - started
    (out / "complete.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    print("complete", job, round(info["seconds"], 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    parser.add_argument("--study", required=True, choices=["mechanism", "capacity"])
    args = parser.parse_args()
    run(args.job, args.study, Path("/content"), Path("/content/results"))
