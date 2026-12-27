import argparse
import hashlib
import json
import os
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from adaptive_s2s.utterance_tokens import ProductVocabulary
from inkling_duplex.utterance_bridge import SlotConfig, UtteranceBridge


MICROBATCH = 8


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Input checksum mismatch for {path.name}")
    with np.load(path, allow_pickle=False) as assets:
        return {k: assets[k] for k in assets.files}


def load_split(root, item, part):
    fields = {"audio", "text", "first", "second", "small", "pq", "contour"}
    if part in ("train", "dev"):
        fields.add("labels")
    if part == "dev":
        fields.add("groups")
    data = verified(root / item["name"], item["sha"])
    if set(data) != fields or item["shapes"] != {k: list(v.shape) for k, v in data.items()}:
        raise ValueError("Unexpected split contents")
    return {k: torch.from_numpy(v) for k, v in data.items()}


def decide(lm, ids, cfg, bridge, values, zero, native):
    lengths = (ids != cfg["pad"]).sum(1)
    device = lm.get_input_embeddings().weight.device
    ids = ids[:, :int(lengths.max())].to(device, dtype=torch.long)
    x = lm.get_input_embeddings()(ids)
    if bridge is not None:
        x = bridge.inject(ids, x, values.to(device), zero)
    hidden = lm.model(inputs_embeds=x, use_cache=False).last_hidden_state
    last = hidden[torch.arange(len(ids), device=device), lengths.to(device) - 1]
    head = lm.get_output_embeddings()
    choices = cfg["choices"]
    if native:
        scores = head(last)
        if not torch.isfinite(scores).all():
            raise FloatingPointError("Non-finite full-vocabulary logits")
        return scores[:, choices].float(), scores.argmax(1)
    if getattr(head, "bias", None) is not None:
        raise ValueError("Expected the frozen bias-free language head")
    return F.linear(last, head.weight[choices]).float(), None


@torch.no_grad()
def infer(lm, ids, cfg, bridge=None, values=None, zero=False, native=True):
    rows = np.arange(len(ids))
    order = rows
    if bridge is None or zero:
        _, order, rows = np.unique(ids.numpy(), axis=0, return_index=True, return_inverse=True)
        rows = rows.reshape(-1)
    scores, greedy = [], []
    for batch in torch.as_tensor(order).split(cfg["batch"]):
        logits, tokens = decide(
            lm, ids[batch], cfg, bridge,
            values[batch] if bridge is not None else None, zero, native,
        )
        scores.append(logits.cpu())
        if native:
            greedy.append(tokens.cpu())
    values = torch.cat(scores).numpy()[rows]
    if not np.isfinite(values).all():
        raise FloatingPointError("Non-finite choice logits")
    return values, torch.cat(greedy).numpy()[rows] if native else None


def update(lm, bridge, ids, values, labels, cfg, optimizer):
    device = next(bridge.parameters()).device
    weights = torch.bincount(labels, minlength=len(cfg["choices"])).float().rsqrt().to(device)
    if not torch.isfinite(weights).all():
        raise ValueError("Incomplete source training labels")
    bridge.train()
    total = 0.0
    for batch in torch.randperm(len(ids)).split(cfg["batch"]):
        optimizer.zero_grad(set_to_none=True)
        mass = weights[labels[batch].to(device)].sum()
        loss = weights.new_zeros(())
        for part in batch.split(MICROBATCH):
            logits, _ = decide(lm, ids[part], cfg, bridge, values[part], False, False)
            step = F.cross_entropy(
                logits, labels[part].to(device), weight=weights, reduction="sum"
            ) / mass
            step.backward()
            loss += step.detach()
        torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        total += float(loss.detach()) * len(batch)
    bridge.eval()
    return total / len(ids)


def validation(labels, groups, scores):
    pred = scores.argmax(1)
    macro = np.mean([
        2 * np.sum((labels == k) & (pred == k)) / max(1, np.sum(labels == k) + np.sum(pred == k))
        for k in range(scores.shape[1])
    ])
    margins = scores.astype(np.float64)
    orders = []
    for g in np.unique(groups):
        for i, j in combinations(np.flatnonzero(groups == g), 2):
            a, b = labels[i], labels[j]
            first = margins[i, a] - margins[i, b]
            second = margins[j, a] - margins[j, b]
            orders.append(.5 + .5 * np.sign(first - second))
    if not orders:
        raise ValueError("Missing same-script comparisons")
    return [float(macro), float(np.mean(orders))]


def select(history):
    return max(range(len(history)), key=lambda i: (history[i][0], history[i][1], -i)) + 1


def initialize(lm, cfg, values, vocab):
    emb = lm.get_input_embeddings().weight
    rms = float(emb[:4096].float().square().mean().sqrt())
    if cfg["embedding_dimension"] != emb.shape[1]:
        raise ValueError("Embedding width mismatch")
    settings = SlotConfig(
        width=len(vocab.mean) if vocab else values.size(-1),
        slots=values.size(1),
        hidden=cfg["projector_hidden"],
        embedding=cfg["embedding_dimension"],
        pad=cfg["audio_start_pad_end"][1],
    )
    torch.manual_seed(cfg["seed"])
    return UtteranceBridge.create(settings, values, vocab, rms).to(emb.device).eval()


@torch.no_grad()
def parity(lm, bridge, train, arm, cfg, vocab):
    values = train[arm][:4]
    ids = train["audio"][:4]
    native, _ = decide(lm, ids, cfg, bridge, values, False, True)
    restricted, _ = decide(lm, ids, cfg, bridge, values, False, False)
    torch.testing.assert_close(native, restricted, rtol=.005, atol=.03)
    error = {"choices": float((native - restricted).abs().max())}
    if vocab is not None:
        slot = torch.from_numpy(vocab.decode(values.numpy())).to(bridge.center)
        reference = bridge.project(bridge.first((slot - bridge.center) / bridge.scale))
        lookup = bridge(values.to(slot.device))
        torch.testing.assert_close(lookup, reference, rtol=.0002, atol=.00001)
        error["blocks"] = float((lookup - reference).abs().max())
    return error


def fit(lm, cfg, train, dev, arm, vocab, out, prefix):
    started = time.perf_counter()
    bridge = initialize(lm, cfg, train[arm], vocab)
    anchor = bridge.export()
    optimizer = torch.optim.AdamW(bridge.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    info = {"trainable": bridge.trainable, "loss": [], "validation": []}
    info["initial"] = parity(lm, bridge, train, arm, cfg, vocab)
    evaluations = []
    selected = None
    for epoch in range(1, cfg["epochs"] + 1):
        loss = update(lm, bridge, train["audio"], train[arm], train["labels"], cfg, optimizer)
        info["loss"].append(loss)
        dev_logits, _ = infer(lm, dev["audio"], cfg, bridge, dev[arm])
        evaluations.append(dev_logits)
        measure = validation(dev["labels"].numpy(), dev["groups"].numpy(), dev_logits)
        info["validation"].append(measure)
        if epoch == select(info["validation"]):
            selected = bridge.export()
        print(prefix, epoch, round(loss, 6), *map(lambda x: round(x, 6), measure),
              round(time.perf_counter() - started, 1), flush=True)
    info["epoch"] = select(info["validation"])
    path = out / f"{prefix}.pt"
    torch.save(selected, path)
    final = UtteranceBridge.restore(
        torch.load(path, weights_only=True, map_location="cpu")
    ).to(bridge.center.device)
    info["selected"] = parity(lm, final, train, arm, cfg, vocab)
    replay, _ = infer(lm, dev["audio"], cfg, final, dev[arm])
    result = evaluations[info["epoch"] - 1]
    info["replay_error"] = float(np.abs(replay - result).max())
    if not np.array_equal(replay.argmax(1), result.argmax(1)) or info["replay_error"] > .005:
        raise ValueError("Checkpoint predictions changed after reload")
    np.save(out / f"{prefix}.npy", np.stack(evaluations), allow_pickle=False)
    return info, final, UtteranceBridge.restore(anchor).to(bridge.center.device)


def predict(lm, cfg, held, final, anchor, arm):
    values = held[arm]
    outputs = {}
    for name, model, data in (
        ("real", final, values), ("zero", final, values),
        ("untrained", anchor, values), ("reverse", final, values.flip(1)),
    ):
        logits, greedy = infer(lm, held["audio"], cfg, model, data, zero=name == "zero")
        outputs[name] = logits
        outputs[name + "_top"] = greedy
    replies = [
        infer(lm, held[prompt], cfg, final, values)
        for prompt in ("first", "second")
    ]
    outputs["transfer"] = np.stack([pair[0][:, :2] for pair in replies], 1)
    outputs["transfer_top"] = np.stack([pair[1] for pair in replies], 1)
    return outputs


def load_model(cfg, manifest):
    from huggingface_hub import snapshot_download
    from transformers import Qwen3_5ForCausalLM

    snapshot = Path(snapshot_download(
        cfg["model"], revision=cfg["revision"],
        allow_patterns=["*.safetensors", "model.safetensors.index.json",
                        "config.json", "generation_config.json"],
    ))
    if (
        snapshot.name != cfg["revision"]
        or digest(snapshot / "config.json") != manifest["tokenizer"]["config.json"]
    ):
        raise ValueError("Unexpected language model revision")
    lm, loading = Qwen3_5ForCausalLM.from_pretrained(
        snapshot, local_files_only=True, attn_implementation="sdpa",
        dtype=torch.float16, output_loading_info=True,
    )
    if loading["missing_keys"] or loading["mismatched_keys"]:
        raise ValueError("Incomplete frozen language model")
    return lm.eval().requires_grad_(False).cuda()


def experiment(lm, plan, manifest, root, out):
    cfg = plan["qwen"]
    speakers = plan["dataset"]["speakers"]
    studies = {}
    for source, target in zip(speakers, speakers[::-1], strict=True):
        train, dev = [
            load_split(root, manifest["inputs"][source][part], part)
            for part in ("train", "dev")
        ]
        held = load_split(root, manifest["inputs"][target]["test"], "test")
        vocab = ProductVocabulary(**verified(
            root / (source + ".npz"), manifest["vocabularies"][source]
        ))
        text, greedy = infer(lm, held["text"], cfg)
        np.savez(out / (target + ".npz"), text=text, text_top=greedy)
        for arm in cfg["arms"]:
            start = time.perf_counter()
            key = f"{source}_{arm}"
            info, final, anchor = fit(
                lm, cfg, train, dev, arm, vocab if arm == "pq" else None, out, key
            )
            estimates = predict(lm, cfg, held, final, anchor, arm)
            np.savez(out / (key + ".npz"), **estimates)
            studies[key] = {
                "source": source, "target": target, "arm": arm, **info,
                "seconds": time.perf_counter() - start,
                "peak_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
            }
            print("finished", key, info["epoch"], round(studies[key]["seconds"], 1),
                  studies[key]["peak_bytes"], flush=True)
    return studies


def run(job, root, out):
    os.environ.update(
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
    )
    import transformers

    started = time.perf_counter()
    manifest = json.loads((root / "inputs.json").read_bytes())
    plan = json.loads((root / "plan.json").read_bytes())
    device = torch.cuda.get_device_name()
    if (
        "T4" not in device
        or transformers.__version__ != plan["qwen"]["transformers"]
        or manifest["plan"] != digest(root / "plan.json")
    ):
        raise ValueError("Unexpected runtime or protocol")
    for path, expected in manifest["code"].items():
        if path.startswith("src/") and digest(root / path[4:]) != expected:
            raise ValueError("Corrupt acoustic token implementation")
    out.mkdir(exist_ok=True)
    lm = load_model(plan["qwen"], manifest)
    if any(p.requires_grad for p in lm.parameters()):
        raise ValueError("The language model must remain frozen")
    info = {
        "job": job, "inputs": digest(root / "inputs.json"), "microbatch": MICROBATCH,
        "study": manifest["plan"], "torch": str(torch.__version__),
        "transformers": transformers.__version__, "device": device,
        "lm_parameters": sum(p.numel() for p in lm.parameters()),
    }
    print(info, flush=True)
    info["studies"] = experiment(lm, plan, manifest, root, out)
    info["outputs"] = {f.name: digest(f) for f in sorted(out.iterdir())}
    info["seconds"] = time.perf_counter() - started
    (out / "complete.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    print("complete", job, round(info["seconds"], 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    args = parser.parse_args()
    run(args.job, Path("/content"), Path("/content/results"))
