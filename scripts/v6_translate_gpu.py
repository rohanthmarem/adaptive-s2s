import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from adaptive_s2s.utterance_tokens import ProductVocabulary
from inkling_duplex.acoustic_generation import (
    autoregressive_loss,
    greedy_tokens,
    sequence_log_probabilities,
)
from inkling_duplex.utterance_bridge import UtteranceBridge

if __package__:
    from scripts import v6_prosem_qwen_gpu as qa
else:
    import v6_prosem_qwen_gpu as qa


def load_split(root, item, part, study, pad):
    expected = {"audio", "text", "group"}
    expected.update(("pq", "contour") if study == "bytes" else ("small", "continued", "wide"))
    expected.add("candidates" if part == "test" else "answer")
    tables = []
    for record in item["shards"]:
        shard = qa.verified(root / record["name"], record["sha"])
        if set(shard) != expected or any(len(v) != record["size"] for v in shard.values()):
            raise ValueError("Unrecognized translation fields or inconsistent row counts")
        tables.append(shard)
    data = {k: np.concatenate([shard[k] for shard in tables]) for k in expected}
    if item["shapes"] != {k: list(v.shape) for k, v in data.items()}:
        raise ValueError("Translation archive shape mismatch")
    groups, first, indices, counts = np.unique(
        data["group"], return_index=True, return_inverse=True, return_counts=True
    )
    source = first[indices.reshape(-1)]
    if len(groups) == 0 or min(counts) < 2 or max(counts) > 4:
        raise ValueError("Invalid phrase partition")
    for key in ("audio", "text", "candidates"):
        if key in data and not np.array_equal(data[key], data[key][source]):
            raise ValueError("Readings of an identical phrase disagree on their inputs")
    if part == "test":
        options = data["candidates"][:, :, 0] != pad
        if not np.array_equal(options, np.arange(4)[None] < counts[indices.reshape(-1), None]):
            raise ValueError("Expected a reference for every reading")
    return {k: torch.from_numpy(v) for k, v in data.items()}


def permutation(groups, seed):
    rng = np.random.default_rng(seed)
    order = np.empty(len(groups), dtype=np.int64)
    groups = groups.numpy()
    for g in np.unique(groups):
        rows = np.flatnonzero(groups == g)
        order[rows] = rng.permutation(rows)
    return torch.from_numpy(order)


def acoustic_key(arm):
    return "pq" if arm in ("randomized", "constant") else arm


def train_epoch(lm, bridge, data, cfg, arm, opt, epoch):
    x = data[acoustic_key(arm)]
    if arm == "randomized":
        x = x[permutation(data["group"], cfg["permutation"] + epoch)]
    order = torch.randperm(len(x), generator=torch.Generator().manual_seed(cfg["seed"] + epoch))
    bridge.train()
    losses = []
    for batch in order.split(cfg["batch"]):
        opt.zero_grad(set_to_none=True)
        loss = torch.zeros((), device=next(bridge.parameters()).device)
        for part in batch.split(qa.MICROBATCH):
            step = autoregressive_loss(
                lm, data["audio"][part], data["answer"][part], cfg["pad"], bridge,
                x[part], chunk=cfg["vocab_chunk"],
            ) * (len(part) / len(batch))
            step.backward()
            loss += step.detach()
        torch.nn.utils.clip_grad_norm_(bridge.parameters(), cfg["clip_grad"], error_if_nonfinite=True)
        opt.step()
        losses.append(float(loss.detach()) * len(batch))
    bridge.eval()
    return sum(losses) / len(x)


@torch.no_grad()
def loss_vector(lm, bridge, data, cfg, arm):
    x = data[acoustic_key(arm)]
    return torch.cat([
        -sequence_log_probabilities(
            lm, data["audio"][batch], data["answer"][batch], cfg["pad"],
            bridge, x[batch], chunk=cfg["vocab_chunk"],
        ).cpu()
        for batch in torch.arange(len(x)).split(cfg["batch"])
    ]).numpy()


def fit(lm, train, dev, cfg, arm, vocab):
    bridge = qa.initialize(lm, cfg, train[acoustic_key(arm)], vocab)
    opt = torch.optim.AdamW(bridge.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    selected, best, losses, validation = None, float("inf"), [], []
    for epoch in range(cfg["epochs"]):
        loss = train_epoch(lm, bridge, train, cfg, arm, opt, epoch)
        scores = loss_vector(lm, bridge, dev, cfg, arm)
        risk = float(scores.mean(dtype=np.float64))
        if not np.isfinite([risk, loss]).all():
            raise FloatingPointError("Invalid validation or training loss")
        losses.append(loss)
        validation.append(scores)
        if risk < best:
            best = risk
            selected = bridge.export()
        print("epoch", arm, epoch + 1, round(loss, 5), round(risk, 5), flush=True)
    valid = np.stack(validation)
    epoch = int(valid.mean(1, dtype=np.float64).argmin()) + 1
    final = UtteranceBridge.restore(selected).eval().to(next(bridge.parameters()).device)
    if not np.allclose(loss_vector(lm, final, dev, cfg, arm), valid[epoch - 1], atol=1e-5, rtol=1e-5):
        raise ValueError("Restored validation loss changed")
    return final, valid, {
        "epoch": epoch, "loss": losses, "validation": best, "parameters": bridge.trainable,
    }


@torch.no_grad()
def evaluate(lm, held, cfg, arm, bridge=None):
    zero = arm == "constant"
    ids = held["text" if arm == "text" else "audio"]
    values = held[acoustic_key(arm)] if arm != "text" else None
    if arm in ("text", "constant"):
        _, first, inverse = np.unique(
            ids.numpy(), axis=0, return_index=True, return_inverse=True
        )
        order = torch.from_numpy(first)
        restore = inverse.reshape(-1)
    else:
        order = torch.arange(len(ids))
        restore = np.arange(len(ids))
    queries = ids[order]
    sizes = (queries != cfg["pad"]).sum(1)
    cap = cfg["max_new_tokens"]
    generated = torch.empty((len(order), cap), dtype=torch.long)
    lengths = torch.empty(len(order), dtype=torch.long)
    for size in sizes.unique():
        indices = torch.where(sizes == size)[0]
        for chunk in indices.split(cfg["batch"]):
            x = values[order[chunk]] if values is not None else None
            words, used = greedy_tokens(
                lm, queries[chunk, :int(size)], cfg["pad"], cfg["stops"], cap, bridge, x, zero
            )
            generated[chunk], lengths[chunk] = words.cpu(), used.cpu()
    candidates = held["candidates"][order]
    logp = torch.zeros(candidates.shape[:2], dtype=torch.float)
    row, col = torch.where(candidates[:, :, 0] != cfg["pad"])
    for r, c in zip(row.split(cfg["batch"]), col.split(cfg["batch"]), strict=True):
        x = values[order[r]] if values is not None else None
        logp[r, c] = sequence_log_probabilities(
            lm, queries[r], candidates[r, c], cfg["pad"], bridge, x, zero,
            chunk=cfg["vocab_chunk"],
        ).cpu()
    for current in range(1, candidates.shape[1]):
        for earlier in range(current):
            same = (candidates[:, current] == candidates[:, earlier]).all(1)
            logp[same, current] = logp[same, earlier]
    return {
        "generated": generated.numpy()[restore].astype(np.int32),
        "lengths": lengths.numpy()[restore].astype(np.int32),
        "logp": logp.numpy()[restore],
    }

def experiment(lm, plan, manifest, root, out, study):
    if lm.training or any(p.requires_grad for p in lm.parameters()):
        raise ValueError("Language model must remain frozen")
    cfg = plan["frozen"] | plan["training"]
    decode = cfg | plan["decoding"] | {"stops": manifest["stops"]}
    speakers = manifest["speakers"]
    studies = {}
    inputs = manifest["inputs"][study]
    for source, target in zip(speakers, speakers[::-1], strict=True):
        train, dev = [
            load_split(root, inputs[source][part], part, study, cfg["pad"])
            for part in ("train", "dev")
        ]
        held = load_split(root, inputs[target]["test"], "test", study, cfg["pad"])
        vocab = None
        if study == "bytes":
            vocab = ProductVocabulary(**qa.verified(
                root / (source + ".npz"), manifest["vocabularies"][source]
            ))
        for arm in plan["studies"][study]:
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            key = f"{source}_{arm}"
            bridge, val, info = fit(
                lm, train, dev, cfg, arm, vocab if acoustic_key(arm) == "pq" else None,
            )
            torch.save(bridge.export(), out / (key + ".pt"))
            predictions = evaluate(lm, held, decode, arm, bridge)
            np.savez(out / (key + ".npz"), **predictions, validation=val)
            if arm == "pq":
                for control in plan["controls"]["bytes"]:
                    model = None if control == "text" else bridge
                    results = evaluate(lm, held, decode, control, model)
                    np.savez(out / f"{source}_{control}.npz", **results)
            studies[key] = {
                **info, "arm": arm, "source": source, "target": target,
                "seconds": time.perf_counter() - start,
                "peak_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
            }
            print("finished", key, round(studies[key]["seconds"], 2), flush=True)
    return studies


def run(job, study, root, out, source):
    os.environ.update(
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_PROGRESS_BARS="1",
    )
    import transformers

    started = time.perf_counter()
    if qa.digest(root / "source.json") != source:
        raise ValueError("Deployment manifest changed")
    signatures = json.loads((root / "source.json").read_bytes())
    for name, expected in signatures["files"].items():
        if qa.digest(root / name) != expected:
            raise ValueError("Changed training input")
    manifest = json.loads((root / "inputs.json").read_bytes())
    plan = json.loads((root / "plan.json").read_bytes())
    device = torch.cuda.get_device_name()
    if (
        "T4" not in device or transformers.__version__ != plan["frozen"]["transformers"]
        or manifest["plan"] != qa.digest(root / "plan.json")
        or signatures["study"] != study
    ):
        raise ValueError("Unexpected GPU, version or experimental design")
    out.mkdir(exist_ok=True)
    lm = qa.load_model(plan["frozen"], manifest)
    info = {
        "job": job, "inputs": qa.digest(root / "inputs.json"), "study": study,
        "microbatch": qa.MICROBATCH,
        "source": source, "plan": manifest["plan"], "torch": str(torch.__version__),
        "transformers": transformers.__version__, "device": device,
        "lm_parameters": sum(p.numel() for p in lm.parameters()),
    }
    print(info, flush=True)
    info["studies"] = experiment(lm, plan, manifest, root, out, study)
    info["outputs"] = {f.name: qa.digest(f) for f in sorted(out.iterdir())}
    info["seconds"] = time.perf_counter() - started
    (out / "complete.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    print("complete", job, round(info["seconds"], 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    parser.add_argument("--study", choices=["bytes", "capacity"], required=True)
    parser.add_argument("--source", required=True)
    args = parser.parse_args()
    run(args.job, args.study, Path("/content"), Path("/content/results"), args.source)
