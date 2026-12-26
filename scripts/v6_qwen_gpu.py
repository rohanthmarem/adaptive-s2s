import argparse
import copy
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from inkling_duplex.qwen_audio_bridge import (
    BridgeConfig,
    Qwen35AudioBridge,
    inject_soft_audio_embeddings,
)


class AudioInputs:
    def __init__(self, data, plan):
        self.pad = plan["pad"]
        self.audio, self.text = [
            torch.as_tensor(data[k], dtype=torch.long)
            for k in ("audio_ids", "text_ids")
        ]
        self.values = torch.as_tensor(data["values"], dtype=torch.float32)
        self.lengths = torch.as_tensor(data["lengths"], dtype=torch.long)
        self.offsets = self.lengths.cumsum(0) - self.lengths
        self.labels = self.pairs = None
        n = len(self.lengths)
        slot = plan["audio_start_pad_end"][1]
        if (
            not n
            or self.lengths.ndim != 1
            or self.lengths.min() < 1
            or self.values.shape != (self.lengths.sum(), plan["chunk_width"])
            or not torch.isfinite(self.values).all()
            or not torch.equal((self.audio == slot).sum(1), self.lengths)
            or (self.text == slot).any()
        ):
            raise ValueError("Invalid chunk pack")
        for ids in (self.audio, self.text):
            mask = ids != self.pad
            if (
                ids.shape[0] != n
                or not mask[:, 0].all()
                or (mask[:, 1:] & ~mask[:, :-1]).any()
            ):
                raise ValueError("Positive right padded prompts required")
        if "labels" in data:
            self.labels = torch.as_tensor(data["labels"], dtype=torch.long)
            self.pairs = torch.as_tensor(data["pairs"], dtype=torch.long)
            if (
                self.labels.shape != (n,)
                or set(self.labels.tolist()) != {0, 1}
                or self.pairs.ndim != 2
                or self.pairs.shape[1] != 2
                or (self.pairs < 0).any()
                or (self.pairs >= n).any()
                or not (self.labels[self.pairs] == torch.tensor([1, 0])).all()
            ):
                raise ValueError("Invalid labels or pair direction")

    def inputs(self, lm, indices, bridge, stats, zero=False):
        table = self.audio if bridge is not None else self.text
        ids = table[indices]
        ends = (ids != self.pad).sum(1) - 1
        emb = lm.get_input_embeddings()
        ids = ids[:, : int(ends.max()) + 1].to(emb.weight.device)
        x = emb(ids)
        if bridge is not None:
            counts = self.lengths[indices]
            columns = torch.arange(int(counts.max()))[None]
            valid = columns < counts[:, None]
            index = self.offsets[indices, None] + columns
            raw = self.values[index.masked_fill(~valid, 0)].to(
                bridge.projector.fc1.weight
            )
            if stats is not None:
                raw = (raw - stats[0]) / stats[1]
            soft = bridge.projector(torch.zeros_like(raw) if zero else raw)
            x = inject_soft_audio_embeddings(
                ids, x, soft, valid.to(ids.device), audio_pad_id=bridge.cfg.audio_pad_id
            )
        return ids, x, ends.to(ids.device)


def frozen_logits(lm, turns, indices, bridge, stats, zero=False):
    _, x, ends = turns.inputs(lm, indices, bridge, stats, zero)
    hidden = lm.model(inputs_embeds=x, use_cache=False).last_hidden_state
    last = hidden[torch.arange(len(ends), device=x.device), ends]
    return lm.get_output_embeddings()(last).float()


def new_bridge(train, lm, plan):
    emb = lm.get_input_embeddings().weight
    start, slot, end = plan["audio_start_pad_end"]
    bridge = Qwen35AudioBridge(
        BridgeConfig(
            encoder_width=plan["chunk_width"] - 4,
            llm_dim=plan["embedding_dimension"],
            projector_hidden=plan["projector_hidden"],
            audio_start_id=start,
            audio_pad_id=slot,
            audio_end_id=end,
        )
    )
    if bridge.cfg.llm_dim != emb.shape[1]:
        raise ValueError("Embedding width mismatch")
    bridge.projector.noisy_token.requires_grad_(False)
    rms = float(emb[:4096].float().square().mean().sqrt())
    torch.nn.init.normal_(
        bridge.projector.fc2.weight, std=rms / math.sqrt(bridge.cfg.projector_hidden)
    )
    stats = train.values.mean(0), train.values.std(0, correction=0).clamp_min(1e-5)
    return bridge.to(emb.device), tuple(x.to(emb.device) for x in stats)


@torch.no_grad()
def exported(bridge, stats):
    result = copy.deepcopy(bridge).eval()
    layer = result.projector.fc1
    layer.weight.div_(stats[1])
    layer.bias.sub_(layer.weight @ stats[0])
    return result


def objective(logits, labels, weights, plan):
    n = len(labels)
    choices = torch.tensor(plan["choices"], device=logits.device)
    a, b = logits[:, choices].unbind(1)
    margin = a - b
    loss = F.binary_cross_entropy_with_logits(
        margin[:n], labels.float(), reduction="none"
    )
    ce = F.cross_entropy(logits[:n], choices[1 - labels], reduction="none")
    result = ((loss + plan["ce_weight"] * ce) * weights).mean()
    if len(margin) > n:
        pos, neg = margin[n:].reshape(-1, 2).unbind(1)
        result = result + plan["pair_weight"] * F.softplus(neg - pos).mean()
    return result


def epoch_step(train, lm, bridge, stats, optimizer, plan):
    labels, pairs = train.labels, train.pairs
    batches = torch.randperm(len(labels)).split(plan["batch"])
    order = torch.randperm(len(pairs)).tensor_split(len(batches))
    prior = len(labels) / (2 * labels.bincount())
    device = bridge.projector.fc1.weight.device
    total = 0.0
    started = time.perf_counter()
    for step, (rows, pair_idx) in enumerate(zip(batches, order, strict=True), 1):
        indices = torch.cat([rows, pairs[pair_idx].flatten()])
        logits = frozen_logits(lm, train, indices, bridge, stats)
        y = labels[rows]
        loss = objective(logits, y.to(device), prior[y].to(device), plan)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            bridge.parameters(), 1.0, error_if_nonfinite=True
        )
        optimizer.step()
        total += loss.detach().item()
        if step == 1 or step % 25 == 0 or step == len(batches):
            print(
                "step",
                step,
                len(batches),
                round(total / step, 4),
                round(time.perf_counter() - started, 2),
                flush=True,
            )
    if not math.isfinite(total) or any(p.grad is not None for p in lm.parameters()):
        raise ValueError("Invalid freeze or loss")
    return total / len(batches)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@torch.inference_mode()
def parity(lm, turns, bridge, stats, plan):
    sample = sorted({0, 1, int(turns.lengths.argmax()), int(turns.lengths.argmin())})
    packed = frozen_logits(lm, turns, sample, bridge, stats)
    actual = []
    for i in sample:
        _, x, _ = turns.inputs(lm, [i], bridge, stats)
        actual.append(
            lm(inputs_embeds=x, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        )
    actual = torch.stack(actual)
    error = float((packed[:, plan["choices"]] - actual[:, plan["choices"]]).abs().max())
    if not math.isfinite(error) or error > 0.4:
        raise ValueError(f"Right padding parity failure {error}")
    return {
        "n": len(sample),
        "max_choice_error": error,
        "greedy_equal": int((packed.argmax(1) == actual.argmax(1)).sum()),
    }


@torch.inference_mode()
def predict(lm, turns, bridge, stats, plan, zero=False):
    table = turns.text if bridge is None else turns.audio
    if bridge is None or zero:
        _, indices, reverse = np.unique(
            table.numpy(), return_index=True, return_inverse=True, axis=0
        )
        reverse = reverse.reshape(-1)
    else:
        indices = reverse = np.arange(len(table))
    indices = torch.as_tensor(indices)
    order = torch.argsort((table[indices] != turns.pad).sum(1), stable=True)
    scores = torch.empty((len(indices), 3))
    for batch in order.split(96):
        logits = frozen_logits(lm, turns, indices[batch], bridge, stats, zero=zero)
        scores[batch, :2] = logits[:, plan["choices"]].cpu()
        scores[batch, 2] = logits.argmax(1).float().cpu()
    if not torch.isfinite(scores).all():
        raise RuntimeError("Nonfinite evaluation logits")
    return scores.numpy()[reverse]


def run(job, root, out):
    os.environ.update(
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
    )
    import transformers
    from huggingface_hub import snapshot_download
    from transformers import Qwen3_5ForCausalLM

    started = time.perf_counter()
    plan_file = root / "qwen_plan.json"
    plan = json.loads(plan_file.read_bytes())
    manifest = json.loads((root / "inputs.json").read_bytes())
    device = torch.cuda.get_device_name()
    if (
        "T4" not in device
        or transformers.__version__ != plan["transformers"]
        or manifest["protocol"] != digest(plan_file)
    ):
        raise RuntimeError("Unexpected runtime or training plan")
    print(device, torch.__version__, transformers.__version__, flush=True)
    out.mkdir(exist_ok=True)
    data = {}
    for part in plan["splits"]:
        source = root / f"{part}.npz"
        if digest(source) != manifest["inputs"][part]["packed"]:
            raise ValueError("Invalid input receipt")
        with np.load(source, allow_pickle=False) as archive:
            keys = {"text_ids", "audio_ids", "lengths", "values"}
            if part == "train":
                keys.update(["labels", "pairs"])
            if set(archive.files) != keys:
                raise ValueError("Unexpected data fields")
            data[part] = AudioInputs(archive, plan)
    train = data.pop("train")
    snapshot = snapshot_download(
        plan["model"],
        revision=plan["revision"],
        allow_patterns=[
            "*.safetensors",
            "model.safetensors.index.json",
            "config.json",
            "generation_config.json",
        ],
    )
    if (
        Path(snapshot).name != plan["revision"]
        or digest(Path(snapshot) / "config.json")
        != manifest["tokenizer"]["config.json"]
    ):
        raise ValueError("Unexpected language model revision")
    lm, loading = Qwen3_5ForCausalLM.from_pretrained(
        snapshot,
        local_files_only=True,
        attn_implementation="sdpa",
        dtype=torch.float16,
        output_loading_info=True,
    )
    if loading["missing_keys"] or loading["mismatched_keys"]:
        raise ValueError(f"Incomplete LM weights {loading['missing_keys'][:3]}")
    lm.eval().requires_grad_(False).cuda()
    torch.manual_seed(plan["seed"])
    bridge, stats = new_bridge(train, lm, plan)
    optimizer = torch.optim.AdamW(
        bridge.parameters(), lr=plan["lr"], weight_decay=plan["decay"]
    )
    info = {
        "job": job,
        "inputs": digest(root / "inputs.json"),
        "protocol": digest(plan_file),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "device": device,
        "revision": plan["revision"],
        "trainable": sum(p.numel() for p in bridge.parameters() if p.requires_grad),
        "lm_parameters": sum(p.numel() for p in lm.parameters()),
        "parity": parity(lm, train, bridge, stats, plan),
        "loss": [],
        "export_errors": [],
    }
    print(info, flush=True)
    for k in range(plan["epochs"] + 1):
        if k:
            info["loss"].append(
                epoch_step(train, lm, bridge.train(), stats, optimizer, plan)
            )
        path = out / f"projector{k}.pt"
        exported(bridge, stats).cpu().save(path)
        frozen = Qwen35AudioBridge.load(path).eval().cuda()
        with torch.inference_mode():
            example = list(range(8))
            _, normalized, _ = train.inputs(lm, example, bridge.eval(), stats)
            _, raw, _ = train.inputs(lm, example, frozen, None)
            error = float((normalized.float() - raw.float()).abs().max())
            if not math.isfinite(error) or error > 0.001:
                raise ValueError(f"Export changed soft tokens by {error}")
            info["export_errors"].append(error)
        for part, turns in data.items():
            scores = {"audio": predict(lm, turns, frozen, None, plan)}
            if k:
                scores["zero"] = predict(lm, turns, bridge, stats, plan, zero=True)
            else:
                scores["text"] = predict(lm, turns, None, None, plan)
            np.savez(out / f"{part}{k}.npz", **scores)
            print(
                "scored",
                k,
                part,
                len(turns.lengths),
                "elapsed",
                round(time.perf_counter() - started, 2),
                "peak MB",
                round(torch.cuda.max_memory_allocated() / 1e6),
                flush=True,
            )
    info["outputs"] = {
        p.name: digest(p) for p in sorted(out.iterdir()) if p.suffix in (".pt", ".npz")
    }
    info["elapsed_s"] = time.perf_counter() - started
    info["peak_bytes"] = torch.cuda.max_memory_allocated()
    (out / "complete.json").write_text(
        json.dumps(info, indent=2, allow_nan=False) + "\n"
    )
    print("completed", info["loss"], info["export_errors"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    args = parser.parse_args()
    run(args.job, Path("/content"), Path("/content/results"))
