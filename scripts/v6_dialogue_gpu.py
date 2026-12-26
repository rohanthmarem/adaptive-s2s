import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from v6_qwen_gpu import AudioInputs, digest, exported, parity

from inkling_duplex.qwen_audio_bridge import Qwen35AudioBridge

BASE = {"values", "lengths", "audio_ids", "text_ids"}


class Training(AudioInputs):
    def __init__(self, data, plan):
        if set(data) != BASE | {"classes", "pairs"}:
            raise ValueError("Unexpected training fields")
        super().__init__(data, plan)
        self.labels = torch.as_tensor(data["classes"], dtype=torch.long)
        self.pairs = torch.as_tensor(data["pairs"], dtype=torch.long)
        if (self.labels.shape != self.lengths.shape or set(self.labels.tolist()) != {0, 1, 2}
                or self.pairs.ndim != 2 or self.pairs.shape[1] != 2 or not self.pairs.numel()
                or self.pairs.min() < 0 or self.pairs.max() >= len(self.labels)
                or self.pairs.unique().numel() != self.pairs.numel()
                or not torch.all(self.labels[self.pairs] == torch.tensor([0, 1]))):
            raise ValueError("Malformed open class or opposite-label pair")


def development(data, plan):
    if set(data) != BASE | {"swapped", "no_prior", "donor"}:
        raise ValueError("Unexpected development fields")
    main = AudioInputs(data, plan)
    order = torch.as_tensor(data["donor"], dtype=torch.long)
    if not torch.equal(order.sort().values, torch.arange(len(main.lengths))):
        raise ValueError("Incomplete audio exchange")
    variants = {"audio": main}
    for name, key in (("permuted", "swapped"), ("no_prior", "no_prior")):
        child = copy.copy(main)
        child.audio = torch.as_tensor(data[key], dtype=torch.long)
        if name == "permuted":
            child.lengths, child.offsets = main.lengths[order], main.offsets[order]
        mask = child.audio != main.pad
        if (not mask[:, 0].all() or (mask[:, 1:] & ~mask[:, :-1]).any()
                or not torch.equal((child.audio == plan["audio_start_pad_end"][1]).sum(1), child.lengths)):
            raise ValueError("Mismatched acoustic positions")
        variants[name] = child
    return variants


@torch.no_grad()
def restore(original, stats):
    bridge = copy.deepcopy(original)
    layer = bridge.projector.fc1
    layer.bias.add_(layer.weight @ stats[0])
    layer.weight.mul_(stats[1])
    bridge.projector.noisy_token.requires_grad_(False)
    return bridge


def collapse(logits, choices):
    indices = torch.as_tensor(choices, device=logits.device)
    letters = logits[:, indices]
    rest = logits.index_fill(1, indices, -torch.inf)
    rivals, ids = rest.max(1)
    return torch.cat((letters, rest.logsumexp(1, keepdim=True), rivals[:, None], ids.float()[:, None]), 1)


def adjust(base, shift):
    return torch.cat((base[:, :3] + shift, base[:, 3:]), dim=1)


def greedy(packet, choices):
    top, index = packet[:, :3].max(1)
    letter = torch.as_tensor(choices, device=top.device)[index]
    rival, other = packet[:, 4], packet[:, 5].long()
    return torch.where((top > rival) | ((top == rival) & (letter < other)), letter, other)


def features(lm, turns, indices, bridge, stats, plan, zero=False):
    _, embeds, ends = turns.inputs(lm, indices, bridge, stats, zero)
    hidden = lm.model(inputs_embeds=embeds, use_cache=False).last_hidden_state
    last = hidden[torch.arange(len(ends), device=embeds.device), ends]
    packet = collapse(lm.get_output_embeddings()(last).float(), plan["choices"])
    return F.layer_norm(last.float(), (last.size(1),)), packet


def cost(packet, labels, weights, config):
    n = len(labels)
    ce = F.cross_entropy(packet[:n, :4], labels, reduction="none")
    short = F.cross_entropy(packet[:n, :3], labels, reduction="none")
    loss = ((ce + config["choice_weight"] * short) * weights[labels]).mean()
    if len(packet) > n:
        margin = packet[n:, 0] - packet[n:, 1]
        request, ack = margin.reshape(-1, 2).unbind(1)
        loss = loss + config["pair_weight"] * F.softplus(ack - request).mean()
    return loss


@torch.no_grad()
def collect(lm, turns, bridge, stats, plan, zero=False):
    lengths = ((turns.audio if bridge is not None else turns.text) != turns.pad).sum(1)
    order = lengths.argsort(stable=True)
    result = None
    for block in order.split(plan["training"]["eval_batch"]):
        batch = features(lm, turns, block, bridge, stats, plan, zero)
        if result is None:
            result = tuple(t.new_empty((len(order), t.size(1))) for t in batch)
        for dest, src in zip(result, batch, strict=True):
            dest[block.to(dest.device)] = src
    if any(not torch.isfinite(x).all() for x in result):
        raise ValueError("Nonfinite frozen answer features")
    return result


@torch.no_grad()
def scored(stored, head, plan):
    hidden, base = stored
    packet = adjust(base, head(hidden)) if head is not None else base
    tokens = greedy(packet, plan["choices"])
    if not torch.isfinite(packet).all():
        raise ValueError("Nonfinite response")
    return torch.cat((packet[:, :3], tokens[:, None]), 1).cpu().numpy()


def batches(turns, size, config):
    items = torch.randperm(len(turns.labels)).split(size)
    count = config["pair_batch"]
    order = torch.randperm(len(turns.pairs)).repeat(math.ceil(len(items) * count / len(turns.pairs)))
    for i, indices in enumerate(items):
        extra = turns.pairs[order[i * count:(i + 1) * count]].flatten()
        yield torch.cat([indices, extra]), turns.labels[indices]


def class_weights(labels, config, device):
    weights = labels.bincount().float().pow(-config["prior_power"])
    return (weights / weights[labels].mean()).to(device)


def optimize(loss, optimizer):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    for group in optimizer.param_groups:
        torch.nn.utils.clip_grad_norm_(group["params"], 1., error_if_nonfinite=True)
    optimizer.step()
    return loss.detach().item()


def fit_head(stored, train, plan):
    config = plan["training"]
    hidden, base = stored
    head = nn.Linear(hidden.size(1), 3, device=hidden.device)
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    optimizer = torch.optim.AdamW(head.parameters(), lr=config["head_warmup"], weight_decay=config["weight_decay"])
    weights = class_weights(train.labels, config, hidden.device)
    history = []
    for _ in range(config["head_epochs"]):
        losses = []
        for indices, y in batches(train, config["head_batch"], config):
            ids = indices.to(hidden.device)
            packet = adjust(base[ids], head(hidden[ids]))
            losses.append(optimize(cost(packet, y.to(hidden.device), weights, config), optimizer))
        history.append(float(np.mean(losses)))
    return head, history


def fit_epoch(lm, train, bridge, stats, head, optimizer, plan):
    config = plan["training"]
    device = head.weight.device
    weights = class_weights(train.labels, config, device)
    start = time.perf_counter()
    losses = []
    for indices, y in batches(train, config["batch"], config):
        if int((train.audio[indices] != train.pad).sum(1).max()) * len(indices) > config["tokens"]:
            raise ValueError("Training step exceeds the allocated token budget")
        hidden, base = features(lm, train, indices, bridge, stats, plan)
        loss = cost(adjust(base, head(hidden)), y.to(device), weights, config)
        losses.append(optimize(loss, optimizer))
        if len(losses) == 1 or len(losses) % 60 == 0:
            print("step", len(losses), round(float(np.mean(losses)), 4),
                  round(time.perf_counter() - start, 1), round(torch.cuda.max_memory_allocated() / 1e6, 1)
                  if device.type == "cuda" else 0, flush=True)
    return float(np.mean(losses))


def initialize(train, original, lm, plan):
    weights = lm.get_input_embeddings().weight
    if (weights.shape[1] != original.cfg.llm_dim or original.cfg.encoder_width + 4 != plan["chunk_width"]
            or original.cfg.audio_pad_id != plan["audio_start_pad_end"][1]):
        raise ValueError("Projection and language model disagree")
    eligible = train.values[torch.repeat_interleave(train.labels != 2, train.lengths)]
    stats = eligible.mean(0), eligible.std(0, correction=0).clamp_min(1e-5)
    stats = tuple(x.to(weights.device) for x in stats)
    restored = restore(original, stats)
    check = exported(restored, stats)
    for current, previous in zip(check.parameters(), original.parameters(), strict=True):
        torch.testing.assert_close(current, previous, rtol=1e-5, atol=1e-5)
    return restored, stats


def transfer(lm, train, dev, original, plan, out):
    config = plan["training"]
    device = lm.get_input_embeddings().weight.device
    bridge, stats = initialize(train, original.to(device), lm, plan)
    result = {"parity": parity(lm, dev["audio"], bridge.eval(), stats, plan),
              "lm_parameters": sum(p.numel() for p in lm.parameters()), "loss": [], "export_errors": []}
    if any(p.requires_grad for p in lm.parameters()):
        raise ValueError("Frozen language model required")
    start = time.perf_counter()
    outputs = {}

    def record(name, score):
        if name in outputs or not np.isfinite(score).all():
            raise ValueError("Duplicate or nonfinite output")
        outputs[name] = score
        print("decoded", name, len(score), round(time.perf_counter() - start, 1), flush=True)

    torch.manual_seed(plan["seed"])
    text, result["text_fit"] = fit_head(collect(lm, train, None, None, plan), train, plan)
    raw = collect(lm, dev["audio"], None, None, plan)
    record("text_raw", scored(raw, None, plan))
    record("text", scored(raw, text, plan))
    torch.save(text.cpu().state_dict(), out / "text.pt")
    del raw, text

    torch.manual_seed(plan["seed"])
    head, result["audio_fit"] = fit_head(collect(lm, train, bridge, stats, plan), train, plan)
    optimizer = torch.optim.AdamW(
        [{"params": bridge.parameters(), "lr": config["rate"]},
         {"params": head.parameters(), "lr": config["head_rate"]}],
        weight_decay=config["weight_decay"],
    )
    result["bridge_parameters"] = sum(p.numel() for p in bridge.parameters() if p.requires_grad)
    result["head_parameters"] = sum(p.numel() for p in head.parameters())
    for k in range(config["epochs"] + 1):
        if k:
            loss = fit_epoch(lm, train, bridge.train(), stats, head, optimizer, plan)
            result["loss"].append(loss)
        tag = f"joint_{k}" if k else "frozen"
        path = out / (tag + ".pt")
        exported(bridge.eval(), stats).cpu().save(path)
        torch.save({k: v.cpu() for k, v in head.state_dict().items()}, out / (tag + "_head.pt"))
        deployed = Qwen35AudioBridge.load(path).eval().to(device)
        with torch.no_grad():
            indices = list(range(min(len(train.lengths), 8)))
            _, x, _ = train.inputs(lm, indices, bridge, stats)
            _, y, _ = train.inputs(lm, indices, deployed, None)
            error = float((x.float() - y.float()).abs().max())
            if not math.isfinite(error) or error > .001:
                raise ValueError("Standardization changed the exported embeddings")
            result["export_errors"].append(error)
        for name, turns in dev.items():
            if 0 < k < config["epochs"] and name != "audio":
                continue
            features_dev = collect(lm, turns, deployed, None, plan)
            record(tag + "/" + name, scored(features_dev, head, plan))
        if k in (0, config["epochs"]):
            zero = collect(lm, dev["audio"], bridge, stats, plan, zero=True)
            record(tag + "/zero", scored(zero, head, plan))
        np.savez(out / "dev.npz", **outputs)
    return result


def load_lm(plan, manifest):
    import transformers
    from huggingface_hub import snapshot_download
    from transformers import Qwen3_5ForCausalLM

    if transformers.__version__ != plan["transformers"]:
        raise ValueError("Unexpected transformer runtime")
    snapshot = snapshot_download(plan["model"], revision=plan["revision"],
                                 allow_patterns=["*.safetensors", "model.safetensors.index.json",
                                                 "config.json", "generation_config.json"])
    if (Path(snapshot).name != plan["revision"]
            or digest(Path(snapshot) / "config.json") != manifest["tokenizer"]["config.json"]):
        raise ValueError("Unexpected language model revision")
    lm, record = Qwen3_5ForCausalLM.from_pretrained(
        snapshot, local_files_only=True, attn_implementation="sdpa",
        dtype=torch.float16, output_loading_info=True,
    )
    if record["missing_keys"] or record["mismatched_keys"]:
        raise ValueError("Incomplete language model parameters")
    return lm.eval().requires_grad_(False).cuda()


def packets(root):
    options = json.loads((root / "dialogue_protocol.json").read_bytes())
    base = json.loads((root / "qwen_plan.json").read_bytes())
    plan = base | options
    manifest = json.loads((root / "inputs.json").read_bytes())
    if (options["splits"] != ["train", "dev"] or set(manifest["inputs"]) != {"train", "dev"}
            or digest(root / "dialogue_protocol.json") != manifest["protocol"]
            or digest(root / "initial.pt") != manifest["projector"]
            or digest(root / "v6_qwen_gpu.py") != options["reference_code"]):
        raise ValueError("Unexpected experiment or split")
    for key, info in manifest["inputs"].items():
        if digest(root / (key + ".npz")) != info["packed"]:
            raise ValueError("Changed inputs")
    with np.load(root / "train.npz") as source:
        train = Training(source, plan)
    with np.load(root / "dev.npz") as source:
        dev = development(source, plan)
    original = Qwen35AudioBridge.load(root / "initial.pt")
    return plan, manifest, train, dev, original


def run(job, root, out):
    start = time.perf_counter()
    os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
                      TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_PROGRESS_BARS="1")
    device = torch.cuda.get_device_name()
    if "T4" not in device:
        raise RuntimeError("Unexpected accelerator")
    out.mkdir(exist_ok=True)
    plan, manifest, train, dev, original = packets(root)
    lm = load_lm(plan, manifest)
    print(device, torch.__version__, plan["revision"], flush=True)
    result = transfer(lm, train, dev, original, plan, out)
    result.update(job=job, protocol=manifest["protocol"], inputs=digest(root / "inputs.json"),
                  torch=str(torch.__version__), device=device, revision=plan["revision"],
                  transformers=plan["transformers"], elapsed_s=time.perf_counter() - start,
                  peak_bytes=torch.cuda.max_memory_allocated(),
                  outputs={p.name: digest(p) for p in sorted(out.iterdir()) if p.suffix in (".pt", ".npz")})
    (out / "complete.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("completed", result["loss"], result["export_errors"], result["elapsed_s"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--job", required=True)
    run(cli.parse_args().job, Path("/content"), Path("/content/results"))
