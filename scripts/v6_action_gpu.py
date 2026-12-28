import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from inkling_duplex.acoustic_generation import _lengths, greedy_tokens
from inkling_duplex.answer_contrast import assignment, objective, paired_scores
from inkling_duplex.reply_lora import ReplyAdapters

if __package__:
    from scripts import v6_prosem_qwen_gpu as qa
else:
    import v6_prosem_qwen_gpu as qa


def validate(data, split, plan, stop):
    names = {"train": "training_pairs", "dev": "validation_pairs", "stress": "stress_pairs"}
    if split not in names or set(data) != (
        {"full", "last"} if split == "stress" else {"full", "target"}
    ):
        raise ValueError("Wrong split or unexpected held target")
    n = 2 * plan[names[split]]
    pad = plan["frozen"]["pad"]
    for key, batch in data.items():
        limit = plan["training"]["max_reply" if key == "target" else "max_prompt"]
        if (
            batch.ndim != 2
            or len(batch) != n
            or batch.shape[1] > limit
            or batch.dtype != torch.long
            or batch.min() < 0
        ):
            raise ValueError("Invalid token batch")
        lengths = _lengths(batch, pad)
        if key == "target" and (
            not (batch[torch.arange(n), lengths - 1] == stop).all()
            or not ((batch == stop).sum(1) == 1).all()
            or (batch[::2] == batch[1::2]).all(1).any()
        ):
            raise ValueError("Ambiguous or unterminated action target")


def read(root, split, manifest, plan):
    path = root / (split + ".npz")
    panel = manifest["panels"][split]
    if qa.digest(path) != panel["sha"]:
        raise ValueError("Changed action input")
    with np.load(path, allow_pickle=False) as data:
        rows = {k: torch.from_numpy(data[k]) for k in data}
    if {k: list(v.shape) for k, v in rows.items()} != panel["sizes"]:
        raise ValueError("Changed token layout")
    validate(rows, split, plan, manifest["stops"][0])
    return rows


def prepare(model, plan):
    opts = plan["adapter"]
    adapters = ReplyAdapters(model, opts)
    optimizer = torch.optim.AdamW(
        adapters.parameters(), lr=opts["lr"], weight_decay=opts["weight_decay"]
    )
    return adapters, optimizer


def paired(model, train, cfg, pairs, targets):
    contexts = torch.stack((2 * pairs, 2 * pairs + 1), dim=1).flatten()
    return paired_scores(
        model,
        train["full"][contexts],
        train["target"][targets[pairs].flatten()],
        cfg["pad"],
        cfg["stop"],
        chunk=cfg["vocab_chunk"],
    )


def step(model, adapters, optimizer, arm, train, cfg, indices, targets):
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for batch in indices.split(cfg["micro_pairs"]):
        scores, gap = paired(model, train, cfg, batch, targets)
        loss = objective(scores, gap, arm, cfg["beta"], cfg["nll_weight"]).sum() / (
            2 * len(indices)
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        loss.backward()
        total += float(loss.detach())
    torch.nn.utils.clip_grad_norm_(adapters.parameters(), cfg["clip_grad"], error_if_nonfinite=True)
    optimizer.step()
    return total


@torch.no_grad()
def evaluate(model, data, cfg, indices=None):
    count = len(data["full"]) // 2
    targets = assignment(count, 1, False)
    indices = torch.arange(count) if indices is None else indices
    collected = []
    for pairs in indices.split(cfg["micro_pairs"]):
        score, delta = paired(model, data, cfg, pairs, targets)
        collected.append(torch.cat((score, delta[:, None]), 1).cpu())
    return torch.cat(collected)


def metrics(values, beta):
    values = values.double()
    return {
        "positive_ce": float(-values[:, 0].mean()),
        "softplus": float(
            torch.nn.functional.softplus(beta * (values[:, 1] - values[:, 0])).mean() / beta
        ),
        "margin": float(values[:, 2].mean()),
        "margin_rate": float((values[:, 2] > 0).double().mean()),
    }


def smoke(model, train, cfg, plan):
    adapters, optimizer = prepare(model, plan)
    first = torch.arange(cfg["wiring"]["pairs"])
    targets = assignment(len(train["full"]) // 2, 1, False)
    control = evaluate(model, train, cfg, first)

    def value(s):
        return float(objective(s[:, :2], s[:, 2], "token", cfg["beta"], cfg["nll_weight"]).mean())

    initial = value(control)
    with adapters.connected(model):
        if not torch.equal(control, evaluate(model, train, cfg, first)):
            raise ValueError("Adapter injection changed initial logits")
        for _ in range(cfg["wiring"]["steps"]):
            step(model, adapters, optimizer, "token", train, cfg, first, targets)
        final = value(evaluate(model, train, cfg, first))
        coverage = adapters.coverage()
        if (
            not all(coverage)
            or not final < initial
            or any(p.grad is not None for p in model.parameters())
        ):
            raise ValueError("Action wiring failure")
    if not torch.equal(control, evaluate(model, train, cfg, first)):
        raise ValueError("Changed frozen language path")
    print("wiring", initial, final, len(coverage), flush=True)
    return {
        "initial": initial,
        "final": final,
        "gradient_paths": len(coverage),
        "exact_disable": True,
    }


def restore(model, plan, path):
    result = ReplyAdapters(model, plan["adapter"])
    result.load_export(torch.load(path, weights_only=True, map_location="cpu"))
    return result.eval()


def fit(model, train, dev, arm, cfg, plan, out, baseline):
    adapters, optimizer = prepare(model, plan)
    count = len(train["full"]) // 2
    stats = {"train": [], "validation": [], "swaps": []}
    scores = []
    stamp = time.perf_counter()
    path = out / (arm + ".pt")
    with adapters.connected(model):
        for epoch in range(1, cfg["epochs"] + 1):
            schedule = torch.randperm(
                count, generator=torch.Generator().manual_seed(cfg["seed"] + epoch)
            )
            targets = assignment(count, epoch, arm == "shuffled")
            total = 0.0
            for indices in schedule.split(cfg["batch_pairs"]):
                total += len(indices) * step(
                    model, adapters, optimizer, arm, train, cfg, indices, targets
                )
            coverage = adapters.coverage()
            if not all(coverage) or any(p.grad is not None for p in model.parameters()):
                raise ValueError("Incomplete or unintended action updates")
            predictions = evaluate(model, dev, cfg)
            scores.append(predictions.numpy())
            stats["swaps"].append(int((targets[:, 0] % 2).sum()))
            stats["train"].append(total / count)
            stats["validation"].append(metrics(predictions, cfg["beta"]))
            print(
                arm,
                epoch,
                round(total / count, 5),
                stats["validation"][-1],
                round(time.perf_counter() - stamp, 2),
                flush=True,
            )
        torch.save(adapters.export(), path)
    if not torch.equal(baseline, evaluate(model, dev, cfg)):
        raise ValueError("Adapters crossed training arms")
    loaded = restore(model, plan, path)
    with loaded.connected(model):
        replay = float((evaluate(model, dev, cfg) - predictions).abs().max())
    if not replay <= cfg["checkpoint_parity"]:
        raise ValueError("Checkpoint prediction drift")
    np.save(out / (arm + "_dev.npy"), np.stack(scores), allow_pickle=False)
    return stats | {
        "coverage": len(coverage),
        "seconds": time.perf_counter() - stamp,
        "replay": replay,
    }


def unique_prompts(data, contexts, pad):
    output = {}
    for view, name in enumerate(contexts):
        rows = data[name]
        sizes = _lengths(rows, pad).tolist()
        for row, size in enumerate(sizes):
            prompt = tuple(rows[row, :size].tolist())
            output.setdefault(prompt, []).append(view * len(rows) + row)
    return output


def predict(model, data, cfg, contexts, stops, path):
    limit = cfg["max_new_tokens"]
    prompts = unique_prompts(data, contexts, cfg["pad"])
    num = len(contexts) * len(data["full"])
    tokens = torch.full((num, limit), cfg["pad"], dtype=torch.int64)
    lengths = torch.zeros(num, dtype=torch.int64)
    by_size = {}
    for key in sorted(prompts):
        by_size.setdefault(len(key), []).append(key)
    for rows in by_size.values():
        for start in range(0, len(rows), cfg["batch"]):
            group = rows[start : start + cfg["batch"]]
            result, sizes = greedy_tokens(model, torch.tensor(group), cfg["pad"], stops, limit)
            result, sizes = result.cpu(), sizes.cpu()
            for index, key in enumerate(group):
                targets = prompts[key]
                tokens[targets] = result[index]
                lengths[targets] = sizes[index]
    if (lengths < 1).any() or (lengths > limit).any():
        raise ValueError("Incomplete generation")
    np.savez(
        path,
        tokens=tokens.numpy().reshape(len(contexts), -1, limit),
        lengths=lengths.numpy().reshape(len(contexts), -1),
    )
    return len(prompts)


def experiment(model, plan, manifest, root, out):
    config = (
        plan["training"]
        | plan["decoding"]
        | {"pad": plan["frozen"]["pad"], "stop": manifest["stops"][0]}
    )
    torch.manual_seed(config["seed"])
    train, dev = [read(root, split, manifest, plan) for split in ("train", "dev")]
    wiring = smoke(model, train, config, plan)
    baseline = evaluate(model, dev, config)
    np.save(out / "base_dev.npy", baseline.numpy(), allow_pickle=False)
    arms = {}
    for arm in plan["arms"]:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        arms[arm] = fit(model, train, dev, arm, config, plan, out, baseline)
        arms[arm]["peak_bytes"] = (
            torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
        )
    held = read(root, "stress", manifest, plan)
    generated = {}
    for name in plan["generation"]:
        args = (model, held, config, plan["contexts"], manifest["stops"], out / (name + ".npz"))
        if name == "base":
            generated[name] = predict(*args)
        else:
            adapter = restore(model, plan, out / (name + ".pt"))
            with adapter.connected(model):
                generated[name] = predict(*args)
        print("generated", name, generated[name], flush=True)
    if not torch.equal(baseline, evaluate(model, dev, config)):
        raise ValueError("Generations changed frozen weights")
    return {
        "wiring": wiring,
        "base": metrics(baseline, config["beta"]),
        "arms": arms,
        "generated": generated,
    }


def run(job, study, source, root, out):
    os.environ.update(
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        TOKENIZERS_PARALLELISM="false",
    )
    import transformers

    stamp = time.perf_counter()
    marker = root / "source.json"
    signature = json.loads(marker.read_bytes())
    files = signature["files"]
    if (
        qa.digest(marker) != source
        or signature["study"] != study
        or study != "action"
        or signature["trainer"] != files["v6_action_gpu.py"]
    ):
        raise ValueError("Changed action setup")
    for key, sha in files.items():
        if Path(key).is_absolute() or ".." in Path(key).parts or qa.digest(root / key) != sha:
            raise ValueError("Unexpected model dependency")
    manifest = json.loads((root / "inputs.json").read_bytes())
    plan = json.loads((root / "plan.json").read_bytes())
    device = torch.cuda.get_device_name()
    frozen = plan["frozen"]
    if (
        manifest["design"] != files["plan.json"]
        or plan["accelerator"] not in device
        or frozen["transformers"] != transformers.__version__
        or frozen["weights"] != "float16"
    ):
        raise ValueError("Unexpected language model, design or device")
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Expected empty training directory")
    info = {
        "job": job,
        "source": source,
        "study": study,
        "device": device,
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "design": manifest["design"],
    }
    print(info, flush=True)
    model = qa.load_model(frozen, manifest)
    info["parameters"] = sum(p.numel() for p in model.parameters())
    info["load_seconds"] = time.perf_counter() - stamp
    info.update(experiment(model, plan, manifest, root, out))
    info["outputs"] = {item.name: qa.digest(item) for item in sorted(out.iterdir())}
    info["seconds"] = time.perf_counter() - stamp
    if info["seconds"] > plan["wall_bound"]:
        raise TimeoutError("Exceeded action study budget")
    (out / "complete.json").write_text(
        json.dumps(info, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    print("complete", job, round(info["seconds"], 2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for option in ("job", "study", "source"):
        cli.add_argument("--" + option, required=True)
    args = cli.parse_args()
    run(args.job, args.study, args.source, Path.cwd(), Path.cwd() / "results")
