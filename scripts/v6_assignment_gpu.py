import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from inkling_duplex.utterance_bridge import UtteranceBridge

if __package__:
    from scripts import v6_assignment_loss as objective
    from scripts import v6_contrast_gpu as prior
else:
    import v6_assignment_loss as objective
    import v6_contrast_gpu as prior

original = prior.original
qa = prior.qa


def validate_groups(rows):
    for group in objective.groups_of(rows["group"]):
        for key in ("text", "audio"):
            x = rows[key][group]
            if not torch.equal(x, x[:1].expand_as(x)):
                raise ValueError("Expected the same words and aligned prompts for each group")


def augment(tokens, groups, arm, seed):
    if arm in ("base", "small", "joint", "pitch", "continued"):
        return tokens
    if arm not in ("permute", "shuffled"):
        raise ValueError("Unknown acoustic control")
    donor = tokens[original.permutation(groups, seed)]
    if arm == "shuffled":
        return donor
    return torch.cat((donor[..., :4], tokens[..., 4:]), dim=-1)


def train_epoch(lm, bridge, rows, weight, cfg, arm, optimizer, epoch):
    groups = rows["group"]
    x = augment(rows[arm], groups, arm, cfg["permutation"] + epoch)
    bridge.train()
    losses = []
    edge_count = 0
    for parts in objective.batches(
        groups, cfg["seed"] + epoch, cfg["group_batch"], cfg["microbatch"]
    ):
        optimizer.zero_grad(set_to_none=True)
        n = sum(map(len, parts))
        for part in parts:
            ans = rows["answer"][part]
            edges = objective.pairs(ans, groups[part], cfg["pad"], cfg["stop"])
            edge_count += len(edges)
            value = objective.vector(
                lm,
                rows["audio"][part],
                ans,
                cfg["pad"],
                bridge,
                x[part],
                weight[part],
                cfg["vocab_chunk"],
                edges,
                cfg["amount"],
            )
            (value.sum() / n).backward()
            losses.append(value.detach())
        torch.nn.utils.clip_grad_norm_(
            bridge.parameters(), cfg["clip_grad"], error_if_nonfinite=True
        )
        optimizer.step()
    bridge.eval()
    all_losses = torch.cat(losses)
    if len(all_losses) != len(groups):
        raise ValueError("Dropped training examples")
    return float(all_losses.mean()), edge_count


def fit(lm, train, dev, plan, arm, vocab, stops, study):
    cfg = (
        plan["frozen"]
        | plan["training"]
        | {
            "seed": plan["study_seeds"][study],
            "stop": stops[0],
            "amount": 0.0 if arm == "base" else plan["training"]["weighted"],
        }
    )
    train = train | {arm: prior.inputs(train, plan, arm)}
    dev = dev | {arm: prior.inputs(dev, plan, arm)}
    validate_groups(train)
    validate_groups(dev)
    edge_count = len(objective.pairs(train["answer"], train["group"], cfg["pad"], cfg["stop"]))
    if not edge_count:
        raise ValueError("No distinct target pairs")
    bridge = qa.initialize(lm, cfg, train[arm], vocab)
    optimizer = torch.optim.AdamW(
        bridge.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    forks = prior.objective.decisions(train["answer"], train["group"], cfg["pad"], stops[0])
    weight = prior.objective.weights(train["answer"], forks, cfg["pad"], cfg["weight"])
    best = float("inf")
    losses, valid = [], []
    for epoch in range(cfg["epochs"]):
        loss, observed = train_epoch(lm, bridge, train, weight, cfg, arm, optimizer, epoch)
        if observed != edge_count:
            raise ValueError("Lost a training pair")
        val = original.loss_vector(lm, bridge, dev, cfg, arm)
        risk = float(val.mean(dtype=np.float64))
        if not np.isfinite([loss, risk]).all():
            raise FloatingPointError("Non-finite development loss")
        losses.append(loss)
        valid.append(val)
        if risk < best:
            best, selected, chosen = risk, bridge.export(), epoch
        print(arm, epoch + 1, round(loss, 5), round(risk, 5), flush=True)
    model = UtteranceBridge.restore(selected).eval().to(next(bridge.parameters()).device)
    np.testing.assert_allclose(
        original.loss_vector(lm, model, dev, cfg, arm), valid[chosen], rtol=1e-5, atol=1e-5
    )
    return (
        model,
        np.stack(valid),
        {
            "epoch": chosen + 1,
            "seed": cfg["seed"],
            "assignment_pairs": edge_count,
            "lambda": cfg["amount"],
            "loss": losses,
            "validation": best,
            "parameters": model.trainable,
            "branch_tokens": int(forks.sum()),
            "branch_rows": int(forks.any(1).sum()),
            "targets": int((train["answer"] != cfg["pad"]).sum()),
        },
    )


def experiment(lm, plan, meta, root, out, study):
    if lm.training or any(p.requires_grad for p in lm.parameters()):
        raise ValueError("Expected a frozen language model")
    cfg = plan["frozen"] | plan["training"] | plan["decoding"] | {"stops": meta["stops"]}
    speakers = meta["speakers"]
    result = {}
    for source, target in zip(speakers, speakers[::-1], strict=True):
        train, dev = [prior.load(root, meta, source, p, plan) for p in ("train", "dev")]
        held = prior.load(root, meta, target, "test", plan)
        for arm in plan["studies"][study]:
            start = time.perf_counter()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            table = prior.vocabulary(root, meta, source, plan, arm)
            bridge, validation, record = fit(lm, train, dev, plan, arm, table, meta["stops"], study)
            key = f"{source}_{arm}"
            torch.save(bridge.export(), out / (key + ".pt"))
            rows = held | {arm: prior.inputs(held, plan, arm)}
            pred = original.evaluate(lm, rows, cfg, arm, bridge)
            np.savez(out / (key + ".npz"), **pred, validation=validation)
            result[key] = record | {
                "source": source,
                "target": target,
                "arm": arm,
                "seconds": time.perf_counter() - start,
                "peak_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
            }
            print("finished", key, round(result[key]["seconds"], 2), flush=True)
    return result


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
        raise ValueError("Deployment manifest changed")
    signatures = json.loads((root / "source.json").read_bytes())
    for name, expected in signatures["files"].items():
        if qa.digest(root / name) != expected:
            raise ValueError("Changed training input")
    manifest = json.loads((root / "inputs.json").read_bytes())
    plan = json.loads((root / "plan.json").read_bytes())
    device = torch.cuda.get_device_name()
    if (
        "T4" not in device
        or transformers.__version__ != plan["frozen"]["transformers"]
        or manifest["plan"] != qa.digest(root / "plan.json")
        or signatures["study"] != study
        or qa.digest(Path(__file__)) != signatures["trainer"]
        or plan["training"]["microbatch"] != qa.MICROBATCH
        or signatures["files"]["inputs.json"] != qa.digest(root / "inputs.json")
    ):
        raise ValueError("Unexpected GPU, version or experimental design")
    out.mkdir(exist_ok=True)
    lm = qa.load_model(plan["frozen"], manifest)
    info = {
        "job": job,
        "inputs": qa.digest(root / "inputs.json"),
        "study": study,
        "microbatch": qa.MICROBATCH,
        "source": source,
        "plan": manifest["plan"],
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "device": device,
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
    parser.add_argument("--study", choices=["first", "second", "third"], required=True)
    parser.add_argument("--source", required=True)
    args = parser.parse_args()
    run(args.job, args.study, Path("/content"), Path("/content/results"), args.source)
