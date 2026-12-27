import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from adaptive_s2s.utterance_tokens import ProductVocabulary
from inkling_duplex.utterance_bridge import UtteranceBridge

if __package__:
    from scripts import v6_contrast_loss as objective
    from scripts import v6_translate_gpu as original
else:
    import v6_contrast_loss as objective
    import v6_translate_gpu as original

qa = original.qa


def read(root, ref):
    return qa.verified(root / ref["name"], ref["sha"])


def load(root, meta, speaker, part, plan):
    rows = original.load_split(
        root, meta["language"][speaker][part], part, "bytes", plan["frozen"]["pad"]
    )
    packets = read(root, meta["acoustic"][speaker][part])
    spec = plan["acoustics"]
    dims = (len(rows["group"]), spec["slots"], spec["blocks"])
    if set(packets) != set(spec["widths"]):
        raise ValueError("Incomplete code sets")
    for key, tokens in packets.items():
        if tokens.shape != dims or tokens.dtype != np.uint8 or np.any(tokens >= spec["centers"]):
            raise ValueError("Wrong packet shape or ID")
        if not np.array_equal(tokens[:, :, 4:], packets["small"][:, :, 4:]):
            raise ValueError("Pitch packets differ across encoders")
        rows[key] = torch.from_numpy(tokens)
    if (
        tuple(rows["pq"].shape) != dims
        or rows["pq"].dtype != torch.uint8
        or torch.any(rows["pq"] >= spec["centers"])
        or not torch.equal(rows["pq"][:, :, :4], rows["small"][:, :, :4])
    ):
        raise ValueError("Acoustic row order or vocabulary changed")
    del rows["contour"]
    return rows


def vocabulary(root, meta, source, plan, arm):
    width, kind, _ = plan["arms"][arm]
    spec = plan["acoustics"]
    name = "pq" if kind == "pq" else width
    table = ProductVocabulary(**read(root, meta["tables"][source][name]))
    dims = (spec["blocks"], spec["centers"], spec["widths"][width] // spec["blocks"])
    if table.vectors.shape != dims or dims[0] != 8:
        raise ValueError("Invalid acoustic vocabulary dimensions")
    if kind == "pitch":
        if not np.array_equal(table.permutation, np.arange(len(table.mean))):
            raise ValueError("Pitch tracks must occupy the last four groups")
        table.mean[: len(table.mean) // 2] = 0
        table.vectors[:4] = 0
    return table


def inputs(rows, plan, arm):
    width, kind, _ = plan["arms"][arm]
    return rows["pq" if kind == "pq" else width]


def train_epoch(lm, bridge, rows, weight, cfg, arm, optimizer, epoch):
    x = rows[arm]
    if arm == "shuffled":
        x = x[original.permutation(rows["group"], cfg["permutation"] + epoch)]
    order = torch.randperm(len(x), generator=torch.Generator().manual_seed(cfg["seed"] + epoch))
    bridge.train()
    losses = []
    for batch in order.split(cfg["batch"]):
        optimizer.zero_grad(set_to_none=True)
        for part in batch.split(cfg["microbatch"]):
            nll = objective.vector(
                lm,
                rows["audio"][part],
                rows["answer"][part],
                cfg["pad"],
                bridge,
                x[part],
                weight[part],
                cfg["vocab_chunk"],
            )
            (nll.sum() / len(batch)).backward()
            losses.append(nll.detach())
        torch.nn.utils.clip_grad_norm_(
            bridge.parameters(), cfg["clip_grad"], error_if_nonfinite=True
        )
        optimizer.step()
    bridge.eval()
    return float(torch.cat(losses).mean())


def fit(lm, train, dev, plan, arm, vocab, stops):
    cfg = plan["frozen"] | plan["training"]
    train = train | {arm: inputs(train, plan, arm)}
    dev = dev | {arm: inputs(dev, plan, arm)}
    if arm == "uniform":
        return original.fit(lm, train, dev, cfg, arm, vocab)
    bridge = qa.initialize(lm, cfg, train[arm], vocab)
    optimizer = torch.optim.AdamW(
        bridge.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    forks = objective.decisions(train["answer"], train["group"], cfg["pad"], stops[0])
    weight = objective.weights(train["answer"], forks, cfg["pad"], cfg["weight"])
    best = float("inf")
    losses, valid = [], []
    for epoch in range(cfg["epochs"]):
        loss = train_epoch(lm, bridge, train, weight, cfg, arm, optimizer, epoch)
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
        train, dev = [load(root, meta, source, p, plan) for p in ("train", "dev")]
        held = load(root, meta, target, "test", plan)
        for arm in plan["studies"][study]:
            start = time.perf_counter()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            table = vocabulary(root, meta, source, plan, arm)
            bridge, validation, record = fit(lm, train, dev, plan, arm, table, meta["stops"])
            key = f"{source}_{arm}"
            torch.save(bridge.export(), out / (key + ".pt"))
            rows = held | {arm: inputs(held, plan, arm)}
            pred = original.evaluate(lm, rows, cfg, arm, bridge)
            np.savez(out / (key + ".npz"), **pred, validation=validation)
            if arm == "focus":
                for control in plan["controls"][study]:
                    model = None if control == "text" else bridge
                    values = original.evaluate(lm, rows | {"pq": rows[arm]}, cfg, control, model)
                    np.savez(out / f"{source}_{control}.npz", **values)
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
    parser.add_argument("--study", choices=["objective", "representation"], required=True)
    parser.add_argument("--source", required=True)
    args = parser.parse_args()
    run(args.job, args.study, Path("/content"), Path("/content/results"), args.source)
