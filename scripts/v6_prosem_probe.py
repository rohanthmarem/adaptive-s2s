import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts import v6_prosem as ps
from scripts import v6_prosem_audio as audio
from scripts import v6_prosem_metrics as metrics
from scripts import v6_prosem_slots as slots

CFG = ps.SPEC["probe"]
C = len(ps.LABELS)
ORDER = ["small", "v5", "wide", "continued", "large", "joint", "pq", "small_contour", *slots.CONFIG["controls"]]


class Head(nn.Module):
    def __init__(self, train):
        super().__init__()
        x = torch.from_numpy(train)
        self.register_buffer("center", x.mean((0, 1)))
        self.register_buffer("scale", x.std((0, 1), correction=0).clamp_min(1e-4))
        self.body = nn.Sequential(
            nn.Conv1d(train.shape[-1], 128, 3, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Dropout(CFG["dropout"]),
            nn.Conv1d(128, 128, 3, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
        )
        self.decision = nn.Sequential(nn.Dropout(CFG["dropout"]), nn.Linear(512, C))

    def forward(self, x):
        normalized = (x - self.center) / self.scale
        h = self.body(normalized.transpose(1, 2))
        return self.decision(torch.cat((h.mean(2), h.amax(2), h[:, :, -1], h[:, :, 0]), 1))


def development(speaker, part, receipt):
    if part not in ("train", "dev"):
        raise ValueError("Training accepts only source training and development sets")
    rows = ps.meta("targets", speaker, part, receipt["files"])
    keys = np.array([x["key"] for x in rows])
    data = audio.restore(speaker, part, receipt)
    if (
        not np.array_equal(keys, data["keys"])
        or [x["label"] for x in rows] != data["labels"].tolist()
        or [x["group"] for x in rows] != data["groups"].tolist()
    ):
        raise ValueError("Annotation alignment failed")
    return keys, metrics.Panel(
        data["labels"], data["groups"], np.array([x["predicate"] for x in rows]), data["lengths"]
    )


def quality(panel, logits, epoch):
    order = panel.order(logits)
    return metrics.macro_f1(panel.y, logits.argmax(1)), float(order.mean()), -epoch


@torch.inference_mode()
def predict(net, rows):
    net.eval()
    output = torch.cat([net(x) for x in torch.from_numpy(rows).split(128)]).numpy()
    metrics.validate(output, (len(rows), C))
    return output


def snapshot(models):
    return {
        f"{seed}.{key}": value.detach().cpu().numpy().copy()
        for seed, model in models.items()
        for key, value in model.state_dict().items()
    }


def replay(path, expected, values, seeds):
    saved = audio.load(path, expected)
    if {int(k.split(".", 1)[0]) for k in saved} != set(seeds):
        raise ValueError("Wrong ensemble replicas")
    outputs = []
    for seed in seeds:
        net = Head(np.zeros((1, slots.SLOTS, values.shape[-1]), np.float32))
        weights = {
            name.split(".", 1)[1]: torch.from_numpy(value)
            for name, value in saved.items()
            if name.startswith(f"{seed}.")
        }
        net.load_state_dict(weights)
        outputs.append(predict(net, values))
    return np.mean(outputs, axis=0)


def fit(x, y, dev, panel, cfg):
    if (
        set(y.tolist()) != set(range(C))
        or y.shape != (len(x),)
        or dev.shape != (len(panel.y), *x.shape[1:])
        or x.shape[1] != slots.SLOTS
    ):
        raise ValueError("Incomplete source inventory or invalid slot layout")
    models, optimizers = {}, {}
    for seed in cfg["seeds"]:
        torch.manual_seed(seed)
        models[seed] = Head(x)
        optimizers[seed] = torch.optim.AdamW(
            models[seed].parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
        )
    train = torch.from_numpy(x)
    labels = torch.from_numpy(y).long()
    weights = torch.bincount(labels).float().rsqrt()
    curve = []
    best = None
    for step in range(1, cfg["epochs"] + 1):
        outputs = []
        for seed, net in models.items():
            net.train()
            optimizer = optimizers[seed]
            torch.manual_seed(seed * 1000 + step)
            for ids in torch.randperm(len(train)).split(cfg["batch"]):
                z = net(train[ids])
                loss = F.cross_entropy(z, labels[ids], weight=weights)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
            outputs.append(predict(net, dev))
        pred = np.mean(outputs, axis=0)
        rank = quality(panel, pred, step)
        curve.append({"macro_f1": rank[0], "ordered": rank[1]})
        if best is None or rank > best:
            best, params, selected = rank, snapshot(models), pred
    return {"curve": curve, "epoch": -best[-1]}, params, selected


def pins():
    return {
        name: ps.committed(Path(name))
        for name in ("scripts/v6_prosem_probe.py", "scripts/v6_prosem_metrics.py")
    }


def base(arm, speaker):
    return ps.ROOT / "probe" / arm / speaker


def stamp(arm):
    audio_sha = ps.committed(ps.receipt("audio"))
    return {"source": pins(), "inputs": slots.record(arm, audio_sha)}


def train(arm):
    receipt = ps.read("audio")
    metadata = stamp(arm)
    for speaker in ps.SPEAKERS:
        started = time.monotonic()
        folder = base(arm, speaker)
        if (folder / "fit.json").exists():
            verified(arm, speaker, metadata, receipt)
            print(arm, speaker, "replayed", flush=True)
            continue
        train_keys, training = development(speaker, "train", receipt)
        dev_keys, panel = development(speaker, "dev", receipt)
        x = slots.retrieve(metadata["inputs"], speaker, "train", train_keys)
        dev = slots.retrieve(metadata["inputs"], speaker, "dev", dev_keys)
        record, params, logits = fit(x, training.y, dev, panel, CFG)
        record["weights"] = audio.publish(folder / "weights.npz", params)
        record["dev"] = audio.publish(folder / "dev.npz", {"keys": dev_keys, "logits": logits})
        ps.write_json(folder / "fit.json", {"stamp": metadata, "selection": record})
        print(arm, speaker, record["epoch"], round(time.monotonic() - started, 1), flush=True)


def verified(arm, speaker, metadata, receipt):
    folder = base(arm, speaker)
    path = folder / "fit.json"
    data = ps.checked(path, ps.digest(path))
    if data["stamp"] != metadata:
        raise ValueError("Stale probe")
    record = data["selection"]
    keys, panel = development(speaker, "dev", receipt)
    x = slots.retrieve(metadata["inputs"], speaker, "dev", keys)
    logits = replay(folder / "weights.npz", record["weights"], x, CFG["seeds"])
    expected = audio.load(folder / "dev.npz", record["dev"])
    rank = quality(panel, logits, record["epoch"])
    grid = record["curve"]
    if (
        not np.array_equal(expected["keys"], keys)
        or not np.allclose(expected["logits"], logits, atol=1e-6, rtol=0)
        or len(grid) != CFG["epochs"]
        or not 1 <= record["epoch"] <= len(grid)
        or rank != max((row["macro_f1"], row["ordered"], -i) for i, row in enumerate(grid, 1))
    ):
        raise ValueError("Stored development choice did not reproduce")
    return {
        "fit": ps.digest(path),
        "weights": record["weights"],
        "dev": record["dev"],
        "epoch": record["epoch"],
        "scores": metrics.summarize(panel, logits),
    }


def freeze():
    receipt = ps.read("audio")
    outputs = {}
    if set(ORDER) != set(slots.ARMS):
        raise ValueError("Confirm all protocol arms")
    for arm in ORDER:
        metadata = stamp(arm)
        outputs[arm] = {
            "inputs": ps.digest(ps.ROOT / "slots" / arm / "inputs.json"),
            "source": {s: verified(arm, s, metadata, receipt) for s in ps.SPEAKERS},
        }
        print(arm, [outputs[arm]["source"][s]["epoch"] for s in ps.SPEAKERS], flush=True)
    ps.seal("dev", {"probes": outputs, "audio": ps.digest(ps.receipt("audio")), "source": pins()})


def forecast():
    receipt = ps.read("audio")
    lock = ps.read("dev")
    if lock["audio"] != ps.digest(ps.receipt("audio")) or lock["source"] != pins():
        raise ValueError("Development lock has changed")
    info = {}
    for arm in ORDER:
        data = stamp(arm)
        entry = lock["probes"][arm]
        if entry["inputs"] != ps.digest(ps.ROOT / "slots" / arm / "inputs.json"):
            raise ValueError("Development input mismatch")
        info[arm] = {}
        for speaker in ps.SPEAKERS:
            target = ps.other(speaker)
            keys = np.array([x["key"] for x in ps.meta("waves", target, "test", receipt["files"])])
            xs = slots.retrieve(data["inputs"], target, "test", keys)
            path = base(arm, speaker) / "weights.npz"
            logits = replay(path, entry["source"][speaker]["weights"], xs, CFG["seeds"])
            blind = ps.split_file("predictions/" + arm, target, "test")
            info[arm][target] = audio.publish(blind, {"keys": keys, "logits": logits})
        print(arm, "predicted", flush=True)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("jobs", nargs="+", choices=[*ORDER, "freeze", "predict"])
    torch.set_num_threads(1)
    for job in parser.parse_args().jobs:
        if job == "freeze":
            freeze()
        elif job == "predict":
            ps.write_json(ps.ROOT / "probe/predictions.json", {"dev": ps.committed(ps.receipt("dev")), "files": forecast()})
        else:
            train(job)
