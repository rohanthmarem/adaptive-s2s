from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from adaptive_s2s import attention_moments as attention
from scripts import v6_listener_frames as frames
from scripts import v6_speaker_views as views
from scripts.v6_cache import digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

bank = frames.bank
ref = views.ref
src = frames.src
PLAN = frames.PLAN
CFG = PLAN["fit"]
SEEDS = CFG["seeds"]
NAMES = PLAN["pooling"]["history_arms"]


class Frames:
    def __init__(self, values, ticks):
        if (
            ticks.ndim != 1
            or not len(ticks)
            or ticks.dtype.kind not in "iu"
            or ticks.min() < 1
            or values.shape != (int(ticks.sum()), 192)
            or values.dtype != np.float32
            or not np.isfinite(values).all()
        ):
            raise ValueError("Mismatched projected frame lengths")
        self.values = torch.from_numpy(values)
        self.lengths = torch.from_numpy(ticks.astype(np.int64, copy=False))
        self.offsets = self.lengths.cumsum(0) - self.lengths

    def batch(self, ids):
        if (
            ids.ndim != 1
            or ids.dtype != torch.long
            or not len(ids)
            or ids.min() < 0
            or ids.max() >= len(self.lengths)
        ):
            raise ValueError("Invalid turn sample")
        lengths = self.lengths[ids]
        time = torch.arange(lengths.max())
        offsets = self.offsets[ids, None] + time
        padding = time >= lengths[:, None]
        x = self.values[offsets.masked_fill_(padding, 0)]
        return x.masked_fill_(padding.unsqueeze(-1), 0), lengths

    @torch.no_grad()
    def summarize(self, model, ids):
        return torch.cat([model.summarize(*self.batch(ix)) for ix in ids.split(64)])

    @torch.no_grad()
    def uniform(self):
        result = []
        for ix in torch.arange(len(self.lengths)).split(64):
            padded, lengths = self.batch(ix)
            x = padded.double()
            mean = x.sum(1) / lengths[:, None]
            variance = x.square().sum(1) / lengths[:, None] - mean.square()
            result.append(torch.cat((mean, (variance.clamp_min(0) + 1e-5).sqrt()), 1).float())
        return torch.cat(result)


@dataclass(frozen=True)
class Group:
    features: Frames
    data: ref.Data
    train: torch.Tensor
    dev: torch.Tensor


def prepare(features, raw):
    if not np.array_equal(features.lengths.numpy(), raw["ticks"]):
        raise ValueError("Listener rows do not match frame order")
    uniform = features.uniform()
    data = ref.prepare(uniform.numpy(), raw)
    z = (uniform - torch.from_numpy(data.mean)) / torch.from_numpy(data.std)
    train = torch.from_numpy(np.flatnonzero(raw["train"]))
    dev = torch.from_numpy(np.flatnonzero(~raw["train"]))
    data = replace(data, train=replace(data.train, x=z[train]), dev=replace(data.dev, x=z[dev]))
    return Group(features, data, train, dev)


def network(arm):
    if arm not in PLAN["arms"]:
        raise ValueError("Unknown readout")
    return attention.FrameAttention(192, PLAN["arms"][arm][-1])


@torch.inference_mode()
def validation(model, group, references):
    model.eval()
    summary = group.features.summarize(model, group.dev)
    return torch.stack([model.decide(summary, h) for h in references])


def learn(group, seed, path, meta, cfg=CFG):
    if path.exists() or path.with_suffix(".json").exists() or meta["seed"] != seed:
        raise ValueError("Refusing to overwrite or mislabel a trial")
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    data = group.data
    tr, dev = data.train, data.dev
    model = network(meta["arm"])
    model.set_statistics(torch.from_numpy(data.mean), torch.from_numpy(data.std))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    prior = views.references(data)
    losses = []
    for epoch in range(cfg["epochs"]):
        history = ref.schedules(tr.codes.numpy(), tr.actor, [seed + epoch * 100003])[0]
        recent = ref.augment(tr.x, history, rng.random(len(tr.x)))
        order = torch.from_numpy(rng.permutation(len(tr.x)))
        model.train()
        for idx in order.split(cfg["batch"]):
            optimizer.zero_grad(set_to_none=True)
            output = model(*group.features.batch(group.train[idx]), recent[idx])
            loss = ref.row_loss(output, tr.target[idx], tr.codes[idx])
            (tr.weights[idx] * len(tr.x) * loss).mean().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3, error_if_nonfinite=True)
            optimizer.step()
        predictions = validation(model, group, prior)
        value = ref.cost(predictions, dev)
        if not np.isfinite(value):
            raise ValueError("Nonfinite development loss")
        if not losses or value < min(losses):
            state = {k: p.detach().cpu().numpy().copy() for k, p in model.state_dict().items()}
            selected = predictions
        losses.append(value)
    scale, ce = ref.scale(selected, dev)
    save(
        path,
        meta,
        state
        | {
            "trace": np.array(losses),
            "inverse_temperature": np.array(scale),
            "score": np.array(ce),
        },
    )


def restore(path, meta, cfg=CFG):
    data = bank.block(path, meta, False)
    model = network(meta["arm"])
    state = model.state_dict()
    if set(data) != set(state) | {"score", "trace", "inverse_temperature"} or any(
        v.dtype.kind != "f" or not np.isfinite(v).all() for v in data.values()
    ):
        raise ValueError("Invalid checkpoint contents")
    if any(data[k].shape != v.shape or data[k].dtype != np.float32 for k, v in state.items()):
        raise ValueError("Mismatched frame network")
    trace = data["trace"]
    if (
        trace.shape != (cfg["epochs"],)
        or data["score"].shape
        or data["inverse_temperature"].shape
        or model.width != 192
        or (data["scale"] < 1e-5).any()
        or not 0 < data["score"] <= trace.min()
        or not 0.25 <= data["inverse_temperature"] <= 3
    ):
        raise ValueError("Inconsistent development selection")
    model.load_state_dict({k: torch.from_numpy(data[k]) for k in state}, strict=True)
    stats = {
        "epoch": int(np.argmin(trace)) + 1,
        "trace": trace.tolist(),
        "score": float(data["score"]),
        "inverse_temperature": float(data["inverse_temperature"]),
    }
    return model.eval().requires_grad_(False), stats


@torch.inference_mode()
def verify_stream(model, features, ids, reference):
    batch, lengths = features.batch(ids)
    summary = model.summarize(batch, lengths)
    logits = model.decide(summary, reference)
    session = model.stream()
    means = []
    outputs = []
    for row, length, history in zip(batch, lengths.tolist(), reference, strict=True):
        session.reset()
        for frame in row[:length]:
            last = session.push(frame, history[None])
        if session.count != length:
            raise ValueError("Streaming frame count changed")
        means.append(session.summary())
        outputs.append(last)
    delta = (torch.cat(means) - summary).abs().max().item()
    error = (torch.cat(outputs) - logits).abs().max().item()
    if not np.isfinite([error, delta]).all() or max(delta, error) > CFG["tolerance"]:
        raise ValueError("Online listener failed batch comparison")
    return {"summary_gap": delta, "logit_gap": error, "clips": len(ids)}


def audit(model, group, stats):
    data = group.data
    refs = views.references(data)
    output = validation(model, group, refs)
    alpha, score = ref.scale(output, data.dev)
    if (
        min(stats["trace"]) != ref.cost(output, data.dev)
        or stats["epoch"] != 1 + np.argmin(stats["trace"])
        or stats["score"] != score
        or stats["inverse_temperature"] != alpha
        or not np.array_equal(model.center.numpy(), data.mean)
        or not np.array_equal(model.scale.numpy(), data.std)
    ):
        raise ValueError("Checkpoint does not replay the selected trial")
    ids = torch.cat([torch.where(data.dev.codes == code)[0][:16] for code in (6, 7, 8)])
    return verify_stream(model, group.features, group.dev[ids], refs[0][ids])


def signature():
    files = [
        Path(p)
        for p in (
            __file__,
            frames.__file__,
            attention.__file__,
            views.__file__,
            ref.__file__,
            src.__file__,
            ref.features.__file__,
        )
    ]
    return {
        "plan": frames.sha(frames.SPEC),
        "inputs": frames.sha(frames.INPUTS),
        "source": frames.sha(src.LOCK),
        "reader": {p.name: frames.sha(p) for p in files},
        "numpy": np.__version__,
        "torch": str(torch.__version__),
    }


def case(arm, seed, meta):
    if arm not in PLAN["arms"] or seed not in SEEDS:
        raise ValueError("Unregistered training case")
    return frames.ROOT / "heads" / f"{arm}.{seed}.npz", meta | {"arm": arm, "seed": seed}


def calibrate(arm, group, meta, build):
    cases = []
    for seed in SEEDS:
        path, details = case(arm, seed, meta)
        start = perf_counter()
        if build and not path.exists() and not path.with_suffix(".json").exists():
            learn(group, seed, path, details)
        model, stats = restore(path, details)
        evidence = audit(model, group, stats)
        cases.append(stats | {"seed": seed, "file": digest(path), "stream": evidence})
        if build:
            print(
                arm,
                seed,
                stats["epoch"],
                round(stats["score"], 6),
                round(perf_counter() - start, 2),
                flush=True,
            )
    return cases


def training(arm=None):
    if arm is not None and (frames.FIT.exists() or arm not in PLAN["arms"]):
        raise ValueError("Unregistered training or locked development panel")
    if (
        NAMES != ["self", "foreign", "empty", "repeated_current"]
        or SEEDS != views.SEEDS
        or len(set(SEEDS)) != 3
        or PLAN["pooling"]["width"] != 192
        or PLAN["pooling"]["queries"] != 2
        or PLAN["pooling"]["groups"] != 2
        or CFG["epochs"] != 12
    ):
        raise ValueError("Unsupported listener protocol")
    stamp = signature()
    values, ticks, receipt = frames.details(frames.DEV)
    raw = src.development()
    meta = stamp | {"data": receipt["output"]}
    models = {}
    for name in PLAN["arms"] if arm is None else [arm]:
        group = prepare(Frames(frames.select(values, name), ticks), raw)
        models[name] = calibrate(name, group, meta, arm is not None)
        del group
    if stamp != signature():
        raise ValueError("Source changed while fitting listener")
    return {"metadata": meta, "models": models}


@torch.inference_mode()
def estimate(model, features, part, alpha):
    summary = features.summarize(model, torch.arange(len(features.lengths)))
    x = (summary[:, 0] - model.center) / model.scale
    own, other = part["self"], part["foreign"]
    if (
        model.training
        or own.ndim != 3
        or not len(own)
        or own.shape[1:] != (len(x), ref.HISTORY)
        or own.shape != other.shape
        or not np.array_equal(own < 0, other < 0)
        or not 0.25 <= alpha <= 3
    ):
        raise ValueError("Unmatched listener histories")
    for h in (own, other):
        if h.dtype.kind != "i" or h.min() < -1 or h.max() >= len(x):
            raise ValueError("History outside speaker panel")

    def scaled(history):
        return (model.decide(summary, history) * alpha).numpy()

    def relative(draws):
        return np.stack(
            [scaled(torch.from_numpy(ref.features.reference(x.numpy(), h))) for h in draws]
        )

    def fixed(reference):
        return np.repeat(scaled(reference)[None], len(own), axis=0)

    values = {
        "self": relative(own),
        "foreign": relative(other),
        "empty": fixed(torch.zeros_like(x)),
        "repeated_current": fixed(x * (ref.HISTORY / (ref.HISTORY + 2))),
    }
    start = (own < 0).all(-1)
    if any(
        not np.array_equal(values[k][start], values["empty"][start]) for k in ("self", "foreign")
    ):
        raise ValueError("Past speech used at turn zero")
    return values


def path_for(arm, domain):
    return frames.ROOT / "prediction" / f"{arm}.{domain}.npz"


def predict(arm, features, part, cases, meta):
    trials = []
    proof = []
    if [row["seed"] for row in cases] != SEEDS:
        raise ValueError("Incomplete seed set")
    for row in cases:
        path, details = case(arm, row["seed"], meta)
        model, stats = restore(path, details)
        if row != stats | {"file": digest(path), "seed": row["seed"], "stream": row["stream"]}:
            raise ValueError("Changed attention readout")
        outputs = estimate(model, features, part, stats["inverse_temperature"])
        trials.append(np.stack([outputs[k] for k in NAMES]))
        selection = torch.arange(min(16, len(features.lengths)))
        proof.append(verify_stream(model, features, selection, torch.zeros((len(selection), 384))))
    return np.stack(trials), proof


def predictions(parts, build=False):
    if build and frames.PRED.exists():
        raise ValueError("Listener predictions already locked")
    trained = committed(frames.FIT)
    if set(parts) != set(bank.DOMAINS) or set(trained["models"]) != set(PLAN["arms"]):
        raise ValueError("Different listener conditions")
    if trained["metadata"] != signature() | {"data": committed(frames.INPUTS)["output"]}:
        raise ValueError("Different training data or implementation")
    basis = frames.pool.study.ref.inputs(parts)
    prior = committed(frames.pool.study.ref.PRED)
    if any(v != prior[k] for k, v in basis.items()):
        raise ValueError("Changed listener cohort or order")
    context = basis | {
        "development": frames.sha(frames.FIT),
        "reference": frames.sha(frames.pool.PRED),
    }
    sources = {}
    records = {k: {} for k in PLAN["arms"]}
    for domain in bank.DOMAINS:
        values, ticks, source = frames.details(domain)
        sources[domain] = source
        if source["rows"] != len(parts[domain]["actors"]):
            raise ValueError("Different number of listener recordings")
        for arm, cases in trained["models"].items():
            features = Frames(frames.select(values, arm), ticks)
            meta = context | {"arm": arm, "domain": domain, "data": source["output"]}
            path = path_for(arm, domain)
            expected, proof = predict(arm, features, parts[domain], cases, trained["metadata"])
            packet = bank.block(path, meta, build)
            if packet is None:
                save(path, meta, {"logits": expected})
                packet = bank.block(path, meta, False)
            if (
                set(packet) != {"logits"}
                or packet["logits"].dtype != np.float32
                or not np.array_equal(packet["logits"], expected)
            ):
                raise ValueError("Frozen attention predictions changed")
            records[arm][domain] = {
                "sha": digest(path),
                "shape": list(expected.shape),
                "stream": proof,
            }
    return context | {"sources": sources, "arrays": records}


def main(command):
    if command in PLAN["arms"]:
        training(command)
        return
    development = command in ("freeze", "verify")
    path = frames.FIT if development else frames.PRED
    report = (
        training() if development else predictions(src.prior.panel(False), command == "capture")
    )
    if command in ("freeze", "capture"):
        write_once(path, report)
    elif committed(path) != report:
        raise ValueError("Different attention results")
    print(path, digest(path), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("command", choices=(*PLAN["arms"], "freeze", "verify", "capture", "replay"))
    torch.set_num_threads(1)
    main(cli.parse_args().command)
