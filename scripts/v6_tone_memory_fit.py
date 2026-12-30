from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import resource
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

if __name__ == "__main__":
    for env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[env] = "1"

import numpy as np

from scripts import v6_tone_memory_inputs as inputs
from scripts.v6_cache import digest
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed, write_once


PLAN = inputs.PLAN.with_name("tone_memory_fit_plan.json")
FIT = PLAN.with_name("tone_memory_fit.json")
EXPORT = PLAN.with_name("tone_memory_export.json")
WORK = inputs.ROOT / "tone_memory_fit"
SPEC = json.loads(PLAN.read_bytes())
CFG = SPEC["optimization"]
SEEDS = tuple(CFG["seeds"])
ARMS = tuple(CFG["arms"])
WIDTH = SPEC["export"]["width"]
SHAPES = {"query": (32, WIDTH), "key_value": (64, 960), "out": (WIDTH, 32)}


def cpu():
    import torch

    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if torch.get_num_threads() != 1 or torch.get_num_interop_threads() != 1:
        raise RuntimeError("Expected one CPU thread")


def rss():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else 1024 * peak


def fingerprint(arrays):
    h = hashlib.sha256()
    for key, a in sorted(arrays.items()):
        if type(a) is not np.ndarray or a.dtype.kind not in "ifb":
            raise ValueError("Expected plain numeric arrays")
        h.update(json.dumps([key, a.dtype.str, list(a.shape)], separators=(",", ":")).encode())
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def signature():
    spec = committed(PLAN)
    parent = committed(inputs.PLAN)
    if (
        spec != SPEC or spec["study"] != "P49" or spec["promotion"]
        or WIDTH != parent["backbone"]["hidden"]
        or list(inputs.TOKENS) != spec["export"]["vocabulary_rows"]
        or list(SEEDS) != parent["fit"]["seeds"]
        or list(ARMS) != [parent["fit"]["primary"], *parent["fit"]["matched_training"]]
        or sum(map(math.prod, SHAPES.values())) != CFG["adapter_only"]
        or CFG["adapter_only"] != parent["fit"]["parameters"]
        or any(sha(Path(k)) != v for k, v in spec["source"].items())
    ):
        raise ValueError("Unregistered P49 training inputs")
    inputs.frozen()
    return {
        "study": "P49",
        "plan": sha(PLAN),
        "trainer": sha(Path("scripts/v6_tone_memory_fit.py")),
        "exporter": sha(Path("scripts/v6_tone_memory_export.py")),
        "export": sha(EXPORT),
    }


def validate_export(pack):
    layout = {s: (n, WIDTH) for s, n in inputs.data.COUNTS.items()}
    layout.update(norm=(WIDTH,), head=(2, WIDTH), eps=())
    if (
        not isinstance(pack, dict) or set(pack) != layout.keys()
        or any(
            type(x) is not np.ndarray or x.shape != layout[name]
            or x.dtype != (np.float64 if name == "eps" else np.float16)
            or not np.isfinite(x).all()
            for name, x in pack.items()
        )
        or float(pack["eps"]) != SPEC["export"]["eps"]
        or np.array_equal(pack["head"][0], pack["head"][1])
    ):
        raise ValueError("Expected frozen pre-norm states, native Qwen norm and Go/Would rows only")


def exported():
    from scripts import v6_tone_memory_export

    pack = v6_tone_memory_export.frozen()
    validate_export(pack)
    return pack


def bank_hash(bank):
    return fingerprint({
        "views": bank.views,
        "prefix": bank.prefix,
        "code": bank.code,
        "ends": bank.ends,
        "prefix_ends": np.asarray([r.end_sample for r in bank.inventory.prefixes], np.int64),
        "indices": np.asarray([r.index for r in bank.inventory.probes + bank.inventory.prefixes], np.int64),
    })


def acoustic(bank, arm, training):
    if arm in ("relative", "foreign_relative"):
        x, valid = bank.arm(arm)
        other = "relative" if arm == "foreign_relative" else "foreign_relative"
        valid &= bank.arm(other)[1]
        x[~valid] = 0
        return x, valid
    return bank.arm("absolute" if arm == "shuffled" else arm, training=training)


class Readout:
    def __init__(self, pack):
        import torch

        self.scale = 1.0 + torch.tensor(pack["norm"], dtype=torch.float32, device="cpu")
        self.head = torch.tensor(pack["head"], dtype=torch.float32, device="cpu")
        self.eps = float(pack["eps"])

    def normalized(self, hidden):
        import torch

        if hidden.device.type != "cpu" or hidden.dtype != torch.float16 or hidden.shape[1:] != (WIDTH,):
            raise ValueError("Expected FP16 terminal hidden states on CPU")
        x = hidden.float()
        rms = torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps)
        return (x * rms * self.scale).half()

    def __call__(self, hidden):
        import torch

        go, would = torch.nn.functional.linear(self.normalized(hidden).float(), self.head).unbind(1)
        return would - go


@dataclass(frozen=True)
class Training:
    hidden: np.ndarray
    readout: Readout
    bank: inputs.Bank
    join: dict
    pairs: np.ndarray
    source: dict


def prepare(pack, bank):
    validate_export(pack)
    joined = inputs.local_join(bank, "train")
    pairs = joined["slots"].reshape(-1, 2)
    if ((pairs[:, 0] < 0) != (pairs[:, 1] < 0)).any():
        raise ValueError("Unpaired training input")
    pairs = pairs[pairs[:, 0] >= 0]
    if (
        not len(pairs) or not np.array_equal(np.sort(pairs.ravel()), np.arange(len(joined["text"])))
        or not np.array_equal(joined["text"][pairs[:, 0]], joined["text"][pairs[:, 1]])
        or (joined["audio"][pairs[:, 0]] == joined["audio"][pairs[:, 1]]).any()
    ):
        raise ValueError("Training pairs must cover each joined row exactly once")
    source = {
        "export_arrays": fingerprint(pack), "bank": bank_hash(bank), "join": fingerprint(joined),
        "coverage": bank.coverage(), "pairs": len(pairs), "rows": pairs.size,
    }
    return Training(pack["train"], Readout(pack), bank, joined, pairs, source)


def permutations(pairs, seed):
    rng = np.random.Generator(np.random.PCG64(seed + CFG["seed_offset"]))
    for _ in range(CFG["epochs"]):
        yield pairs[rng.permutation(len(pairs))]


def state_arrays(model):
    arrays = {name: p.detach().cpu().numpy().copy() for name, p in model.named_parameters()}
    validate_state(arrays)
    return arrays


def validate_state(state):
    if set(state) != SHAPES.keys() or any(
        type(x) is not np.ndarray or x.dtype != np.float32 or x.shape != SHAPES[k]
        or not np.isfinite(x).all() for k, x in state.items()
    ):
        raise ValueError("Invalid adapter checkpoint")


def restore(state):
    import torch
    from inkling_duplex.tone_memory import ToneAdapter

    validate_state(state)
    model = ToneAdapter(WIDTH)
    model.load_state_dict({k: torch.from_numpy(v) for k, v in state.items()}, strict=True)
    if fingerprint(state_arrays(model)) != fingerprint(state):
        raise ValueError("Adapter reload changed parameters")
    return model.eval().requires_grad_(False)


def _parity(model, readout, hidden, audio, valid):
    import torch

    with torch.no_grad():
        size = 2 * CFG["pairs_per_step"]
        for part, probe, mask in zip(hidden.split(size), audio.split(size), valid.split(size), strict=True):
            base = readout(part)
            disabled = model(part, probe, mask, enabled=False)
            zero = model(part, probe, mask)
            if (
                not torch.isfinite(base).all() or disabled is not part or not torch.equal(zero, part)
                or not torch.equal(readout(disabled), base) or not torch.equal(readout(zero), base)
            ):
                raise ValueError("Initial or disabled adapter changed the native path")


def train_one(training, arm, seed):
    import torch
    from inkling_duplex.tone_memory import ToneAdapter

    if seed not in SEEDS or arm not in ARMS or torch.get_num_threads() != 1:
        raise ValueError("Unregistered arm, seed or CPU thread count")
    started = time.perf_counter()
    bank = training.bank
    x, available = acoustic(bank, arm, bank)
    join = training.join
    targets = join["shuffled" if arm == "shuffled" else "target"]
    if not available.any() or bank.inventory.split != "development":
        raise ValueError("Missing development features")
    indices = torch.from_numpy(join["text"])
    recordings = torch.from_numpy(join["audio"])
    labels = torch.from_numpy(targets).float()
    hidden = torch.tensor(training.hidden, device="cpu")
    audio = torch.from_numpy(x)
    valid = torch.from_numpy(available)
    seen = int(available[join["audio"]].sum())
    model = ToneAdapter(WIDTH, seed=seed).train()
    initial = fingerprint(state_arrays(model))
    used, first = np.unique(join["text"], return_index=True)
    probes = audio.new_zeros((len(hidden), *inputs.SHAPE))
    mask = valid.new_zeros((len(hidden),))
    probes[used] = audio[recordings[first]]
    mask[used] = valid[recordings[first]]
    _parity(model, training.readout, hidden, probes, mask)
    del probes, mask
    params = tuple(model.parameters())
    optimizer = torch.optim.AdamW(
        params, lr=CFG["lr"], betas=tuple(CFG["betas"]), eps=CFG["eps"],
        weight_decay=CFG["weight_decay"], foreach=False, fused=False,
    )
    trace = []
    for order in permutations(training.pairs, seed):
        total, peak, steps = 0.0, 0.0, 0
        for batch in torch.from_numpy(order).split(CFG["pairs_per_step"]):
            ix = batch.flatten()
            j = recordings[ix]
            ok = valid[j]
            optimizer.zero_grad(set_to_none=True)
            updated = model(hidden[indices[ix]], audio[j], ok)
            margin = training.readout(updated)
            losses = torch.nn.functional.binary_cross_entropy_with_logits(margin, labels[ix], reduction="none")
            loss_sum = (losses * ok).sum()
            if not torch.isfinite(loss_sum):
                raise FloatingPointError("Nonfinite P49 training objective")
            (loss_sum / len(ix)).backward()
            if any(p.grad is None for p in params):
                raise ValueError("Disconnected tone parameters")
            norm = torch.nn.utils.clip_grad_norm_(params, CFG["clip_norm"], error_if_nonfinite=True, foreach=False)
            optimizer.step()
            total += float(loss_sum.detach())
            peak = max(peak, float(norm))
            steps += 1
        trace.append({
            "order": fingerprint({"rows": order}), "steps": steps,
            "loss_per_available": total / seen, "max_grad_norm": peak,
        })
    state = state_arrays(model)
    restore(state)
    if not state["out"].any():
        raise ValueError("The adapter never learned a residual")
    return state, {
        "arm": arm, "seed": seed, "initial": initial, "state": fingerprint(state),
        "epochs": trace, "available": seen, "base_parity": True, "reload_exact": True,
        "seconds": time.perf_counter() - started, "process_peak_rss_bytes": rss(),
        "torch": str(torch.__version__), "numpy": np.__version__, "threads": torch.get_num_threads(),
    }


def save_once(path, arrays, record):
    if path.resolve() != path.absolute() or path.exists() or "receipt" in arrays:
        raise FileExistsError("Expected an unused local artifact path")
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    handle = NamedTemporaryFile(dir=path.parent, prefix=".partial.", delete=False)
    try:
        with handle:
            np.savez(handle, receipt=np.frombuffer(raw, np.uint8), **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(handle.name, path)
    finally:
        Path(handle.name).unlink(missing_ok=True)


def saved(path, keys, expected=None):
    if path.resolve() != path.absolute() or not path.is_file():
        raise ValueError("Unbound local artifact")
    value = digest(path)
    if expected is not None and value != expected:
        raise ValueError("Local artifact changed after registration")
    with np.load(path, allow_pickle=False) as archive:
        if sorted(archive.files) != sorted([*keys, "receipt"]):
            raise ValueError("Unexpected artifact fields")
        raw = archive["receipt"]
        if raw.dtype != np.uint8 or raw.ndim != 1 or not 0 < raw.size < 65536:
            raise ValueError("Invalid embedded receipt")
        return {k: archive[k] for k in keys}, json.loads(raw.tobytes()), value


def path_for(arm, seed):
    if arm not in ARMS or seed not in SEEDS:
        raise ValueError("Unregistered checkpoint")
    return WORK / f"{arm}.{seed}.npz"


def read_job(arm, seed, binding, expected=None):
    state, meta, pin = saved(path_for(arm, seed), SHAPES, expected)
    validate_state(state)
    report = meta["report"]
    training = binding["training"]
    if (
        set(meta) != {"binding", "report"} or meta["binding"] != binding
        or report["arm"] != arm or report["seed"] != seed or report["state"] != fingerprint(state)
        or report["threads"] != 1 or not report["base_parity"] or not report["reload_exact"]
        or not 0 < report["seconds"] < math.inf or not 0 < report["process_peak_rss_bytes"]
        or not 0 < report["available"] <= training["rows"]
        or len(report["epochs"]) != CFG["epochs"] or not state["out"].any()
        or any(
            e["steps"] != math.ceil(training["pairs"] / CFG["pairs_per_step"])
            or not 0 <= e["max_grad_norm"] < math.inf or not 0 <= e["loss_per_available"] < math.inf
            for e in report["epochs"]
        )
    ):
        raise ValueError("Inconsistent P49 training run")
    return state, report | {"sha": pin}


def fit(training, binding, *, arm=None, seed=None):
    if (
        FIT.exists() or FIT.is_symlink() or binding["training"] != training.source
        or (arm is not None and arm not in ARMS) or (seed is not None and seed not in SEEDS)
    ):
        raise ValueError("Unregistered or already sealed P49 fit")
    for s in (SEEDS if seed is None else (seed,)):
        for name in (ARMS if arm is None else (arm,)):
            path = path_for(name, s)
            if not path.exists():
                state, report = train_one(training, name, s)
                save_once(path, state, {"binding": binding, "report": report})
            _, report = read_job(name, s, binding)
            print(name, s, round(report["seconds"], 3), report["process_peak_rss_bytes"], flush=True)


def collect(binding, training=None):
    jobs = {name: [] for name in ARMS}
    versions = set()
    for seed in SEEDS:
        initial, orders = set(), set()
        if training is not None:
            orders.add(tuple(fingerprint({"rows": o}) for o in permutations(training.pairs, seed)))
        for arm in ARMS:
            _, row = read_job(arm, seed, binding)
            if training is not None:
                _, mask = acoustic(training.bank, arm, training.bank)
                if row["available"] != int(mask[training.join["audio"]].sum()):
                    raise ValueError("Training availability differs from the registered arm")
            orders.add(tuple(e["order"] for e in row["epochs"]))
            initial.add(row["initial"])
            versions.add((row["torch"], row["numpy"]))
            jobs[arm].append(row)
        if len(initial) != 1 or len(orders) != 1:
            raise ValueError("Initial weights or paired minibatch schedule differ across controls")
    if len(versions) != 1 or len({r["initial"] for r in jobs["absolute"]}) != len(SEEDS):
        raise ValueError("Mixed environments or repeated initializations")
    return {"binding": binding, "jobs": jobs}


def frozen():
    record = committed(FIT)
    binding = record["binding"]
    if binding["source"] != signature() or collect(binding) != record:
        raise ValueError("Changed adapter fit or upstream inputs")
    return record


def main(argv=None):
    cli = argparse.ArgumentParser()
    stage = cli.add_mutually_exclusive_group(required=True)
    stage.add_argument("--fit", action="store_true")
    stage.add_argument("--seal", action="store_true")
    stage.add_argument("--verify", action="store_true")
    cli.add_argument("--arm", choices=ARMS)
    cli.add_argument("--seed", type=int, choices=SEEDS)
    args = cli.parse_args(argv)
    if (args.arm is not None or args.seed is not None) and not args.fit:
        cli.error("Only --fit accepts arm or seed selection")
    if args.verify:
        frozen()
        print("verified", digest(FIT))
        return
    if FIT.exists() or FIT.is_symlink():
        raise FileExistsError("P49 training already sealed")
    cpu()
    source = signature()
    training = prepare(exported(), inputs.load_bank("development"))
    binding = {"source": source, "training": training.source}
    if args.fit:
        fit(training, binding, arm=args.arm, seed=args.seed)
        return
    proof = collect(binding, training)
    if source != signature():
        raise ValueError("Sources changed during fit audit")
    write_once(FIT, proof)
    print("sealed", digest(FIT), training.source["rows"])


if __name__ == "__main__":
    main()
