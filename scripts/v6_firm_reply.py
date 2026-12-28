import argparse
import gc
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from inkling_duplex.apple_scoring import score_answers
from scripts import run_v6_firm_adapt as trained
from scripts import v6_firm_data as data
from scripts import v6_firm_metrics as metrics
from scripts import v6_local_reply as local
from scripts import v6_reply as reply
from scripts import v6_turn_reply as tokens
from scripts.local_gpu import acquire_gpu

PAD = data.data.FROZEN["pad"]
SPEC = metrics.SPEC
ROOT = data.ROOT / "local"
VIEWS = ("val", "override", "full", "onset800", "active800")
BLIND = data.DESIGN.with_name("firm_predictions.json")
ORACLE = data.DESIGN.with_name("firm_requested.json")
SOURCES = (
    "scripts/v6_firm_reply.py",
    "scripts/v6_firm_features.py",
    "scripts/v6_firm_metrics.py",
    "scripts/v6_firm_data.py",
    "scripts/v6_firm_adapt.py",
    "scripts/v6_local_reply.py",
    "scripts/run_v6_firm_adapt.py",
    "scripts/v6_firm_rank.py",
    "scripts/v6_voice_wiring.py",
    "scripts/v6_reply.py",
    "scripts/v6_reply_data.py",
    "scripts/v6_turn_reply.py",
    "src/inkling_duplex/certainty_tokens.py",
    "src/inkling_duplex/timed_bridge.py",
    "src/inkling_duplex/apple_generation.py",
    "src/inkling_duplex/apple_scoring.py",
)


def trim(vector):
    if vector.ndim != 1 or vector.dtype.kind not in "iu" or (vector < 0).any():
        raise ValueError("Expected a nonnegative prompt vector")
    n = int((vector != PAD).sum())
    if n == 0 or np.any(vector[:n] == PAD):
        raise ValueError("Expected contiguous prompt and right padding")
    return torch.tensor(vector[:n], dtype=torch.long).unsqueeze(0)


def routes(fields, scores):
    table = metrics.table_inputs(scores)
    result = {"text": (None, "text", None)}
    for arm in SPEC["core"]:
        values = fields[arm.split("_")[0]]
        if arm == "small_clock":
            values = values.copy()
            values[..., :-4] = 0
        result[arm] = (arm, "audio", values)
    for key in data.BASE:
        name = "unmodified_" + key + "_crema"
        result[name] = (name, "audio", fields[key])
    for arm in ("codebook", "codebook_shuffled"):
        for name, q in table.items():
            result[arm + "_" + name] = (arm, "fixed_audio", q)
    return result


def requested(parts):
    one_hot = np.eye(2)[[metrics.ORDER.index(r["delivery"]) for r in parts["clips"]]]
    return {
        k + "_requested": (k, "fixed_audio", one_hot) for k in ("codebook", "codebook_shuffled")
    }


def load_models(folder, paths):
    def restore(arm, path):
        return (
            trained.fit.decode(arm, torch.load(path, weights_only=True, map_location="cpu"))
            .eval()
            .requires_grad_(False)
        )

    return {k: restore(k, folder / (k + ".pt")) for k in trained.fit.ARMS} | {
        "unmodified_" + k + "_crema": restore(k, paths[k + ".pt"]) for k in data.BASE
    }


def identify(public, local_identity, arrays):
    h = hashlib.sha256()
    h.update(data.corpus.fingerprint([public, local_identity]).encode())
    for key, value in sorted(arrays.items()):
        v = np.ascontiguousarray(value)
        if v.dtype.kind not in "fiu" or not np.isfinite(v).all():
            raise ValueError("Invalid input")
        h.update(data.corpus.fingerprint([key, v.shape, v.dtype.str]).encode())
        h.update(memoryview(v).cast("B"))
    return h.hexdigest()


def inputs():
    folder, _ = trained.lock()
    stamp, paths = data.originals()
    if data.metadata(stamp, paths) != data.ps.checked(data.INPUTS, data.ps.committed(data.INPUTS)):
        raise ValueError("Invalid training inputs")
    mask, bank, states = data.sources.verified_heads()
    waves = data.sources.signals()
    public = data.public.examples()
    parts, local_signals = local.recordings()
    private = data.corpus.fingerprint(
        [
            data.ps.digest(local.SOURCE),
            *[data.ps.digest(Path(r["audio_path"])) for r in parts["clips"]],
        ]
    )
    outputs = {}
    for part in VIEWS:
        if part in ("val", "override"):
            examples, ids = data.panel(public, part)
            raw = [waves[i] for i in ids]
            probes = {k: x[ids] for k, x in bank.items()}
        else:
            examples = parts
            raw = [s[part] for s in local_signals]
            probes = data.sources.representations(raw)
        x = data.fields(examples, raw, stamp, held=True)
        projection = data.sources.predict(probes, states)
        n = len(raw)
        if (
            projection.shape != (n, len(metrics.PROBES))
            or x["candidates"].shape[:2] != (n, 1 if part == "override" else 2)
            or any(len(v) != n for v in x.values())
        ):
            raise ValueError("Incomplete replay")
        outputs[part] = (examples, x, projection)
    return outputs, private, mask, folder, paths


def permissions(oracle):
    locks = [
        data.DESIGN,
        data.INPUTS,
        data.SEALED,
        data.sources.ASR,
        data.sources.HEADS,
        *(Path(p) for p in SOURCES),
    ]
    if oracle:
        locks.append(BLIND)
    return {
        "sources": {str(p): data.ps.committed(p) for p in locks},
        "weights": tokens.WEIGHTS,
        "oracle": bool(oracle),
        "backend": "mlx",
    }


def schedule(outputs, oracle):
    jobs = {}
    layout = {}
    for view, (parts, x, projection) in outputs.items():
        variants = requested(parts) if oracle else routes(x, projection)
        layout[view] = {}
        for name, (arm, condition, q) in variants.items():
            ids = []
            for i, answers in enumerate(x["candidates"]):
                prompt = trim(x[condition][i])
                candidates = torch.tensor(answers, dtype=torch.long)
                nonpad = candidates != PAD
                valid = nonpad.sum(1)
                if (valid < 2).any() or not torch.equal(
                    nonpad, torch.arange(candidates.shape[1])[None, :] < valid[:, None]
                ):
                    raise ValueError("Expected right padded replies including stop")
                candidates = candidates[:, : int(valid.max())].contiguous()
                features = {"prompt": prompt.numpy(), "answers": candidates.numpy()}
                slots = None
                if q is not None:
                    slots = torch.tensor(q[i : i + 1], dtype=torch.float32)
                    features["slots"] = slots.numpy()
                ident = identify(view, arm, features)
                jobs.setdefault(ident, (arm, prompt, candidates, slots))
                ids.append(ident)
            layout[view][name] = ids
    return jobs, layout


def trial(folder, ident, identity, job, run):
    target = folder / (ident + ".json")
    key = folder / (ident + ".start")
    if not key.exists():
        if run is None or target.exists():
            raise ValueError("Prediction without reservation")
        with key.open("x") as f:
            f.write(identity)
            f.flush()
            os.fsync(f.fileno())
        scores = np.asarray(run(*job), dtype=float)
        entry = {"id": ident, "binding": identity, "scores": scores.tolist()}
        data.ps.write_json(target, entry | {"checksum": data.corpus.fingerprint(entry)})
    if key.read_text() != identity or not target.exists():
        raise ValueError("Unfinished or mismatched local replay")
    entry = json.loads(target.read_bytes())
    if (
        entry.pop("checksum", None) != data.corpus.fingerprint(entry)
        or entry["id"] != ident
        or entry["binding"] != identity
        or set(entry) != {"id", "binding", "scores"}
    ):
        raise ValueError("Unmatched local prediction")
    scores = np.asarray(entry["scores"], dtype=float)
    if scores.shape != (len(job[2]),) or not np.isfinite(scores).all() or (scores > 0).any():
        raise ValueError("Expected all candidate scores")
    return scores


def model_run(folder, weights):
    import mlx.core as mx

    mx.set_cache_limit(64 * 1024**2)
    bridges = load_models(folder, weights)
    gc.collect()
    model = reply.load_decoder("mlx")

    def run(arm, prompt, candidates, slots):
        return score_answers(
            model,
            prompt,
            candidates,
            PAD,
            bridge=bridges[arm] if arm is not None else None,
            slots=slots,
        )

    return run


def count(layout):
    return {
        view: {
            "conditions": sorted(rows),
            "clips": len(next(iter(rows.values()))),
            "logical": sum(len(ids) for ids in rows.values()),
        }
        for view, rows in layout.items()
    }


def restore(layout, result):
    if {key for rows in layout.values() for ids in rows.values() for key in ids} != set(result):
        raise ValueError("Unmatched response inventory")
    return {
        view: {arm: np.stack([result[key] for key in ids]) for arm, ids in rows.items()}
        for view, rows in layout.items()
    }


def replay(pack, oracle, capture=False, freeze=False, seconds=None):
    if capture and (freeze or seconds is None or not np.isfinite(seconds) or seconds <= 0):
        raise ValueError("Require a finite capture window")
    seal = ORACLE if oracle else BLIND
    if capture and seal.exists():
        raise ValueError("Cannot recapture sealed responses")
    pins = permissions(oracle)
    outputs, private, _, folder, weights = pack
    jobs, layout = schedule(outputs, oracle)
    identity = data.corpus.fingerprint([pins, private, layout])
    area = ROOT / ("reference" if oracle else "predicted")
    index = area / "index.json"
    if capture:
        area.mkdir(mode=0o700, parents=True, exist_ok=True)
        data.ps.write_json(index, {"identity": identity})
    if json.loads(index.read_bytes()) != {"identity": identity}:
        raise ValueError("Local evaluation changed")
    run = None
    if capture and any(not (area / (ident + ".start")).exists() for ident in jobs):
        run = model_run(folder, weights)
    values = {}
    start = time.monotonic()
    for ident, job in jobs.items():
        if capture and time.monotonic() - start >= seconds:
            print("partial", len(values), len(jobs))
            return None
        values[ident] = trial(area, ident, identity, job, run)
        if capture and len(values) % 100 == 0:
            print("scored", len(values), len(jobs), round(time.monotonic() - start, 1), flush=True)
    tickets = {p.stem for p in area.glob("*.start")}
    saved = {p.stem for p in area.glob("*.json") if p.stem not in ("index", "sealed")}
    if tickets != set(jobs) or saved != set(jobs):
        raise ValueError("Unexpected local inventory")
    digest = data.corpus.fingerprint([identity, {k: v.tolist() for k, v in values.items()}])
    info = {"identity": identity, "complete": digest}
    record = pins | {"views": count(layout)}
    if capture:
        print("complete", len(jobs))
        return None
    if freeze:
        data.ps.write_json(area / "sealed.json", info)
        data.ps.write_json(seal, record)
        print("frozen", sum(v["logical"] for v in record["views"].values()))
        return None
    if (
        json.loads((area / "sealed.json").read_bytes()) != info
        or data.ps.checked(seal, data.ps.committed(seal)) != record
    ):
        raise ValueError("Unsealed local responses")
    return restore(layout, values)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("phase", choices=["capture", "freeze"])
    cli.add_argument("--oracle", action="store_true")
    cli.add_argument("--seconds", type=float, default=350)
    args = cli.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    with torch.inference_mode():
        permissions(args.oracle)
        loaded = inputs()
        if args.phase == "capture":
            with acquire_gpu("firm transfer"):
                replay(loaded, args.oracle, capture=True, seconds=args.seconds)
        else:
            replay(loaded, args.oracle, freeze=True)
