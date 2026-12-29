import argparse
import fcntl
import hashlib
import json
import math
import os
import platform
import subprocess
import tempfile
import time
import zipfile
from contextlib import ExitStack, contextmanager
from importlib.metadata import version
from os import getpid
from pathlib import Path

import numpy as np

from scripts import v6_tone_listen as listen


BASE = Path(__file__).resolve().parents[1]
ROOT = BASE / "out/encoder_v6/aeq/listen"
PLAN = BASE / "experiments/encoder_v6/aeq_listen_plan.json"
RESULT = PLAN.with_name("aeq_listen.json")
ARMS = ("small", "wide", "gated", "late", "pair")
LAYERS = {"gated": (4, 8, 16), "late": (8, 12, 16), "pair": (8, 16, 24)}
COLUMNS = ("angry", "disgusted", "fearful", "happy", "neutral", "sad", "calm", "surprised")
DELIVERY = ("neutral", "amused", "anger")
GROUPS = 109
NATIVE = (49, 59, 107)
SAME = (49, 27, 31)
RATES = (16000, 44100)
BATCH_LIMIT = 0.05


def _require(condition, reason):
    if not condition:
        raise ValueError(f"AEQ acoustic capture rejected: {reason}")


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _pretty(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _bytes(path):
    _require(
        path.is_file() and path.resolve() == path and path.stat().st_size <= 2**20,
        "missing, linked or oversized receipt",
    )
    return path.read_bytes()


def _pins():
    raw = _bytes(PLAN)
    path = PLAN.relative_to(BASE).as_posix()
    _require(raw == subprocess.check_output(["git", "show", f"HEAD:{path}"], cwd=BASE), "plan")
    spec = json.loads(raw)
    pins = spec["sha256"]
    for key, expected in pins.items():
        _require(_sha(_bytes(BASE / key)) == expected, f"source drift {key}")
    metrics = json.loads(_bytes(PLAN.with_name("aeq_metrics_plan.json")))
    language = json.loads(_bytes(PLAN.with_name("aeq_language_plan.json")))
    proof = json.loads(_bytes(PLAN.with_name("aeq_language.json")))
    _require(
        spec["arms"] == list(ARMS)
        and set(ARMS) == set(listen.ARMS)
        and spec["groups"] == metrics["scripts"] == language["groups"] == GROUPS
        and spec["delivery"] == metrics["delivery"] == language["delivery"] == list(DELIVERY)
        and spec["raw_columns"] == metrics["raw_columns"] == list(COLUMNS)
        and spec["primary"] == metrics["focus"] == "gated"
        and spec["replay"]["batch_max_abs"] == BATCH_LIMIT
        and spec["language_sha256"] == proof["language_sha256"]
        and proof["passed"] is True and proof["encoded_groups"] == GROUPS,
        "incompatible contracts",
    )
    return pins | {path: _sha(raw)}


def _runtime():
    return {
        "python": platform.python_version(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "scipy": version("scipy"),
        "torch": version("torch"),
    }


def _publish(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    _require(path.parent.resolve() == path.parent, "linked destination")
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".pending-") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
        os.link(handle.name, path)


def _save(path, payload):
    _publish(path, _json({"sha256": _sha(_json(payload)), "payload": payload}))


def _read(path):
    raw = _bytes(path)
    record = json.loads(raw)
    _require(
        raw == _json(record) and set(record) == {"sha256", "payload"}
        and record["sha256"] == _sha(_json(record["payload"])),
        "checkpoint checksum",
    )
    return record["payload"]


@contextmanager
def _exclusive():
    ROOT.mkdir(parents=True, exist_ok=True)
    _require(ROOT.resolve() == ROOT, "linked root")
    with (ROOT / ".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _require(not RESULT.exists() and not RESULT.is_symlink(), "already frozen")
        yield


@contextmanager
def _archive():
    from scripts import v6_aeq_f64 as f64

    pin = f64.source.SOURCE["source"]
    with ExitStack() as stack:
        stream = f64.base._pinned(stack, f64.source.ARCHIVE, pin["bytes"], pin["sha256"])
        z = stack.enter_context(zipfile.ZipFile(stream))
        f64.source.directory(z, strict=True)
        yield z


def _convert(blob):
    from scripts import v6_aeq_f64 as f64

    item = f64.parse(blob)
    raw = np.frombuffer(blob, dtype="<f8", offset=f64.HEADER.size)
    if item.rate == 16000:
        signal = raw
    else:
        from scipy.signal import resample_poly

        signal = resample_poly(raw, 160, 441, window=("kaiser", 5.0), padtype="constant", cval=0)
    expected = (item.frames * 16000 + item.rate - 1) // item.rate
    _require(signal.shape == (expected,) and signal.dtype == np.float64, "resampling geometry")
    with np.errstate(over="raise", invalid="raise"):
        pcm = signal.astype("<f4")
    _require(len(pcm) and np.isfinite(pcm).all(), "invalid PCM")
    return pcm, {
        "source_sha256": item.sha.hex(),
        "frames": item.frames,
        "rate": item.rate,
        "samples": len(pcm),
        "pcm_sha256": _sha(pcm),
        "cast_max_abs": float(np.abs(pcm - signal).max()),
    }


def _wave(z, member):
    from scripts import v6_aeq_f64 as f64

    _require(0 < member.file_size <= f64.LIMITS.wave_bytes, "wave size")
    return _convert(z.read(member))


def _arrays(rows):
    _require(len(rows) == 3 * GROUPS, "incomplete cover")
    for key in ("member", "source_sha256", "pcm_sha256"):
        _require(len({r[key] for r in rows}) == len(rows), "repeated recording")
    _require(
        all(type(r[k]) is int for r in rows for k in ("member", "speaker", "rate")),
        "malformed metadata",
    )
    speakers = np.array([r["speaker"] for r in rows], dtype=np.int64).reshape(GROUPS, 3)
    rates = np.array([r["rate"] for r in rows], dtype=np.int64).reshape(GROUPS, 3)
    first, second = np.triu_indices(3, 1)
    _require(
        set(speakers.flat) == set(range(4))
        and tuple((speakers[:, first] == speakers[:, second]).sum(0)) == SAME
        and set(rates.flat) == set(RATES)
        and tuple((rates == 16000).sum(0)) == NATIVE,
        "speaker or source rate provenance",
    )
    return speakers, rates


def _subset(rows):
    selected = []
    for rate in RATES:
        ids = [i for i, r in enumerate(rows) if r["rate"] == rate]
        _require(len(ids) >= 2, "missing replay endpoints")
        selected.extend((ids[0], ids[-1]))
    return sorted(selected)


def _index(groups, z):
    from scripts import v6_aeq_f64 as f64

    _require(len(groups) == GROUPS, "script count")
    members = {v.filename: i for i, v in enumerate(z.infolist())}
    numbers, origins, rows = [], [], []
    voices = {}
    roles = (*DELIVERY, "disgust")
    for group in groups:
        n = group.number
        _require(
            type(n) is int and n > (numbers[-1] if numbers else 0)
            and group.full_id and group.joint and n == f64.source.number(group.raw["id"])
            and set(group.links) == set(group.identities) == set(roles),
            "unordered or unaligned scripts",
        )
        numbers.append(n)
        for role in roles:
            record = group.identities[role]
            name = group.links[role]
            _require(
                record.speaker and not record.issues and record.matches == 1
                and record.member_id == n and record.archive_role == record.member_role == role
                and f64.pcm.identify(None, name) == (n, role) and name in members
                and record.rate in RATES and record.channels == 1 and record.bits == 64
                and record.frames > 0,
                "original recording provenance",
            )
            origins.append([n, role, name, record.speaker, record.rate, record.frames])
            if role not in DELIVERY:
                continue
            _, row = _wave(z, z.getinfo(name))
            _require(
                (row["rate"], row["frames"]) == (record.rate, record.frames), "source mismatch"
            )
            speaker = voices.setdefault(record.speaker, len(voices))
            rows.append(row | {"member": members[name], "speaker": speaker})
    _require(len({entry[2] for entry in origins}) == 4 * GROUPS, "duplicated link")
    _arrays(rows)
    return {
        "numbers_sha256": _sha(_json(numbers)),
        "origins_sha256": _sha(_json(origins)),
        "rows": rows,
        "subset": _subset(rows),
    }


def _collect(files):
    from scripts import v6_aeq_f64 as f64

    proof, groups = f64.collect()
    _require(
        _pretty(proof) == _bytes(f64.RESULT)
        and proof["deliveries"]["joint"] == 4 * GROUPS
        and proof["groups"]["joint"] == GROUPS,
        "binary64 receipt",
    )
    with _archive() as z:
        index = _index(groups, z)
    return index | {"files": files, "runtime": _runtime()}


def prepare():
    with _exclusive():
        path = ROOT / "index.json"
        _require(not path.exists(), "preserve prepared index")
        index = _collect(_pins())
        _save(path, index)
        return {"clips": len(index["rows"]), "index_sha256": _sha(_json(index))}


def _prepared():
    files = _pins()
    index = _read(ROOT / "index.json")
    _require(index["files"] == files and index["subset"] == _subset(index["rows"]), "index")
    _arrays(index["rows"])
    return index


def _listener(arm):
    import torch
    from adaptive_s2s.causal_prosody import AFFECT_LABELS
    from inkling_duplex.tone_router import AFFECT_LABELS as ROUTER

    reader = listen.load(arm)
    model = reader.model
    head = model if arm == "small" else model.reader
    names = ("small",) * 5 if arm == "small" else (
        "small", "wide_delta", "early", "middle", "final"
    )
    layers = tuple(getattr(head, "layers", ()))
    _require(
        reader.arm == arm and AFFECT_LABELS == ROUTER == COLUMNS and listen.SAMPLES == 1280
        and torch.get_num_threads() == 1 and head.names == names
        and layers == LAYERS.get(arm, ()) and len(head.heads) == 3
        and all(0.25 <= scale <= 3 for _, scale in head.heads),
        "listener configuration",
    )
    digest = hashlib.sha256(_json([arm, names, layers, float(head.power), COLUMNS]))
    modules = [model.anchor]
    if arm != "small":
        modules.append(model.wave)
    for net, scale in head.heads:
        digest.update(_json(float(scale)))
        modules.append(net)
    for j, module in enumerate(modules):
        _require(not module.training, "unfrozen listener")
        for key, tensor in sorted(module.state_dict().items()):
            _require(tensor.device.type == "cpu", "non-CPU listener")
            digest.update(_json([j, key, str(tensor.dtype), list(tensor.shape)]))
            digest.update(tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy())
    for name, basis in sorted(head.bases.items()):
        for arr in basis:
            digest.update(_json([name, str(arr.dtype), arr.shape]))
            digest.update(np.ascontiguousarray(arr))
    return reader, digest.hexdigest()


def _encode(vector):
    _require(
        isinstance(vector, np.ndarray) and not np.ma.isMaskedArray(vector)
        and vector.dtype == np.float32 and vector.shape == (1, len(COLUMNS))
        and np.isfinite(vector).all(),
        "expected eight finite calibrated logits",
    )
    return vector.astype("<f4", copy=False).tobytes().hex()


def _decode(value):
    _require(isinstance(value, str) and len(value) == 64, "logit length")
    vector = np.frombuffer(bytes.fromhex(value), dtype="<f4")
    _require(_encode(vector[None]) == value, "noncanonical logits")
    return vector


def _binding(index, arm, captured):
    return _sha(_json([_sha(_json(index)), arm, _sha(_json(captured)) if captured else None]))


def _directory(arm, replay):
    return ROOT / arm / ("replay" if replay else "capture")


def _records(index, arm, captured=None):
    replay = captured is not None
    order = index["subset"] if replay else list(range(len(index["rows"])))
    binding = _binding(index, arm, captured)
    directory = _directory(arm, replay)
    ledger = []
    if directory.exists() or directory.is_symlink():
        _require(directory.resolve() == directory, "linked checkpoint directory")
        names = sorted(p.name for p in directory.iterdir() if not p.name.startswith(".pending-"))
        _require(names == [f"{i:04}.json" for i in order[:len(names)]], "non-prefix checkpoints")
        fields = {"binding", "case", "pid", "model", "stream"}
        if replay:
            fields.add("batch")
        for i, name in zip(order[:len(names)], names, strict=True):
            row = _read(directory / name)
            _require(
                set(row) == fields
                and row["binding"] == binding and type(row["case"]) is int and row["case"] == i
                and type(row["pid"]) is int and row["pid"] > 0
                and len(bytes.fromhex(row["model"])) == 32 and len(row["model"]) == 64
                and (not ledger or row["model"] == ledger[0]["model"]),
                "changed case, model or provenance",
            )
            _decode(row["stream"])
            if replay:
                _check_replay(row, captured)
            ledger.append(row)
    return order, ledger


def _check_replay(row, captured):
    original = captured[row["case"]]
    _require(
        all(r["pid"] != row["pid"] for r in captured) and row["model"] == original["model"]
        and row["stream"] == original["stream"],
        "new-process stream mismatch",
    )
    error = np.abs(_decode(row["batch"]).astype(np.float64) - _decode(row["stream"])).max()
    _require(error <= BATCH_LIMIT, "independent batch mismatch")
    return float(error)


def _sealed(index, arm, captured=None):
    order, records = _records(index, arm, captured)
    _require(len(records) == len(order), "incomplete observations")
    path = _directory(arm, captured is not None).with_suffix(".json")
    _require(_read(path) == _sha(_json(records)), "changed sealed observations")
    return records


def _run(index, arm, limit, until, captured):
    replay = captured is not None
    directory = _directory(arm, replay)
    seal = directory.with_suffix(".json")
    order, records = _records(index, arm, captured)
    start = len(records)
    bound = len(order) if limit is None else min(start + limit, len(order))
    binding = _binding(index, arm, captured)
    pid = getpid()
    if seal.exists() or seal.is_symlink():
        _sealed(index, arm, captured)
    elif start < bound and time.time() < until:
        _require(not replay or all(r["pid"] != pid for r in captured), "new process required")
        with _archive() as z:
            if time.time() < until:
                reader, model = _listener(arm)
                expected = captured if replay else records
                _require(not expected or model == expected[0]["model"], "listener state drift")
                for i in order[start:bound]:
                    if time.time() >= until:
                        break
                    item = index["rows"][i]
                    pcm, observed = _wave(z, z.infolist()[item["member"]])
                    _require(all(item[k] == v for k, v in observed.items()), "PCM drift")
                    if time.time() >= until:
                        break
                    row = {
                        "binding": binding, "case": i, "model": model, "pid": pid,
                        "stream": _encode(listen.read(reader, pcm)),
                    }
                    _require(_sha(pcm) == item["pcm_sha256"], "listener mutated PCM")
                    if replay:
                        row["batch"] = _encode(listen.batch_reference(reader, pcm))
                        _check_replay(row, captured)
                    _save(directory / f"{i:04}.json", row)
                    records.append(row)
                    if len(records) % 16 == 0:
                        print(arm, directory.name, len(records), len(order), flush=True)
    complete = len(records) == len(order)
    if complete and not seal.exists():
        _require(_records(index, arm, captured)[1] == records, "checkpoint readback")
        _save(seal, _sha(_json(records)))
    return {
        "stage": directory.name, "arm": arm, "total": len(order), "completed": len(records),
        "new": len(records) - start, "complete": complete, "sha256": _sha(_json(records)),
    }


def _work(arm, limit, until, replay):
    _require(arm in ARMS, "unknown arm")
    _require(limit is None or type(limit) is int and limit > 0, "invalid limit")
    _require(until is None or math.isfinite(until) and until > 0, "invalid Unix deadline")
    with _exclusive():
        index = _prepared()
        _require(_runtime() == index["runtime"], "changed acoustic runtime")
        previous = _sealed(index, arm) if replay else None
        return _run(index, arm, limit, math.inf if until is None else until, previous)


def capture(arm, *, limit=None, until=None):
    return _work(arm, limit, until, False)


def replay(arm, *, limit=None, until=None):
    return _work(arm, limit, until, True)


def _panel(index):
    rows = index["rows"]
    speakers, rates = _arrays(rows)
    arms, logits = {}, {}
    for arm in ARMS:
        captured = _sealed(index, arm)
        checks = _sealed(index, arm, captured)
        raw = np.stack([_decode(r["stream"]) for r in captured]).reshape(GROUPS, 3, 8)
        logits[arm] = raw
        arms[arm] = {
            "capture_sha256": _sha(_json(captured)),
            "replay_sha256": _sha(_json(checks)),
            "model_sha256": captured[0]["model"],
            "logits_sha256": _sha(raw),
            "captures": len(captured),
            "exact_replays": len(checks),
            "batch_max_abs": max(_check_replay(r, captured) for r in checks),
        }
    report = {
        "schema": 1,
        "study": "aeq_listen",
        "plan_sha256": index["files"][PLAN.relative_to(BASE).as_posix()],
        "runtime": index["runtime"],
        "index_sha256": _sha(_json(index)),
        "numbers_sha256": index["numbers_sha256"],
        "origins_sha256": index["origins_sha256"],
        "source_sha256": _sha(_json([r["source_sha256"] for r in rows])),
        "pcm_sha256": _sha(_json([r["pcm_sha256"] for r in rows])),
        "speakers_sha256": _sha(speakers),
        "rates_sha256": _sha(rates),
        "groups": GROUPS,
        "original_links": GROUPS * 4,
        "delivery": list(DELIVERY),
        "raw_columns": list(COLUMNS),
        "primary": "gated",
        "inputs": len(rows),
        "samples": sum(row["samples"] for row in rows),
        "cast_max_abs": {
            str(k): max(r["cast_max_abs"] for r in rows if r["rate"] == k) for k in RATES
        },
        "arms": arms,
        "evaluation": False,
        "promotion": False,
    }
    return report, (logits, speakers, rates)


def freeze():
    with _exclusive():
        index = _prepared()
        report, _ = _panel(index)
        _require(_collect(index["files"]) == index, "input revalidation")
        _publish(RESULT, _pretty(report))
        return {"frozen": True, "sha256": _sha(_bytes(RESULT))}


def load(expected_sha256=None):
    raw = _bytes(RESULT)
    _require(expected_sha256 is None or _sha(raw) == expected_sha256, "aggregate digest")
    report, panel = _panel(_prepared())
    _require(raw == _pretty(report), "aggregate drift")
    return panel


def main(argv=None):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    for fn in (prepare, capture, replay, freeze):
        command = sub.add_parser(fn.__name__)
        command.set_defaults(run=fn)
        if fn in (capture, replay):
            command.add_argument("arm", choices=ARMS)
            command.add_argument("--limit", type=int)
            command.add_argument("--until", type=float)
    options = vars(parser.parse_args(argv))
    options.pop("command")
    run = options.pop("run")
    print(_json(run(**options)).decode(), flush=True)


if __name__ == "__main__":
    main()
