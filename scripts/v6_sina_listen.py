import argparse
import io
import json
import os
import time

import numpy as np

from scripts import policy_sina_common as common
from scripts import policy_sina_pcm as pcm
from scripts import v6_aeq_listen as frozen
from scripts import v6_perceived_strength_features as p52

PLAN = frozen.PLAN.with_name("sina_listen_plan.json")
PLAN_SHA = "c63bac7547d4ea28a85400619620e0857f3849347e6760a3445e5ba3583d4235"
ARMS = ("small", "wide", "gated", "late")
ROOT = common.WORK / "features"
LOCK = "capture.json"
BATCH = 24


def contract():
    if common.committed(PLAN) != PLAN_SHA:
        raise ValueError("Terminal feature plan changed")
    plan = json.loads(PLAN.read_bytes())
    for path, digest in plan["pins"].items():
        if common.committed(common.BASE / path) != digest:
            raise ValueError("Changed acoustic extraction input")
    parent = json.loads(frozen.PLAN.read_bytes())
    for path, digest in parent["sha256"].items():
        if (
            path.startswith(("scripts/", "src/", "experiments/encoder_v6/"))
            and common.committed(common.BASE / path) != digest
        ):
            raise ValueError("Changed frozen listener source")
    models = json.loads(frozen.RESULT.read_bytes())["arms"]
    inputs, stamp = common.receipt("input.json")
    entries = pcm.manifest()
    totals = pcm.totals(entries)
    if (
        inputs["study"] != "P75B"
        or totals["records"] != plan["inputs"]
        or totals["ticks"] != plan["ticks"]
    ):
        raise ValueError("Invalid blinded audio inventory")
    return entries, {
        "study": "P75B",
        "stage": "terminal_views",
        "plan_sha256": PLAN_SHA,
        "input_sha256": stamp,
        "sources": common.sources(
            __file__, pcm.__file__, p52.__file__, frozen.__file__
        ),
        "models": {arm: models[arm]["model_sha256"] for arm in ARMS},
        "totals": totals,
        "runtime": frozen._runtime(),
    }


def identity(entries):
    sizes = np.array([n for _, n in entries], dtype="<i8")
    return {
        "id": np.frombuffer(
            b"".join(bytes.fromhex(uid) for uid, _ in entries), np.uint8
        )
        .reshape(len(entries), 32)
        .copy(),
        "samples": sizes,
        "ticks": (sizes + pcm.TICK - 1) // pcm.TICK,
    }


def prosody(chunks):
    from adaptive_s2s.causal_prosody import extract_causal_frames

    state = None
    frames = np.empty((4 * len(chunks), 42), "<f2")
    for i, chunk in enumerate(chunks):
        current, _, state = extract_causal_frames(chunk, state)
        frames[i * 4 : (i + 1) * 4] = current
    if not np.isfinite(frames).all() or np.abs(frames).max() > 4:
        raise ValueError("Invalid prosody frames")
    return p52._describe(frames, None, ("ordered",))[0].astype("<f4")


def encode(model, arm, wave):
    if (
        arm not in ARMS
        or wave.ndim != 1
        or wave.dtype != np.float32
        or not wave.size
        or not np.isfinite(wave).all()
    ):
        raise ValueError("Invalid listener or PCM")
    chunks = np.pad(wave, (0, -wave.size % pcm.TICK)).reshape(-1, pcm.TICK)
    turn = model.stream()
    for chunk in chunks:
        turn.push(chunk)
    result = {arm + "_logits": turn.scores().numpy()}
    if arm == "small":
        from adaptive_s2s.speaker_views import project

        first = project(model.bases["small"], turn.moments.pooled()[None], model.power)
        result[arm] = np.tile(first, (5, 1))
        result["prosody"] = prosody(chunks)
    else:
        result[arm] = turn.vector().reshape(5, 192)
    return result


def validate(data, arm, entries):
    expected = identity(entries)
    widths = {arm: (5, 192), arm + "_logits": (3, 8)}
    if arm == "small":
        widths["prosody"] = (20,)
    if arm not in ARMS or set(data) != set(expected) | set(widths):
        raise ValueError("Wrong feature columns")
    for key, value in expected.items():
        if data[key].dtype != value.dtype or not np.array_equal(data[key], value):
            raise ValueError("Waveform identity mismatch")
    for key, shape in widths.items():
        x = data[key]
        if (
            x.dtype != np.float32
            or x.shape != (len(entries), *shape)
            or not np.isfinite(x).all()
        ):
            raise ValueError("Wrong shape or invalid terminal values")
    if arm == "small" and not (data[arm] == data[arm][:, :1]).all():
        raise ValueError("Unexpected distinct small listener views")
    return data


def waveform(uid, n):
    return pcm.read(pcm.DIRECTORY / (uid + ".f32"), uid, n)


def block(arm, model, entries, read_wave=waveform):
    rows = []
    for uid, n in entries:
        wave = read_wave(uid, n)
        if wave.size != n or common.sha(wave) != uid:
            raise ValueError("Incorrect PCM in block")
        rows.append(encode(model, arm, wave))
    data = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
    return validate({**identity(entries), **data}, arm, entries)


def write(path, meta, data):
    stream = io.BytesIO()
    np.savez(stream, **data)
    blob = stream.getvalue()
    stamp = bytes.fromhex(common.sha(common.encoded(meta) + blob))
    return common.store_once(path, stamp + blob)


def read(path, meta, arm, entries):
    if path.is_symlink() or path.stat().st_size > 1048576:
        raise ValueError("Invalid listener block file")
    raw = path.read_bytes()
    if raw[:32].hex() != common.sha(common.encoded(meta) + raw[32:]):
        raise ValueError("Stale or damaged listener block")
    with np.load(io.BytesIO(raw[32:]), allow_pickle=False) as archive:
        return validate(dict(archive), arm, entries)


def replay_indices(entries):
    sizes = [n for _, n in entries]
    return sorted(
        {0, len(entries) - 1, int(np.argmin(sizes)), int(np.argmax(sizes))},
        reverse=True,
    )


def groups(arm, entries, spec):
    for i in range(0, len(entries), BATCH):
        yield (
            ROOT / arm / f"{i:04d}.block",
            {**spec, "arm": arm, "offset": i},
            entries[i : i + BATCH],
        )


def listener(arm, spec):
    reader, stamp = frozen._listener(arm)
    if stamp != spec["models"][arm]:
        raise ValueError("Frozen listener changed")
    return reader.model


def capture(arm, limit):
    if limit < 1 or (common.PUBLIC / LOCK).exists():
        raise ValueError("Invalid batch count or sealed capture")
    entries, spec = contract()
    model = None
    done = added = 0
    for path, meta, rows in groups(arm, entries, spec):
        if not path.exists():
            if added == limit:
                break
            if model is None:
                model = listener(arm, spec)
            data = block(arm, model, rows)
            write(path, meta, data)
            added += 1
        read(path, meta, arm, rows)
        done += len(rows)
        print("checked", arm, done, len(entries), flush=True)
    return {"arm": arm, "records": done, "new_blocks": added}


def collect(arm, entries, spec):
    packets = list(groups(arm, entries, spec))
    folder = ROOT / arm
    if folder.is_symlink() or set(folder.iterdir()) != {p for p, _, _ in packets}:
        raise ValueError("Incomplete or extra listener blocks")
    tables = [read(path, meta, arm, rows) for path, meta, rows in packets]
    return validate(
        {k: np.concatenate([values[k] for values in tables]) for k in tables[0]},
        arm,
        entries,
    )


def fingerprint(data):
    return {key: common.sha(np.ascontiguousarray(value)) for key, value in data.items()}


def proof(arm, data, entries, spec):
    indices = replay_indices(entries)
    return {
        "binding": common.sha(common.encoded(spec)),
        "arm": arm,
        "n": len(indices),
        "all": fingerprint(data),
        "replay": fingerprint({key: value[indices] for key, value in data.items()}),
    }


def replay(arm):
    entries, spec = contract()
    data = collect(arm, entries, spec)
    expected = proof(arm, data, entries, spec)
    rows = [entries[i] for i in replay_indices(entries)]
    fresh = block(arm, listener(arm, spec), rows)
    if fingerprint(fresh) != expected["replay"]:
        raise ValueError("Fresh terminal projection or prosody mismatch")
    digest = common.store_once(ROOT / (arm + ".json"), common.encoded(expected))
    return {"arm": arm, "replayed": len(rows), "sha256": digest}


def assembled():
    entries, spec = contract()
    data = identity(entries)
    replays = {}
    for arm in ARMS:
        table = collect(arm, entries, spec)
        replay_bytes = common.encoded(proof(arm, table, entries, spec))
        digest = common.sha(replay_bytes)
        common.checked(ROOT / (arm + ".json"), digest)
        replays[arm] = digest
        data.update(table)
    return data, {**spec, "arrays": fingerprint(data), "replays": replays}


def load():
    saved, _ = common.receipt(LOCK)
    data, actual = assembled()
    if {"protocol_sha256": common.PLAN_SHA, **actual} != saved:
        raise ValueError("Changed terminal capture")
    return data


def main():
    os.umask(0o077)
    cli = argparse.ArgumentParser()
    commands = cli.add_subparsers(required=True, dest="command")
    record = commands.add_parser("capture")
    record.add_argument("arm", choices=ARMS)
    record.add_argument("--limit", type=int, required=True)
    commands.add_parser("replay").add_argument("arm", choices=ARMS)
    commands.add_parser("freeze")
    commands.add_parser("verify")
    args = cli.parse_args()
    start = time.monotonic()
    if args.command == "capture":
        result = capture(args.arm, args.limit)
    elif args.command == "replay":
        result = replay(args.arm)
    elif args.command == "freeze":
        _, record = assembled()
        result = {"freeze": common.publish(LOCK, record)}
    else:
        result = {"verified": len(load()["ticks"])}
    print(json.dumps({**result, "seconds": time.monotonic() - start}))


if __name__ == "__main__":
    main()
