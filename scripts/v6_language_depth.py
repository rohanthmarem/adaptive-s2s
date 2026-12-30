from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from adaptive_s2s.listener_reference import pool
from adaptive_s2s.voice_directions import direction
from scripts import v6_deep_voice_stream as live
from scripts import v6_gated_pool as gated
from scripts import v6_language_data as data
from scripts import v6_language_features as language
from scripts import v6_morgan_capture as legacy
from scripts import v6_persian_pool as persian
from scripts.v6_cache import cached, digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed

PLAN = data.PLAN.with_name("language_depth_plan.json")
STAMP = "2778c7efd7e5093bd0516075cb731e07a6a154b8388f03fbd93aae1f39480919"
SPEC = json.loads(PLAN.read_bytes())
CORPORA = tuple(SPEC["data"]["corpora"])
TEACHER = "emotion2vec_base"
TAPS = tuple(SPEC["features"]["taps"])
STEP = SPEC["features"]["windows"]
SPLIT = {
    "old": {
        k: n for k, n in legacy.views.PLAN["widths"].items() if k != "continued_delta"
    },
    "deep": {("pair" if k > 16 else "wf") + str(k): 2048 for k in TAPS},
    "teacher": {"teacher": 1536},
}
ROOT = data.ROOT.parent / "language_depth"
INVENTORY = PLAN.with_name("language_depth_inputs.json")
SEAL = PLAN.with_name("language_depth_features.json")
CHECK = PLAN.with_name("language_depth_parity.json")


def guard():
    if sha(PLAN) != STAMP or any(sha(Path(p)) != v for p, v in SPEC["pins"].items()):
        raise ValueError("Stale language depth contract")
    return {"plan": STAMP, "capture": sha(Path("scripts/v6_language_depth.py"))}


def whole(waves):
    if not waves or any(
        x.ndim != 1 or x.dtype != np.float32 or not np.isfinite(x).all() for x in waves
    ):
        raise ValueError("Invalid mono PCM")
    n = gated.audio.valid_ticks(np.array([len(x) // 1280 for x in waves], np.int64))
    if n.max() > SPEC["features"]["max_ticks"]:
        raise ValueError("Unregistered recording length")
    return [x[: t * 1280] for x, t in zip(waves, n, strict=True)], n


def material(name):
    rows = data.read(name)
    official = committed(PLAN.with_name("multilingual_ids.json"))[name]
    if data.audit(name) != official:
        raise ValueError("Cohort, order or folds changed")
    inputs = language.audio(name, rows)
    waves, ticks = whole(inputs)
    native = language.verify(name, TEACHER)
    src = committed(PLAN.with_name("multilingual_expanded.json"))["corpora"][name]
    source = src["speaker"]["models"][TEACHER]["source"]
    if source["features"] != digest(native) or source["order"] != data.identity(rows):
        raise ValueError("Historical teacher drift")
    with np.load(native, allow_pickle=False) as bank:
        sizes = bank["lengths"]
        frames = bank["states"]
        if (
            not np.array_equal(sizes, [1 + (len(x) - 400) // 320 for x in inputs])
            or frames.shape != (int(sizes.sum()), 768)
            or frames.dtype != np.float16
        ):
            raise ValueError("Teacher frame count drift")
        teacher = pool(frames, sizes)
    keys = [hashlib.sha256(x).hexdigest() for x in waves]
    report = {
        "clips": len(rows),
        "order": data.identity(rows),
        "per_class": official["per_class"],
        "speakers": official["speakers"],
        "single_emotion_clips": official["single_emotion_clips"],
        "pcm": data.identity([hashlib.sha256(x).hexdigest() for x in inputs]),
        "prefixes": data.identity(keys),
        "ticks": [int(ticks.min()), int(ticks.max()), int(ticks.sum())],
        "dropped_samples": int(sum(map(len, inputs)) - ticks.sum() * 1280),
        "duplicates": len(keys) - len(set(keys)),
        "speaker_leaks": [x["shared"] for x in official["speaker"]],
        "clip_leaks": [x["shared"] for x in official["clip"]],
        "teacher": source["features"],
        "teacher_frames": int(sizes.sum()),
    }
    return report, waves, ticks, keys, teacher


def inventory():
    stamp = guard()
    seen = set()
    reports = {}
    for name in CORPORA:
        reports[name], _, _, keys, _ = material(name)
        if (
            seen.intersection(keys)
            or reports[name]["duplicates"]
            or any(reports[name]["speaker_leaks"])
        ):
            raise ValueError("Duplicated utterances or shared evaluation speakers")
        seen.update(keys)
    return {"sources": stamp, "cohorts": reports, "held_model_predictions": False}


def deep_outputs(model, frames, ticks):
    initial = model.shape
    if initial.taps != (8, 16, 20, 24):
        raise ValueError("Unexpected context")
    parts = gated.audio.sequences(frames, ticks)
    result = {
        k: np.empty((len(ticks), width), np.float32)
        for k, width in SPLIT["deep"].items()
    }
    try:
        model.shape = replace(initial, taps=TAPS)
        for ids in gated.batches(ticks):
            x = pad_sequence(
                [torch.from_numpy(parts[i]).float() for i in ids], batch_first=True
            )
            n = gated.audio.valid_ticks(ticks[ids]) * 4
            length = torch.from_numpy(n)
            mask = torch.arange(x.shape[1])[None] < length[:, None]
            for tag, state in zip(result, model(x, length), strict=True):
                if state.shape != (*x.shape[:2], 1024) or state.dtype != torch.float32:
                    raise ValueError("Invalid tap geometry")
                if tag.startswith("pair"):
                    state = direction(state)
                result[tag][ids] = pool(state[mask].numpy(), n)
    finally:
        model.shape = initial
    return result


def infer(kind, model, waves, ticks, teacher):
    if kind == "teacher":
        return {"teacher": teacher}
    if kind == "old":
        features = legacy.front_end(waves, ticks, model)
        return {k: features[k] for k in SPLIT[kind]}
    raw = gated.audio.convolve(waves, ticks, model.stem, "cpu", 6)
    return deep_outputs(model.context.trunk, raw, ticks)


def stream(speech, wave):
    state = tail = None
    sequences = []
    for tick in torch.from_numpy(wave).reshape(-1, 1280):
        frames, tail = speech.stem.features(tick[None], tail)
        outputs, state = speech.context.step(frames, state)
        sequences.append(outputs)
    return [
        pool(torch.cat(row, 1)[0].numpy(), np.array([len(wave) // 320]))[0]
        for row in zip(*sequences, strict=True)
    ]


def block(path, meta, make, replay):
    marker = path.with_suffix(".json")
    if any(p.is_symlink() for p in (path, marker)):
        raise ValueError("Unexpected redirect")
    if not path.exists() and not marker.exists() and not replay and make is not None:
        save(path, meta, make())
    if not cached(path, meta):
        raise ValueError("Incomplete or stale block")
    with np.load(path, allow_pickle=False) as values:
        actual = {k: values[k] for k in values.files}
    if replay:
        expected = make()
        if actual.keys() != expected.keys() or any(
            actual[k].dtype != x.dtype or not np.array_equal(actual[k], x)
            for k, x in expected.items()
        ):
            raise ValueError("Language embedding replay drift")
    return actual


def inputs():
    prior = committed(INVENTORY)
    if guard() != prior["sources"] or set(prior["cohorts"]) != set(CORPORA):
        raise ValueError("Unbound language cohort")
    return prior["cohorts"]


def path_for(kind, name, index):
    return ROOT / kind / name / f"{index:03d}.npz"


def validate(values, kind, n):
    if set(values) != set(SPLIT[kind]):
        raise ValueError("Wrong language views")
    for key, x in values.items():
        if (
            x.shape != (n, SPLIT[kind][key])
            or x.dtype != np.float32
            or not np.isfinite(x).all()
            or np.any(x[:, x.shape[1] // 2 :] < 0)
        ):
            raise ValueError("Invalid language moments")


def slices(n):
    return [slice(i, min(n, i + STEP)) for i in range(0, n, STEP)]


def metadata(key, kind, name, i):
    return {"inventory": key, "kind": kind, "name": name, "block": i}


@torch.inference_mode()
def capture(kind, seconds, replay=False):
    start = time.monotonic()
    cohorts = inputs()
    key = digest(INVENTORY)
    locked = committed(SEAL) if replay else None
    model = None
    reports = {}
    for name, cohort in cohorts.items():
        report, waves, ticks, _, teacher = material(name)
        if report != cohort:
            raise ValueError("Audio input drift")
        segments = slices(len(waves))
        repeat = {0, len(segments) // 2, len(segments) - 1}
        extrema = {int(ticks.argmin()), int(ticks.argmax())}
        evidence = {}
        done = 0
        for i, s in enumerate(segments):
            compare = replay and (
                i in repeat
                or (kind == "deep" and any(s.start <= j < s.stop for j in extrema))
            )
            if replay and not compare:
                continue
            if time.monotonic() - start >= seconds:
                return {"phase": "pause", "corpus": name, "complete_blocks": done}
            path = path_for(kind, name, i)
            if compare and locked["corpora"][name][kind][i] != digest(path):
                raise ValueError("Replaced features")
            if (compare or not path.exists()) and model is None and kind != "teacher":
                model = persian.network("old") if kind == "old" else live.waveform()

            def generate(s=s, waves=waves, ticks=ticks, teacher=teacher, model=model):
                result = infer(kind, model, waves[s], ticks[s], teacher[s])
                validate(result, kind, s.stop - s.start)
                return result

            values = block(path, metadata(key, kind, name, i), generate, compare)
            validate(values, kind, s.stop - s.start)
            if compare and kind == "deep":
                for j in sorted(extrema):
                    if s.start <= j < s.stop:
                        fresh = stream(model, waves[j])
                        gaps = {
                            k: float(np.abs(x - values[k][j - s.start]).max())
                            for k, x in zip(
                                ("wf8", "wf16", "pair24"), fresh, strict=True
                            )
                        }
                        if not all(
                            x <= SPEC["features"]["max_abs_stream_delta"]
                            for x in gaps.values()
                        ):
                            raise ValueError(f"Speech parity drift {gaps}")
                        evidence[str(ticks[j])] = gaps
            done += 1
            print(kind, name, i, round(time.monotonic() - start, 2), flush=True)
        reports[name] = {"checked": done, "streamed": evidence}
    if replay:
        receipt = {"seal": digest(SEAL), "kind": kind, "corpora": reports}
        write_once(verification(kind), receipt)
    return reports


def verification(kind):
    return CHECK.with_name(f"{CHECK.stem}_{kind}.json")


def read_cohort(name, n, key):
    data_by_name = {}
    files = {}
    for kind, channels in SPLIT.items():
        files[kind] = []
        blocks = []
        for i, s in enumerate(slices(n)):
            path = path_for(kind, name, i)
            values = block(path, metadata(key, kind, name, i), None, False)
            validate(values, kind, s.stop - s.start)
            files[kind].append(digest(path))
            blocks.append(values)
        data_by_name.update(
            {k: np.concatenate([row[k] for row in blocks]) for k in channels}
        )
    return data_by_name, files


def seal():
    cohorts = inputs()
    key = digest(INVENTORY)
    report = {"inventory": key, "corpora": {}, "trained_classifiers": False}
    for name, cohort in cohorts.items():
        _, report["corpora"][name] = read_cohort(name, cohort["clips"], key)
    return report


def verified(name):
    cohorts = inputs()
    lock = committed(SEAL)
    key = digest(INVENTORY)
    if lock["inventory"] != key:
        raise ValueError("Input pin changed")
    for kind in SPLIT:
        proof = committed(verification(kind))
        if (
            proof["kind"] != kind
            or proof["seal"] != digest(SEAL)
            or proof["corpora"][name]["checked"] < 3
            or (kind == "deep" and len(proof["corpora"][name]["streamed"]) != 2)
        ):
            raise ValueError("Missing parity evidence")
    views, files = read_cohort(name, cohorts[name]["clips"], key)
    if files != lock["corpora"][name]:
        raise ValueError("Embeddings changed after replay")
    return views


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("inventory", "capture", "seal", "verify"))
    parser.add_argument("--kind", choices=tuple(SPLIT))
    parser.add_argument(
        "--seconds", type=int, default=780, choices=range(1, 901), metavar="1..900"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage in ("capture", "verify"):
        if not args.kind:
            parser.error("--kind is required")
        print(json.dumps(capture(args.kind, args.seconds, args.stage == "verify")))
    else:
        path, report = (
            (INVENTORY, inventory()) if args.stage == "inventory" else (SEAL, seal())
        )
        write_once(path, report)
        print(path, digest(path))


if __name__ == "__main__":
    main()
