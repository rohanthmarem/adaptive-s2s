from __future__ import annotations

import math
from pathlib import Path
from statistics import median
from time import perf_counter

from scripts.adept_contrast import profiles
from scripts.adept_inventory import EXP, SOURCE, WORK, normalize
from scripts.adept_stage import locked
from scripts.reasoning_direct_store import ROOT, digest, file_hash, read, require, save, sha, timestamp

BASE = WORK / "transfer"
BLIND = WORK / "blind"
PIN = "95f47a7fdc49ed6f6fa56f948d3d33e375df4c8c0e836356706b32814a9efde0"
CONFIG = locked(PIN)
DATA = read(EXP / "inventory.json")["result"]
SPEC = CONFIG["stage_b"]["transfer"]
GAMMA = ROOT / "out/encoder_v6/gamma232"
HEAD = ROOT / "out/encoder_v6/libri_prom/profiles/gamma232"
CLOCK = ROOT / "out/encoder_v6/alignment/fit_gamma232/ami.npz"


def panel():
    require(file_hash(SOURCE) == DATA["archive"], "archive_changed")
    require(not any(p.is_symlink() for p in BLIND.iterdir()), "blind_link")
    require(digest({p.name: file_hash(p) for p in BLIND.iterdir()}) == DATA["blind"], "blind_hash")
    rows = read(BLIND / "manifest.json")
    keys = [r["key"] for r in rows]
    require(keys == sorted(set(keys)) and len(keys) == 34, "key_set")
    return rows


def mono(row):
    import numpy as np
    import soxr

    raw = (BLIND / (row["key"] + ".pcm")).read_bytes()
    require(sha(b"adept-v1-blind\x00" + raw) == row["key"], "pcm_identity")
    require((row["codec"], row["channels"], row["bits"], row["rate"]) == (1, 1, 16, 44100), "pcm_format")
    require(len(raw) == row["frames"] * 2, "frames")
    x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768.
    y = soxr.resample(x, 44100, 16000).astype("<f4")
    require(abs(len(y) - len(x) * 160 / 441) <= 1 and np.isfinite(y).all() and y.any(), "resample")
    return y, sha(y.tobytes())


def inputs():
    rows = panel()
    path = ROOT / "out/encoder_v6/alignment/clips.json"
    require(file_hash(path) == CONFIG["prior_sha256"]["alignment"], "clock_drift")
    clock = {r["pcm"] for r in read(path)["rows"]}
    bank = {r["key"]: mono(r) for r in rows}
    hashes = {item[1] for item in bank.values()}
    require(len(hashes) == len(rows) and not hashes & clock, "mono_overlap")
    return rows, bank


def run_replay(name, rows, call, start):
    cold = perf_counter() - start
    times, records = [], {}
    for r in rows + rows[:4]:
        t = perf_counter()
        answer = call(r)
        seconds = perf_counter() - t
        key = r["key"]
        if key in records:
            require(records[key] == answer, "repeat_failed")
        else:
            records[key] = answer
            times.append(seconds)
    save(BASE / (name + ".json"), records)
    save(BASE / (name + "_time.json"), {
        "cold_s": cold, "elapsed_s": perf_counter() - start, "repeats": 4, "count": len(times),
        "median_s": median(times), "p95_s": sorted(times)[math.ceil(.95 * len(times)) - 1],
        "utc": timestamp(), "digest": digest(records),
    })
    return records


def hear():
    start = perf_counter()
    rows, bank = inputs()
    from faster_whisper import WhisperModel
    from inkling_duplex.speech import WhisperWordRecognizer, recognize_speech

    path = Path.home() / ".cache/huggingface/hub/models--Systran--faster-whisper-base.en/snapshots"
    path = path / SPEC["asr"]["revision"]
    for name, stamp in SPEC["asr_files_sha256"].items():
        require(file_hash(path / name) == stamp, "asr_drift")
    model = WhisperWordRecognizer("base.en", align_ctc=False)
    model.asr._model = WhisperModel(str(path), device="cpu", compute_type="int8", cpu_threads=1,
                                    num_workers=1, local_files_only=True)

    def one(r):
        y, key = bank[r["key"]]
        text = normalize(recognize_speech(model, y, numeric_spacing=False).text)
        return {"words": text.split(), "mono": key}

    run_replay("heard", rows, one, start)


def observed(head, hidden, words, spans):
    rows = [dict(text=w, start=a, end=b) for w, (a, b) in zip(words, spans, strict=True)]
    head.attach({"audio_ms": len(hidden) * 80, "delay_ms": 160, "words": rows}, hidden)
    return tuple(row.get("focus_id") for row in rows)


def encode():
    start = perf_counter()
    rows, bank = inputs()
    for name, stamp in SPEC["assets_sha256"].items():
        require(file_hash(ROOT / name) == stamp, "asset_drift")
    import numpy as np
    import torch
    from adaptive_s2s.affect_runtime import AffectRuntime
    from adaptive_s2s.causal_prosody import extract_causal_frames
    from adaptive_s2s.tick_alignment import TickAlignment
    from adaptive_s2s.word_focus import FEATURES, WordFocus, encoder_digest

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = AffectRuntime.load(GAMMA).model.eval()
    clock = TickAlignment.load(CLOCK, encoder_digest(GAMMA))
    heads = [WordFocus.load(HEAD / (s + ".npz"), GAMMA) for s in ("focus", "timing")]
    require(not heads[1].weights[FEATURES:].any() and all(h.lag == 2 for h in heads), "timing_control")
    heard = read(BASE / "heard.json")
    require(set(heard) == set(bank) and digest(heard) == read(BASE / "heard_time.json")["digest"], "asr_keys")

    @torch.inference_mode()
    def one(row):
        y, key = bank[row["key"]]
        actual = heard[row["key"]]
        require(key == actual["mono"], "different_audio")
        n = len(y) // 1280
        x = extract_causal_frames(y)[0][:4 * n]
        h = model.encode(torch.from_numpy(x).float()[None])[0][0].cpu().numpy()
        require(len(h) == n and np.isfinite(h).all(), "hidden")
        result = {}
        seconds = len(y) / 16000
        for condition in ("primary", "equal", "heard"):
            words = actual["words"] if condition == "heard" else row["text"].split()
            views = {}
            if 1 < len(words) <= 128:
                if condition == "equal":
                    grid = np.linspace(0., seconds, len(words) + 1).tolist()
                    spans = list(zip(grid, grid[1:]))
                else:
                    spans = clock.align(h, words, seconds)
                if spans:
                    views = profiles(words, spans, x, *(observed(head, h, words, spans) for head in heads))
            result[condition] = {"words": words, "views": views}
        return {"mono": key, "ticks": n, "conditions": result}

    records = run_replay("features", rows, one, start)
    out = {"design": PIN, "blind": DATA["blind"], "ticks": sum(x["ticks"] for x in records.values()),
           "mono_unique": len(bank), "audio_s": DATA["audio_seconds"], "clock_overlap": 0,
           "timing": {s: read(BASE / (s + "_time.json")) for s in ("features", "heard")}}
    out["conditions"] = {
        c: {"vectors": digest({k: r["conditions"][c] for k, r in records.items()}),
            "aligned": sum(bool(r["conditions"][c]["views"]) for r in records.values())}
        for c in ("primary", "equal", "heard")
    }
    save(EXP / "vectors.json", out)


def vectors():
    out = read(EXP / "vectors.json")
    records = read(BASE / "features.json")
    require(digest(records) == out["timing"]["features"]["digest"] and out["design"] == PIN, "feature_pin")
    require(set(records) == {r["key"] for r in panel()}, "keys")
    return records
