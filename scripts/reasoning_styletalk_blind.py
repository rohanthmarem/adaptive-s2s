from __future__ import annotations

import hashlib
import os
import re
import stat
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

from scripts.reasoning_direct_store import ROOT, digest, file_hash, parse, read, require, save
from scripts.reasoning_styletalk import SOURCE, canonical, read_pinned
from scripts.reasoning_styletalk_cache import pool, verify as cache_config
from scripts.reasoning_styletalk_fit_recovery import PLAN, WORK, verified as recovery
from scripts.reasoning_styletalk_pilot import distribution
from scripts.v6_style_handoff import geometry

FIT = PLAN.with_name("fit.json")
FIT_SHA256 = "bf1b8c2fcaec9a22b1ba9d866ef1207910381ec348be3ddcdd782071d18f6d63"
RECOVERY_LOCK = "c3c66bb3cb4194cc0ad75777db29c41dba78e80097fb4f3124dd262dbe66db77"
PREDICTOR = "872d57366aef8a7ece6e48baa3607511eeb878afca4a6b8860f6518ccd8155ae"
OPAQUE = re.compile(r"[0-9a-f]{64}")
BLIND = SOURCE / "blind_release/blind"
OUTPUT = ROOT / "out/reasoning/styletalk/blind_capture"
CUSTODY = ROOT / "experiments/encoder_v6/style_custody.json"
CUSTODY_PIN = "f38f7a4b167f4ae56c8f3c0383ce42a3f1cb2c1604b9a4e3dfce8deffa33156f"
LIMITS = {"1": 120, "2": 324, "3": 18}


def valid_key(value):
    return isinstance(value, str) and OPAQUE.fullmatch(value) is not None


def wording(text):
    return isinstance(text, str) and bool(text) and "\0" not in text and text == canonical(text)


def validate_expected(expected):
    require(type(expected) is dict and set(expected) == {"roster", "manifest", "queries", "ticks", "kept"},
            "release_fields")
    require(valid_key(expected["roster"]) and valid_key(expected["manifest"]), "release_pins")
    counts = expected["kept"]
    require(type(counts) is dict and counts.keys() == LIMITS.keys(), "arities")
    require(all(type(counts[k]) is int and 0 <= counts[k] <= n for k, n in LIMITS.items()), "invalid_counts")
    n = sum(int(k) * count for k, count in counts.items())
    require(type(expected["queries"]) is int and n == expected["queries"] and n > 0, "query_count")
    require(type(expected["ticks"]) is int and n <= expected["ticks"] <= n * (2**22 // 1280), "tick_count")


def packet(roster, manifest, expected):
    from scripts.reasoning_styletalk_fit import Challenge, by_group, query_order, text_hash
    from scripts.reasoning_styletalk_model import Words

    validate_expected(expected)
    require(type(roster) is list and type(manifest) is dict and
            len(roster) == len(manifest) == expected["queries"], "packet_count")
    require(digest(roster) == expected["roster"] and digest(manifest) == expected["manifest"], "packet_digest")
    require(all(valid_key(k) and geometry(v) and v["frames"] >= 1280 for k, v in manifest.items()), "pcm_metadata")
    require(sum(v["frames"] // 1280 for v in manifest.values()) == expected["ticks"], "compact_ticks")
    require(len({v["sha256"] for v in manifest.values()}) == len(roster), "duplicate_pcm")
    requests = []
    for entry in roster:
        require(type(entry) is dict and set(entry) == {"key", "group", "history", "current", "options"},
                "query_fields")
        key, group = entry["key"], entry["group"]
        require(valid_key(key) and key in manifest and valid_key(group) and group not in manifest, "opaque_ids")
        options = entry["options"]
        require(type(options) is list and 1 <= len(options) <= 3 and
                all(wording(x) for x in (entry["history"], entry["current"], *options)), "text")
        require(options == sorted(options, key=text_hash) and len(set(options)) == len(options), "option_order")
        requests.append(Challenge(key, group, Words(entry["history"], entry["current"]), tuple(options)))
    require(len({x.key for x in requests}) == len(requests) and requests == sorted(requests, key=query_order),
            "query_order")
    groups = by_group(requests)
    sizes = Counter(str(len(group)) for group in groups.values())
    require(all(sizes[k] == n for k, n in expected["kept"].items()), "missing_group")
    for group in groups.values():
        require(all(len(x.options) == len(group) and x.options == group[0].options for x in group), "incomplete_group")
    return requests


def directory(path, expected):
    require(path.resolve() == path and path.is_dir(), "directory")
    require({p.name for p in path.iterdir()} == expected, "unexpected_members")


def regular(path):
    require(path.resolve() == path, "link")
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, "file_type")
    return info.st_size


def read_packet(path, expected):
    validate_expected(expected)
    directory(path, {"roster.json", "manifest.json", "current"})
    values = {}
    for name in ("roster", "manifest"):
        file = path / (name + ".json")
        require(regular(file) <= 8 * 2**20, "input_size")
        values[name] = parse(read_pinned(file, 8 * 2**20, expected[name]))
    requests = packet(values["roster"], values["manifest"], expected)
    current = path / "current"
    directory(current, {item.key + ".pcm" for item in requests})
    for key, meta in values["manifest"].items():
        require(regular(current / (key + ".pcm")) == meta["frames"] * 2, "pcm_size")
    return requests, values["manifest"]


def decode(path, key, meta):
    import numpy as np

    require(valid_key(key) and geometry(meta) and meta["frames"] >= 1280, "geometry")
    pcm = path / "current" / (key + ".pcm")
    size = 2 * meta["frames"]
    require(regular(pcm) == size, "pcm_size")
    data = read_pinned(pcm, size, meta["sha256"])
    require(any(data), "silent_pcm")
    end = meta["frames"] // 1280 * 1280
    return np.frombuffer(data, "<i2", count=end).astype(np.float32) / 32768.0


def compact(firm, wave):
    import numpy as np

    require(wave.ndim == 1 and len(wave) > 0 and len(wave) % 1280 == 0, "incomplete_turn")
    raw = firm.basis([wave])
    n, frames = raw["length"], raw["frames"]
    require(n.tolist() == [len(wave) // 1280] and frames.shape == (4 * n[0], 42), "frame_count")
    require(np.isfinite(frames).all(), "invalid_frame")
    controls = firm.baselines(raw, [wave])
    return frames, {
        "timing": n,
        "pitch_level_clock": controls["pitch_level_clock"][0],
        "explicit_contour": controls["contour"][0],
        "causal42": pool(frames, n * 4)[0],
        "static32": frames[:, :32].mean(0),
    }


def encode_turn(states, encode, frames, width):
    import numpy as np

    require(frames.ndim == 2 and frames.shape[1] == 42 and len(frames) % 4 == 0 and len(frames), "compact_frames")
    lengths = np.asarray([len(frames)], dtype=np.int64)
    bank = states.local_states(encode, frames, lengths)
    hidden = bank["states"]
    require(np.array_equal(bank["lengths"], lengths // 4) and hidden.shape == (len(frames) // 4, width),
            "state_count")
    require(hidden.dtype == np.float16 and np.isfinite(hidden).all(), "state_dtype")
    return pool(hidden, bank["lengths"])[0]


def release():
    record = parse(read_pinned(CUSTODY, 2**20, CUSTODY_PIN))
    request = record["blind"]
    validate_expected(request)
    require(record["guards"]["release"]["ok"] and record["guards"]["check"]["ok"], "custody")
    require(record["result"]["fit"]["predictor"] == PREDICTOR, "custody_predictor")
    report = record["result"]["release"]
    require(all(request[k] == report[k] for k in ("manifest", "roster", "ticks", "queries")), "custody_pins")
    require(report["coverage"]["2"]["effective"] >= 307, "dyad_floor")
    require(all(report["coverage"][k]["kept"] == n for k, n in request["kept"].items()), "custody_counts")
    return request


def training():
    from scripts.reasoning_styletalk_fit import software
    from scripts.reasoning_styletalk_model import Predictor

    config, _ = recovery(RECOVERY_LOCK)
    receipt = parse(read_pinned(FIT, 2**20, FIT_SHA256))
    folder = ROOT / receipt["attempt"]
    require(folder.resolve() == folder and folder.parent == WORK, "fit_attempt")
    for name in ("guard.json", "training.json", "predictor.json", "convergence.json", "checks.json",
                 "oof_lock.json", "comparison.json"):
        path = folder / name
        require(regular(path) > 0 and file_hash(path) == receipt["artifacts"][name], "attempt_digest")
    guard = read(folder / "guard.json")
    trained = read(folder / "training.json")
    require(trained == receipt["training"], "aggregate_mismatch")
    seal = read(folder / "predictor.json")
    require(guard["ok"] and guard == receipt["guard"] and guard["pin"] == RECOVERY_LOCK, "training_guard")
    require(guard["predictor"] == PREDICTOR == digest(seal) and trained["final"] == seal, "predictor")
    require(trained["training_only"] and not trained["held_access"] and seal["registration"] == file_hash(PLAN),
            "provenance")
    require(seal["primary"] == "small_soft" and seal["selected"] == "causal42_soft", "selected")
    proof = trained["solver_proof"]
    require(proof["all_successful"] and proof["total"] == 180 and proof["sha256"] == guard["convergence"],
            "convergence")
    require(guard["training"] == digest(trained) and read(folder / "checks.json")["passed"] == 21, "proof")
    require(trained["freeze"] == guard["freeze"] == receipt["recovery"]["lock_commit"] and
            trained["lock"] == RECOVERY_LOCK, "training_commit")
    require(trained["oof"]["software"] == software(), "versions")
    cache = cache_config(config["inherits"]["cache_plan"])
    require(file_hash(PLAN.with_name("cache.json")) == config["inherits"]["cache_receipt"], "cache_provenance")
    predictor = Predictor.load(folder / "final", seal["pins"])
    require(predictor.fingerprint() == seal["proof"]["model"], "weights")
    return predictor, cache["models"], config["model"]["features"]


def summarize_times(values):
    return {k: distribution(v) for k, v in values.items()}


def extract(blind, requests, manifest, specs, widths):
    import numpy as np
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sys.path.insert(0, str(ROOT / "src"))
    from scripts import v6_firm_features as firm
    from scripts import v6_language_features as states

    def elapsed(start):
        return (time.perf_counter() - start) * 1000

    bank = {}
    timings = {k: [] for k in ("input_ms", "frontend_controls_ms")}
    samples = 0
    static = {}
    inputs = []
    compact_sha = hashlib.sha256()
    warm = (.07 * np.sin(np.arange(12800) * .083)).astype(np.float32)
    warm_frames, _ = compact(firm, warm)
    for item in requests:
        start = time.perf_counter()
        meta = manifest[item.key]
        wave = decode(blind, item.key, meta)
        samples += meta["frames"] % 1280
        timings["input_ms"].append(elapsed(start))
        start = time.perf_counter()
        frames, bank[item.key] = compact(firm, wave)
        timings["frontend_controls_ms"].append(elapsed(start))
        compact_sha.update(frames.tobytes())
        inputs.append(frames)
    for name in ("small", "wide"):
        spec = specs[name]
        arm = spec["release"]
        path = states.checkpoint(arm)
        require(file_hash(path) == spec["sha256"], "checkpoint")
        started = time.perf_counter()
        encode = states.model_fn(arm)
        loaded = elapsed(started)
        totals, ratios, full = [], [], []
        with torch.inference_mode():
            encode_turn(states, encode, warm_frames, spec["width"])
            for item, frames, front in zip(requests, inputs, timings["frontend_controls_ms"], strict=True):
                start = time.perf_counter()
                bank[item.key][name] = encode_turn(states, encode, frames, spec["width"])
                measured = elapsed(start)
                totals.append(measured)
                ratios.append(measured / (len(frames) // 4))
                full.append(front + measured)
        del encode
        require(file_hash(path) == spec["sha256"], "checkpoint_changed")
        static[name] = dict(load_ms=loaded, sha256=spec["sha256"], width=spec["width"])
        timings[name + "_pool_ms"] = totals
        timings[name + "_pool_ms_per_tick"] = ratios
        timings[name + "_frontend_plus_pool_ms"] = full
    for row in bank.values():
        require(row.keys() == widths.keys(), "feature_set")
        for name, width in widths.items():
            require(row[name].shape == (width,) and np.isfinite(row[name]).all(), "feature_geometry")
    stats = dict(models=static, milliseconds=summarize_times(timings), discarded_tail_samples=samples,
                 feature_bytes=sum(v.nbytes for row in bank.values() for v in row.values()),
                 compact_sha256=compact_sha.hexdigest(), torch=str(torch.__version__),
                 timing="single-turn encoder plus pool, per-tick ratios, one synthetic warmup, no live latency")
    return bank, stats


def validate_distributions(record, arity):
    import numpy as np
    from scripts.reasoning_styletalk_model import AXES, BLOCKS, ROTATED

    require(set(record["audio"]) == {*BLOCKS, ROTATED} and len(record["replies"]) == arity, "posterior_count")
    for vectors in (record["prior"], *record["audio"].values(), *record["replies"]):
        for values, axis in zip(vectors, AXES, strict=True):
            x = np.asarray(values)
            require(x.shape == (len(axis),) and (x > 0).all() and abs(x.sum() - 1) <= 1e-10, "posterior")


def validate_output(requests, records):
    from scripts.reasoning_styletalk_fit import by_group, circular, text_hash, validate_choices
    from scripts.reasoning_styletalk_model import winner

    require(len(records) == len(requests), "row_count")
    fields = {"query", "candidates", "prior", "audio", "replies", "orders"}
    arms, presentations = None, 0
    siblings = {}
    for group in by_group(requests).values():
        for i, item in enumerate(group):
            siblings[item.key] = (group[0].key, group[(i + 1) % len(group)].key)
    for request, record, donor in zip(requests, records, circular(requests), strict=True):
        require(fields <= record.keys(), "prediction_fields")
        keys = [text_hash(text) for text in request.options]
        require(record["query"] == request.key and record["candidates"] == keys, "row_order")
        orders = {1: 0, 2: 2, 3: 6}[len(keys)]
        require(record["orders"] == orders, "orders")
        presentations += orders
        validate_distributions(record, len(keys))
        if not orders:
            require(set(record) == fields, "singleton_prediction")
            continue
        require(set(record) == fields | {"scores", "picks", "rotation"}, "output_fields")
        require(record["picks"].keys() == record["scores"].keys(), "prediction_arms")
        if arms is None:
            arms = set(record["scores"])
        require(arms == record["scores"].keys() and len(arms) == 116, "mixed_arms")
        require(tuple(record["rotation"]) == (*siblings[request.key], requests[donor].key), "rotation")
        if len(keys) == 2:
            validate_choices(record, keys)
        for name, values in record["scores"].items():
            require(len(values) == len(keys), "score_count")
            best = winner(values)
            require(record["picks"][name] == (keys[best] if best is not None else None), "mapped_pick")
    require(arms and "small_soft" in arms and "causal42_soft" in arms, "incomplete_predictions")
    counts = Counter(len(x.options) for x in requests)
    return dict(orders=presentations, arms=sorted(arms), queries=len(requests),
                ranked_queries=counts[2] + counts[3], option_scores=counts[2] * 2 + counts[3] * 3,
                coverage_only=counts[1], primary_orders=counts[2] * 2, triple_orders=counts[3] * 6)


def publish(output, records, result):
    from scripts.reasoning_styletalk_fit import write_rows

    require(not output.exists() and not output.is_symlink(), "occupied")
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    require(output.parent.resolve() == output.parent, "output_parent")
    with tempfile.TemporaryDirectory(dir=output.parent) as name:
        stage = Path(name)
        path = stage / "predictions.jsonl"
        fingerprint = write_rows(path, records)
        with path.open("rb") as stream:
            for line, record in zip(stream, records, strict=True):
                expected = record | {"rotation": list(record["rotation"])} if "rotation" in record else record
                require(parse(line) == expected, "round_trip")
        require(file_hash(path) == fingerprint, "changed_predictions")
        summary = result | dict(predictions=fingerprint)
        save(stage / "summary.json", summary)
        require(read(stage / "summary.json") == summary, "summary")
        require(not output.exists() and not output.is_symlink(), "occupied")
        os.rename(stage, output)
    return summary


def run_blind(blind: Path, output: Path, expected: dict):
    from scripts.reasoning_styletalk_fit import predict

    started = time.perf_counter()
    validate_expected(expected)
    require(expected == release(), "release_changed")
    require(Path.cwd() == ROOT and blind == BLIND and blind.resolve() == BLIND, "blind_root")
    require(output.resolve() == output and output.is_relative_to(OUTPUT) and
            not output.exists() and not output.is_symlink(), "fresh_output")
    model, specs, widths = training()
    requests, manifest = read_packet(blind, expected)
    signals, costs = extract(blind, requests, manifest, specs, widths)
    prediction = time.perf_counter()
    records = predict(model, requests, signals)
    costs["predict_ms"] = (time.perf_counter() - prediction) * 1000
    result = validate_output(requests, records)
    require(read_packet(blind, expected) == (requests, manifest) and release() == expected, "changed_inputs")
    for key, meta in manifest.items():
        require(file_hash(blind / "current" / (key + ".pcm")) == meta["sha256"], "changed_audio")
    costs["total_before_write_ms"] = (time.perf_counter() - started) * 1000
    result.update(input=expected, timing=costs, predictor=PREDICTOR, custody=CUSTODY_PIN,
                  training_receipt=FIT_SHA256, primary="small_soft", selected="causal42_soft",
                  scorer=file_hash(Path(__file__)), graded=False)
    return publish(output, records, result)
