import json
import re
import wave
from collections import Counter
from pathlib import Path

import numpy as np

from inkling_duplex.reasoning_audition import GOAL_COLUMNS
from scripts import reasoning_gain as previous
from scripts import reasoning_gain_data as pools
from scripts import reasoning_gain_store as store
from scripts.reasoning_audition_design import (
    HELD_LINES,
    TRAIN_LINES,
    WORDS,
    crema_grid,
    inventory,
    rav_grid,
)
from scripts.reasoning_gain_store import check, committed, digest, read, sha

FIELDS = ("id", "speaker", "text", "corpus", "n_ticks", "fold", "path", "sentence_code")
SCALAR = re.compile(
    rb'"(' + b"|".join(field.encode() for field in FIELDS) + rb')"\s*:\s*("(?:[^"\\]|\\.)*"|-?[0-9]+)(?=\s*[,}])'
)
ROW = re.compile(rb"\{[^{}]*\}")
AUDIENCE = re.compile(rb'"soft_target"\s*:\s*(\[[^]]*\])')
RAV = (8, 11, 12, 18, 22)


def project_fields(raw):
    fields = SCALAR.findall(raw)
    check(len(fields) == len(FIELDS), "Missing or repeated metadata field")
    record = {k.decode("ascii"): json.loads(v) for k, v in fields}
    check(
        set(record) == set(FIELDS)
        and all(type(v) is (int if k in ("fold", "n_ticks") else str) for k, v in record.items())
        and record["fold"] in range(-1, 5) and 1 <= record["n_ticks"] <= 64,
        "Invalid projected metadata",
    )
    return record


def train_audience(record, raw):
    check(
        record["fold"] in (0, 1, 2, 3) and record["corpus"] == "cremad"
        and record["sentence_code"] in TRAIN_LINES and record["id"].endswith("_XX")
        and project_fields(raw) == record, "Forbidden vote row",
    )
    values = AUDIENCE.findall(raw)
    check(len(values) == 1, "Training votes missing")
    mass = np.asarray(json.loads(values[0]), np.float64)
    check(
        mass.shape == (8,) and (mass >= 0).all() and abs(mass.sum() - 1) <= 1e-6
        and np.all(mass[6:] == 0), "Invalid voice-only training fraction",
    )
    return mass[:6]


def projection(raw, *, parse_votes=True):
    records, votes, owners, identifiers = [], {}, {}, set()
    end = 0
    for match in ROW.finditer(raw):
        check(raw[end:match.start()].strip() == (b"," if records else b"["), "Non-flat metadata format")
        end = match.end()
        row = project_fields(match[0])
        speaker, fold, name, line = (row[k] for k in ("speaker", "fold", "id", "sentence_code"))
        check(owners.setdefault(speaker, fold) == fold and name not in identifiers, "Split or clip collision")
        check(
            row["corpus"] in ("cremad", "ravdess") and speaker.startswith(row["corpus"] + "_")
            and name.startswith(speaker + "_") and name == row["corpus"] + "_" + Path(row["path"]).stem,
            "Source identity mismatch",
        )
        if row["corpus"] == "cremad" and line in TRAIN_LINES + HELD_LINES[:2]:
            check(
                re.fullmatch(re.escape(speaker + "_" + line) + r"_(ANG|DIS|FEA|HAP|NEU|SAD)_XX", name)
                and row["text"] == WORDS[line] + ".", "Unexpected CREMA-D recording",
            )
            if parse_votes and fold in (0, 1, 2, 3) and line in TRAIN_LINES:
                votes[name] = train_audience(row, match[0])
        identifiers.add(name)
        records.append(row)
    check(end and raw[end:].strip() == b"]", "Unparsed metadata")
    return records, owners, votes


def rav_indices(records):
    from scripts import v6_perceived_strength_data as data
    from scripts import v6_perceived_strength_replay as replay
    from scripts import v6_rav_ratings_data as rav

    names, indices = replay._transfer(records)
    by_path = {row["path"]: i for i, row in enumerate(records) if row["corpus"] == "ravdess"}
    second = rav.unique(
        (rav.filename(row), by_path[row["file"]]) for row in json.loads(read(data.verified(rav.MANIFEST)))
    )
    check(
        len(names) == len(indices) == len(set(indices)) == 1440
        and tuple(names) == data.official_names() and second == dict(zip(names, indices, strict=True)),
        "RAVDESS independent source order",
    )
    selected = {}
    for name in data.official_names(RAV):
        index = second[name]
        row = records[index]
        line = "R" + str(int(name.split("-")[4]) - 1)
        check(
            row["fold"] == -1 and row["speaker"] == "ravdess_a" + name[-6:-4]
            and row["sentence_code"] == line and row["text"] == WORDS[line] + ".",
            "RAVDESS identity or actor mismatch",
        )
        selected[name] = index
    return selected


def empty_training_signal(row, root=Path("data/delivery/audio")):
    path = Path(row["path"])
    check(
        row["corpus"] == "cremad" and row["fold"] in range(4) and row["sentence_code"] in TRAIN_LINES
        and path.parent.absolute() == root.absolute() and path.resolve() == path.absolute()
        and path.is_file() and path.suffix == ".wav" and 0 < path.stat().st_size <= 4_000_000,
        "Unexpected training recording",
    )
    with wave.open(str(path), "rb") as stream:
        count = stream.getnframes()
        check(
            stream.getframerate() == 16000 and stream.getnchannels() == 1
            and stream.getsampwidth() == 2 and 0 < count <= 2_000_000, "Invalid training PCM",
        )
        raw = stream.readframes(count)
    check(len(raw) == 2 * count, "Truncated training recording")
    if raw.strip(b"\x00"):
        return False
    check(row["fold"] == 0 and count == 41108, "Unexpected silent take")
    return True


def without_silence(grid, by_name, original, records):
    excluded = {records[i]["id"] for i in original["indices"] if empty_training_signal(records[i])}
    check(len(excluded) == 1, "Silent training count changed")
    active = inventory(grid, {k: v for k, v in by_name.items() if k not in excluded}, True)
    check(
        set(active["actors"]) == set(original["actors"])
        and len(active["names"]) == len(original["names"]) - 1
        and len(active["pairs"]) == len(original["pairs"]) - 5,
        "Silent recording changed a different group",
    )
    return active


def population(records, owners):
    check(
        Counter(r["corpus"] for r in records) == {"cremad": 7442, "ravdess": 1440}
        and len(owners) == 115, "P94 source population",
    )
    actors = sorted(a for a, f in owners.items() if a.startswith("cremad_") and 0 <= f < 4)
    held = sorted(a for a, f in owners.items() if a.startswith("cremad_") and f == -1)
    check(len(actors) == 59 and len(held) == 18 and set(held).isdisjoint(actors), "Speaker quotas")
    by_name = {r["id"]: i for i, r in enumerate(records) if r["corpus"] == "cremad"}
    grid = list(crema_grid(actors, TRAIN_LINES))
    train = without_silence(grid, by_name, inventory(grid, by_name, True), records)
    crema = list(crema_grid(held, HELD_LINES[:2]))
    rav = list(rav_grid(RAV))
    names = rav_indices(records)
    check(tuple(n for row in rav for n in row[2:]) == tuple(names), "Twin-take order")
    evaluation = inventory(crema + rav, by_name | names, False)
    training = [records[i] for i in train["indices"]]
    testing = [records[i] for i in evaluation["indices"]]
    for field in ("id", "speaker", "path", "text", "sentence_code"):
        check({r[field] for r in training}.isdisjoint(r[field] for r in testing), "Cohort overlap")
    check(
        len(training) <= 1416 and 0 < len(train["pairs"]) <= 3540 and set(train["actors"]) == set(actors)
        and len(crema) == 540 and len(rav) == 150 and len(evaluation["pairs"]) == 690
        and sum(r["corpus"] == "ravdess" for r in testing) == 300 and len(testing) <= 516
        and np.all(evaluation["pairs"][540:] >= 0) and len(set(evaluation["actors"])) == 23,
        "P94 quota failure",
    )
    return train, evaluation


def recording(row):
    import soundfile as sf
    import soxr

    path = Path(row["path"])
    root = Path("data/delivery/audio" if row["corpus"] == "cremad" else "out/real/ravdess/audio")
    check(
        path.parent.absolute() == root.absolute() and path.resolve() == path.absolute()
        and path.suffix == ".wav" and path.is_file() and 0 < path.stat().st_size <= 4_000_000,
        "Unexpected local audio path",
    )
    pcm, rate = sf.read(path, dtype="float32", always_2d=True)
    check(
        rate in (16000, 48000) and pcm.shape[1] in (1, 2)
        and np.isfinite(pcm).all() and np.any(pcm), "Invalid recording",
    )
    wave = pcm.mean(1)
    if rate != 16000:
        wave = soxr.resample(wave, rate, 16000).astype(np.float32)
    n = row["n_ticks"]
    check(n == min(64, len(wave) // 1280), "Inconsistent complete tick count")
    active = wave[:1280 * n]
    check(np.isfinite(active).all() and np.any(active), "Missing active speech")
    return sha((active + np.float32(0)).tobytes()), len(wave) - len(active)


def waveform_checks(records, indices, guard):
    from scripts import v6_perceived_strength_data as data
    from scripts.v6_perceived_strength_features import contour

    unique, sequences, features, tails = set(), set(), [], []
    for index, frames in zip(indices, data.active_rows(records, indices), strict=True):
        guard()
        row = records[index]
        active, tail = recording(row)
        key = sha((frames + np.float16(0)).tobytes())
        check(active not in unique and key not in sequences, "Repeated complete PCM or acoustic sequence")
        unique.add(active)
        sequences.add(key)
        tails.append(tail)
        value, accepted = contour(frames, 1280 * row["n_ticks"])
        check(accepted and value.shape == (20,) and np.isfinite(value).all(), "Missing P51 descriptor")
        features.append(value)
    return np.stack(features), {
        "unique_active_pcm": len(unique), "unique_active_frames": len(sequences),
        "discarded_samples": sum(tails), "clocks_capped": sum(t >= 1280 for t in tails),
        "partial_tail_clips": sum(t % 1280 != 0 for t in tails),
    }


def source_header():
    from scripts import v6_strength_transfer_cache as cache

    path = cache.PLAN.with_name("wf_readout_predictions.json")
    pins = cache.registration()["pins"]
    raw = committed(path)
    check(pins[str(path)] == sha(raw), "Acoustic source ledger changed")
    decoder = json.JSONDecoder()
    text = raw.decode("utf-8")
    result = {}
    for field in ("sources", "trajectory", "fit"):
        hits = list(re.finditer(r'(?m)^  "' + field + r'":\s*', text))
        check(len(hits) == 1, "Noncanonical acoustic header")
        result[field] = decoder.raw_decode(text, hits[0].end())[0]
    check(result["fit"] == pins[str(path.with_name("wf_readout_fit.json"))], "Different frozen head")
    return result


def acoustic(records, train, held, guard):
    import torch

    torch.set_num_threads(1)
    from scripts import v6_strength_transfer_cache as cache
    from scripts import v6_tone_memory_data as split
    from scripts import v6_tone_memory_inputs as memory

    fit = cache._ledger("wf_readout_fit")
    plan = pools.receipt("wf_readout_plan")
    check(
        fit["models"]["gated"]["selected"] == 0 and plan["selection"]["exponents"][0] == 0
        and plan["selection"]["names"][2] == "empty" and tuple(plan["views"]["gated"]) == memory.NAMES == pools.VIEWS,
        "Gated listener selection",
    )
    basis = [
        memory._basis(memory.POOL / "pca" / f"{k}.npz", fit["metadata"]["projection"][k], width)
        for k, width in zip(pools.VIEWS, memory.WIDTHS, strict=True)
    ]
    header = source_header()
    partitions = split.partition(records)
    partitions["ravdess"] = [records[i] for i in cache.source_order(records, "ravdess")]
    ids = train["indices"] + held["indices"]
    check(len(set(ids)) == len(ids), "Repeated bank selection")
    views = np.full((len(ids), 5, 192), np.nan, np.float32)
    for name, rows in partitions.items():
        if name == "development":
            source = cache._ledger("wf_readout_inputs")
            ticks = cache._training_ticks(rows, [r["id"] for r in rows])
            check(np.array_equal(ticks, [r["n_ticks"] for r in rows]), "Training bank clock")
        else:
            source = header["sources"][name]
            cache._trajectory(rows, header["trajectory"][name])
        offsets = {row["id"]: i for i, row in enumerate(rows)}
        chosen = [i for i, j in enumerate(ids) if records[j]["id"] in offsets]
        local = [offsets[records[ids[i]]["id"]] for i in chosen]
        check(chosen and np.isnan(views[chosen]).all(), "Repeated or missing bank")
        check(all((i < len(train["indices"])) == (name == "development") for i in chosen), "Bank split leakage")
        views[chosen] = pools._features(source, name, rows, local, basis, guard)
    x = views.reshape(len(ids), 960)
    fingerprints = pools.verify_vectors(x)
    scores, error = pools._logits(views, fit, guard)
    return x, scores.mean(0), fingerprints, {"head_max_abs": error, "unique_vectors": len(fingerprints)}


def prior():
    manifest = sha(committed(store.receipt("sources")))
    check(sha(committed(store.receipt("plan"))) == previous.PLAN_SHA, "Changed gain contract")
    receipts, values = {}, {}
    runtime = native = None
    for stage in ("train", "pilot", "slopes", "fit"):
        engine = "mlx" if stage in ("pilot", "slopes") else "cpu"
        raw = committed(store.receipt(stage))
        proof = json.loads(raw)
        runtime = runtime or proof["runtime"]
        scope = digest({
            "manifest": manifest, "runtime": runtime, "stage": stage, "previous": receipts, "engine": engine,
        })
        check(
            proof["study"] == "P86" and proof["stage"] == stage and proof["scope"] == scope
            and proof["manifest"] == manifest and proof["previous"] == receipts and proof["engine"] == engine
            and proof["runtime"] == runtime and proof["passed"] is True, "P86 fit lineage",
        )
        if engine == "mlx":
            native = native or proof["native"]
            check(native and proof["native"] == native, "P86 decoder drift")
        if stage in ("train", "fit"):
            job = store.Journal(store.ROOT / "journal" / stage, scope, 1)
            check(job.summary() == proof["journal"] and job.state == "complete" and not job.pending, "P86 cache drift")
            values[stage] = job.read(0)["value"]
        receipts[stage] = sha(raw)
    train = values["train"]
    check(
        len(train["cells"]) == 34 and len(train["identities"]["audio_path"]) == 647
        and len(train["vectors"]) == 647,
        "Incomplete prior request or recording identities",
    )
    return {
        "state": values["fit"]["state"], "native": native,
        "speakers": train["identities"]["speaker"], "paths": train["identities"]["audio_path"],
        "requests": sorted({digest(c["prompt"]) for c in train["cells"]}),
        "prefixes": sorted({digest(c["prompt"][:24]) for c in train["cells"]}),
        "vectors": train["vectors"],
    }


def project(guard):
    from scripts import v6_perceived_strength_data as data

    raw = read(data.verified(data.META))
    records, owners, _ = projection(raw, parse_votes=False)
    train, held = population(records, owners)
    eligible = set(train["indices"])
    votes = {
        records[i]["id"]: train_audience(records[i], match[0])
        for i, match in enumerate(ROW.finditer(raw)) if i in eligible
    }
    check(set(votes) == set(train["names"]), "Train-only vote alignment")
    ids = train["indices"] + held["indices"]
    n = len(train["indices"])
    features, quality = waveform_checks(records, ids, guard)
    x, y, fingerprints, match = acoustic(records, train, held, guard)
    ticks = np.array([records[i]["n_ticks"] for i in ids], np.int32)
    old = prior()
    overlaps = {
        "speakers": len({digest(k) for k in held["actors"]}.intersection(old["speakers"])),
        "recordings": len({digest(records[i]["path"]) for i in held["indices"]}.intersection(old["paths"])),
        "vectors": len(set(fingerprints[n:]).intersection(old["vectors"])),
    }
    gate = not any(overlaps.values())
    audience = np.stack([votes[k] for k in train["names"]])
    fit = {
        "x": x[:n], "y": y[:n], "ticks": ticks[:n], "prosody": features[:n],
        "votes": audience[:, GOAL_COLUMNS], "pairs": train["pairs"], "line": train["line"],
        "shuffle": train["shuffle"], "gain": old["state"] if gate else None,
    }
    blind = {"x": x[n:], "y": y[n:], "ticks": ticks[n:], "prosody": features[n:]}
    index = {"pairs": held["pairs"], "line": held["line"]}
    custody = {"names": held["names"], "actors": held["actors"], "train_names": train["names"], "train_mass": audience}
    return {
        "training": fit, "acoustic": blind, "index": index, "custody": custody,
        "prior": {k: old[k] for k in ("requests", "prefixes", "native")},
    }, quality | match | {
        "excluded_silent_training": 1, "omitted_training_pairs": 5,
        "train_clips": n, "train_pairs": len(train["pairs"]), "train_actors": 59,
        "held_clips": len(held["indices"]), "held_pairs": len(held["pairs"]), "held_actors": 23,
        "available_pairs": int((held["pairs"].min(1) >= 0).sum()),
        "previous_fit_overlap": overlaps, "previous_speaker_gate": gate,
        "decision_quota": len(held["pairs"]) * 16, "total_ticks": int(ticks.sum()),
    }
