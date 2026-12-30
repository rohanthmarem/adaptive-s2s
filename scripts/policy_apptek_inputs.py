from __future__ import annotations

import io
import re
import wave
import zipfile
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from scripts import maptask_source as hcrc
from scripts import policy_apptek_data as data
from scripts import policy_apptek_net as net
from scripts import policy_spokenwoz as files
from scripts.policy_apptek_data import HELD, ROLES, SIDES, SUPPORT, TRAIN, canonical, digest, key, require


TRAIN_ROOT = Path("out/maptask/source")
SOURCE_PLAN = hcrc.PLAN
TRAIN_FILES = 64
TRAIN_SPEAKERS = 32


def training_names():
    return tuple(hcrc.dialogues("train"))


def training_frames(name, physical, declared):
    if name == "q6ec2":
        require((physical, declared) == (1921013, 16333713), "changed_truncation")
    else:
        require(physical == declared and physical > 0, "unexpected_truncation")
    return physical


def actors(z, names):
    mapping = {}
    for call in hcrc.xml(z, "corpus-resources/maptask-corpus.xml"):
        d = call.attrib["id"]
        if d not in names:
            continue
        require(d not in mapping and int(call.attrib["quad"]) == int(d[1]), "hcrc_call")
        mapping[d] = {}
        for person in call:
            alias = re.fullmatch(r"maptask-participants\.xml#id\(([^)]+)\)", person.attrib["href"])
            role = person.attrib["role"]
            require(alias and role not in mapping[d], "hcrc_person")
            mapping[d][role] = hcrc.name(alias[1])
        require(set(mapping[d]) == {"g", "f"} and len(set(mapping[d].values())) == 2, "hcrc_roles")
    require(set(mapping) == set(names) and len({s for c in mapping.values() for s in c.values()}) == TRAIN_SPEAKERS,
            "hcrc_panel")
    return mapping


def training(check, emit=None):
    names = training_names()
    raw = files.checked(TRAIN_ROOT / "train.json", TRAIN["index_sha256"], 65536)
    manifest = files.json_object(raw)
    require(len(manifest) == TRAIN_FILES and set(manifest) == set(names)
            and sum(v["bytes"] for v in manifest.values()) == TRAIN["signal_bytes"], "hcrc_train")
    files.checked(TRAIN_ROOT / "audio_license.html", SOURCE_PLAN["signals"]["license_sha256"], 100000)
    archive = files.checked(TRAIN_ROOT / hcrc.ARCHIVE.name, TRAIN["annotation_sha256"],
                            SOURCE_PLAN["annotations"]["bytes"])
    status, labels, training_rows = Counter(), Counter(), []
    minimum_db, minimum_agreement = [], []
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        people = actors(z, names)
        for name in names:
            check(True)
            spec = manifest[name]
            path = TRAIN_ROOT / "dialogues" / (name + ".mix.wav")
            require(files.local(path).is_file() and path.stat().st_size == spec["bytes"]
                    and hcrc.checksum(path) == spec["sha256"], "hcrc_wave")
            available = hcrc.inspect(path)
            require(available == spec["frames"], "hcrc_frames")
            moves, intervals = hcrc.dialogue(z, name)
            with wave.open(str(path), "rb") as w:
                training_frames(name, available, w.getnframes())
                ch = hcrc.assignment(w, intervals, available)
                slots = {r: info["channel"] for r, info in ch.items()}
                require(slots == {"g": 0, "f": 1}, "hcrc_channel_change")
                minimum_db.extend(abs(v["median_db"]) for v in ch.values())
                minimum_agreement.extend(v["agreement"] for v in ch.values())
                segments = []
                for move in moves:
                    if move.start >= available:
                        status["outside_source"] += 1
                        continue
                    if move.start < 0 or move.end <= move.start:
                        status["bad_boundary"] += 1
                        continue
                    text = "" if hcrc.exclusion(move) == "bad_time_or_unit" else data.words(" ".join(move.words))
                    segments.append(data.Segment(move.role, move.start, min(available, move.end), text))
                call = data.Call(name, "hcrc", 20000, available, people[name], slots, data.ordered(segments))
                candidates, counts = data.offers(call)
                status.update(counts)
                keep = []
                for item in candidates:
                    action = data.outcome(call, item)
                    labels[action] += 1
                    if action not in ("tie", "censored"):
                        keep.append(item)
                        training_rows.append((item, int(action == "agent")))
                if emit is not None:
                    import numpy as np

                    w.rewind()
                    raw_signal = w.readframes(available)
                    require(len(raw_signal) == available * 4, "short_training_audio")
                    track = np.frombuffer(raw_signal, dtype="<i2").reshape(-1, 2)
                    emit(call, keep, {role: track[:, slot] for role, slot in slots.items()})
                    del track, raw_signal
            require(hcrc.checksum(path) == spec["sha256"], "changed_training_wave")
    minimum = TRAIN["minimum"]
    samples = [asdict(q) for q, _ in training_rows]
    counts = {"rows": len(samples), "calls": len({q.issue for q, _ in training_rows}),
              "speakers": len({q.caller for q, _ in training_rows}),
              "per_class": min(labels["agent"], labels["self"] + labels["quiet"])}
    require(all(counts[k] >= v for k, v in minimum.items()), "hcrc_support")
    return {"source_files": len(names), "source_bytes": TRAIN["signal_bytes"], "minimum_db": min(minimum_db),
            "minimum_agreement": min(minimum_agreement), "coverage": counts, "funnel": dict(status),
            "training_actions": dict(labels), "examples_sha256": key(samples),
            "truth_sha256": key([v for _, v in training_rows])}, [v for _, v in training_rows]


def read_asset(root, name, catalog, receipt):
    expected = catalog[name]
    require(expected["name"] == name, "asset_identity")
    raw = files.checked(net.local_file(root, name), receipt[name], expected["bytes"])
    net.verify(expected, raw)
    return raw


def census(root, catalog, receipt, check):
    all_calls, people, genders = [], set(), {}
    for accent in HELD["accents"]:
        check()
        rows = []
        for kind in net.KINDS:
            name = f"{kind}/{accent}/metadata.jsonl"
            payload = read_asset(root, name, catalog, receipt)
            lines = [files.json_object(x) for x in payload.splitlines()]
            rows.append(lines)
        for row in rows[0]:
            person, gender = data.identifier(row["speaker_id"]), data.identifier(row["gender"])
            require(genders.setdefault(person, gender) == gender, "gender_conflict")
            people.add(person)
        all_calls.extend(data.calls(accent, *rows))
    check(True)
    names = {c.path(r) for c in all_calls for r in ROLES}
    require(len(all_calls) == HELD["calls"] and len(people) == HELD["speakers"]
            and len(names) == HELD["channels"] and names == {k for k in catalog if k.endswith(".wav")}
            and sum(len(c.segments) for c in all_calls) == HELD["segments"], "release_counts")
    selected = data.choose(all_calls)
    signal_plan = {c.path(role): catalog[c.path(role)] for c in selected for role in ROLES}
    offers, count = [], Counter()
    for call in selected:
        events, summary = data.offers(call)
        count.update(summary)
        offers.extend(events)
    dyads = set(c.dyad for c in selected)
    pairs = data.match(offers)
    support = {"scored": len(offers), "dyads": len({x.dyad for x in offers}), "pairs": len(pairs),
               "discordant_dyads": len({offers[i].dyad for i, _ in pairs})}
    blocked = ["potential_" + k for k, n in support.items() if n < SUPPORT[k]]
    if not blocked:
        data.permutation(offers)
    return {
        "bound_calls": len(all_calls), "bound_people": len(people), "selected_calls": len(selected),
        "selected_dyads": len(dyads), "selected_people": len({p for c in selected for p in c.people.values()}),
        "selected_channel_bytes": sum(v["bytes"] for v in signal_plan.values()),
        "selection_sha256": key(signal_plan), "offered": len(offers), "funnel": dict(count),
        "potential_pairs": len(pairs), "potential_dyads": support["dyads"],
        "potential_pair_dyads": support["discordant_dyads"],
        "examples_sha256": key([asdict(q) for q in offers]), "pairs_sha256": key(pairs),
        "blocked": blocked,
    }, selected, signal_plan


def read_pcm(blob, expected_frames):
    import numpy as np

    try:
        with wave.open(io.BytesIO(blob), "rb") as w:
            n = w.getnframes()
            require((w.getsampwidth(), w.getnchannels(), w.getframerate(), w.getcomptype()) == (2, 1, 16000, "NONE")
                    and n > 0 and abs(n - expected_frames) <= 320, "wave_shape")
            raw = w.readframes(n)
            require(len(raw) == 2 * n, "short_channel")
    except (wave.Error, EOFError) as exc:
        raise ValueError("invalid_channel") from exc
    return np.frombuffer(raw, dtype="<i2")


def audit(segments, tracks, rate):
    import numpy as np

    require(set(tracks) == set(ROLES) and rate == 16000
            and len(tracks["agent"]) == len(tracks["customer"]), "unaligned_split_audio")
    length = len(tracks["agent"])
    counts, db, agreement = [], [], []
    half = rate * 30 // 1000
    for role in ROLES:
        other, = (r for r in ROLES if r != role)
        ratios = []
        for s in segments:
            if s.role != role or not s.text or (s.end - s.start) * 1000 < rate * 70:
                continue
            center = (s.start + s.end) // 2
            a, b = center - half, center + half
            if a < 0 or b > length or any(t.role == other and t.start < b and t.end > a for t in segments):
                continue
            x, y = (tracks[r][a:b].astype(np.float64) for r in (role, other))
            ratios.append(10 * np.log10((1 + x @ x) / (1 + y @ y)))
        require(len(ratios) >= 10, "insufficient_audible_windows")
        counts.append(len(ratios))
        db.append(float(np.median(ratios)))
        agreement.append(sum(bool(v > 0) for v in ratios) / len(ratios))
    require(min(db) >= 3 and min(agreement) >= 0.70, "declared_channel_not_audible")
    return {"windows_min": min(counts), "advantage_min_db": min(db), "agreement_min": min(agreement)}


def clip(signal, start, end, rate):
    import numpy as np

    require(0 <= start < end <= len(signal) and rate in {16000, 20000}, "invalid_crop")
    raw = signal[max(start, end - rate * 128 // 100):end]
    if rate == 20000:
        from scipy.signal import resample_poly

        raw = np.rint(resample_poly(raw.astype(np.float64), 4, 5)).clip(-32768, 32767).astype("<i2")
    require(0 < len(raw) <= 20480 and raw.dtype == np.dtype("<i2") and np.any(raw), "inaudible_anchor")
    return raw.tobytes()


def channel(pcm):
    import numpy as np

    x = np.frombuffer(pcm, dtype="<i2").astype(np.float64) / 32768
    rms = np.sqrt(np.mean(x * x))
    peak = np.max(abs(x))
    return [float(v) for v in (rms, peak / rms, np.mean(abs(np.diff(x))), np.mean(x == 0),
            np.mean((x[:-1] < 0) != (x[1:] < 0)), np.mean(abs(x) >= .999),
            np.std(abs(x)), np.sqrt(np.mean(x[-1600:] ** 2)) / rms)]


def materialize(work, catalog, signals, selected, hcrc_result, panel, check, verify=False):
    from scripts import policy_hvb_views as views

    queries, controls, hashes = ({s: [] for s in SIDES} for _ in range(3))
    blocks, counters, pending = [], Counter(), []

    def flush(side):
        if pending:
            blocks.append(views.write_block(work, side, counters[side], pending, verify))
            counters[side] += 1
            pending.clear()

    def emit(call, items, tracks):
        side = "fit" if call.rate == 20000 else "held"
        for item in items:
            check()
            require(item.end + call.rate // 5 <= len(tracks[item.role]), "cut_after_source")
            raw = clip(tracks[item.role], item.start, item.end, call.rate)
            require((len(raw) + 2559) // 2560 == item.ticks, "clock_alignment")
            queries[side].append(asdict(item))
            controls[side].append(channel(raw))
            hashes[side].append(digest(raw))
            pending.append(raw)
            if len(pending) == views.CHUNK:
                flush(side)

    report, truth = training(check, emit)
    flush("fit")
    require(report == hcrc_result and key(queries["fit"]) == report["examples_sha256"], "training_changed")
    statistics = []
    for call in selected:
        tracks = {r: read_pcm(read_asset(work, call.path(r), catalog, signals), call.frames) for r in ROLES}
        statistics.append(audit(call.segments, tracks, call.rate))
        emit(call, data.offers(call)[0], tracks)
        del tracks
    flush("held")
    require(key(queries["held"]) == panel["examples_sha256"], "changed_held_anchors")
    require(not set(hashes["fit"]).intersection(hashes["held"]), "cross_corpus_pcm")
    texts = {s: {q["current"] for q in queries[s]} for s in SIDES}
    payload = {"queries": queries, "blocks": blocks, "truth": truth, "channel": controls}
    raw = canonical(payload)
    require(len(raw) <= 64 << 20, "oversized_model_input")
    views.seal(work / "inputs.json", raw, verify)
    return {
        "inputs_sha256": digest(raw), "blocks": len(blocks), "rows": {s: len(queries[s]) for s in SIDES},
        "channel_audit": {k: min(x[k] for x in statistics) for k in statistics[0]},
        "suffix_sha256": key(hashes), "replicates": {s: len(x) - len(set(x)) for s, x in hashes.items()},
        "shared_lexical_forms": len(texts["fit"] & texts["held"]),
        "held_rows_with_fit_words": sum(q["current"] in texts["fit"] for q in queries["held"]),
    }


def examples(payload, side):
    return [data.Example(**dict(q, history=tuple(tuple(v) for v in q["history"])))
            for q in payload["queries"][side]]
