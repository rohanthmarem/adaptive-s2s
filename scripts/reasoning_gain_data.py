import hashlib
import json
import re
from collections import defaultdict
from functools import partial
from itertools import combinations
from numbers import Integral
from pathlib import Path
from time import perf_counter

import numpy as np

from inkling_duplex.tone_router import route_tone
from scripts.reasoning_gain_store import ROOT, check, digest, encode, read, save, sha


PAD = 248044
STOP = 248046
BANNED = frozenset((PAD, 248070, 248076, 248071))
RECORDS = Path("experiments/encoder_v6")
VIEWS = ("small", "wide_delta", "wf4", "wf8", "wf16")
PANELS = ("aeq", "crema")
CAPS = {"aeq": 192, "crema": 40}
DELIVERY = ("neutral", "amused", "anger")


def receipt(name):
    return json.loads(read(RECORDS / f"{name}.json"))


def disjoint(a, b):
    check(not set(a).intersection(b), "Overlapping source identities")


def verify_vectors(x):
    check(
        isinstance(x, np.ndarray) and x.dtype == np.float32 and x.shape == (len(x), 960)
        and len(x) and not np.ma.isMaskedArray(x) and np.isfinite(x).all(), "Invalid acoustic vector",
    )
    hashes = [sha((row + np.float32(0)).tobytes()) for row in x]
    check(len(set(hashes)) == len(x), "Repeated acoustic vector")
    return hashes


def unpad(row, *, target=False):
    check(
        len(row) and all(isinstance(i, Integral) and not isinstance(i, bool) and 0 <= i < 248320 for i in row),
        "Invalid language IDs",
    )
    tokens = list(map(int, row))
    while tokens and tokens[-1] == PAD:
        tokens.pop()
    check(tokens and not BANNED.intersection(tokens), "Invalid right padding or marker")
    if target:
        check(len(tokens) > 1 and tokens[-1] == STOP and max(tokens[:-1]) < PAD, "Target stop or content")
    else:
        check(len(tokens) <= 224, "Oversized prompt")
    return tokens


def matching_rows(rows, paths, ticks):
    index = {r["id"]: i for i, r in enumerate(rows)}
    check(len(index) == len(rows) and len(set(paths)) == len(paths) == len(ticks), "Repeated take")
    result = []
    for name, clock in zip(paths, ticks, strict=True):
        key = "cremad_" + Path(name).stem
        check(key in index, "Missing full take key")
        i = index[key]
        check(rows[i]["path"] == name and rows[i]["n_ticks"] == clock, "Take provenance or tick mismatch")
        result.append(i)
    return result


def opaque_pairs(dataset, pairs):
    items = []
    for a, b in pairs:
        check(a != b, "Degenerate pair")
        pid = digest(["P86/pair", dataset, *sorted((int(a), int(b)))])
        takes = sorted([int(a), int(b)], key=lambda i: digest([pid, i]))
        items.append({"id": pid, "takes": takes})
    check(len({r["id"] for r in items}) == len(items), "Repeated pair")
    return sorted(items, key=lambda r: r["id"])


def ordered_options(options, target):
    options = [list(seq) for seq in options]
    check(
        len({tuple(seq) for seq in options}) == len(options) and len(set(target)) == len(target) == 2
        and all(0 <= i < len(options) for i in target), "Ambiguous reference mapping",
    )
    ordered = sorted(options, key=lambda seq: digest(["P86/option", seq]))
    return ordered, [ordered.index(options[i]) for i in target]


def _features(source, name, rows, chosen, basis, guard):
    from scripts import v6_tone_memory_inputs as memory

    wf = source["parts"]["wf"]
    original = source["original"]["inputs"]
    check(
        wf["inputs"]["split"] == original["domain"] == name and wf["inputs"]["branch"] == "wf"
        and wf["inputs"]["reference"] == original and wf["rows"] == source["rows"] >= len(rows)
        and (name == "development" or source["rows"] == len(rows)) and memory.STEP == 64,
        "Bank provenance",
    )
    small = memory.ROOT / "listener_reference" / name / "guided_medium232.npz"
    wide = memory.ROOT / "innovation/listener" / name / "wide_delta.npz"
    dest = np.full((len(chosen), 5, 192), np.nan, np.float32)
    blocks = defaultdict(list)
    for j, index in enumerate(chosen):
        offset, pos = divmod(index, memory.STEP)
        blocks[offset * memory.STEP].append((j, pos))
    with (
        memory._anchor(small, original["anchored"], source["rows"], 640) as anchor,
        memory._anchor(wide, original["second"]["wide_delta"], source["rows"], 1280) as branch,
    ):
        for offset, picks in sorted(blocks.items()):
            guard()
            subset = rows[offset:offset + memory.STEP]
            n = len(subset)
            x = anchor(offset, n)
            joined = branch(offset, n).reshape(n, 2, 2, 320)
            check(np.array_equal(joined[:, :, 0].reshape(n, 640), x), "Inconsistent wide anchor")
            path = memory.POOL / name / "wf" / f"{offset:05d}.npz"
            taps = memory._moment_block(path, wf, subset, offset)
            pieces = (x, joined[:, :, 1].reshape(n, 640), *taps)
            out, local = np.array(picks).T
            for k, (values, width, pca) in enumerate(zip(pieces, memory.WIDTHS, basis, strict=True)):
                check(
                    values.shape == (n, width) and values.dtype == np.float32
                    and np.isfinite(values).all(), "Bank projection input",
                )
                dest[out, k] = memory._project(pca, values[local])
    verify_vectors(dest.reshape(len(dest), 960))
    return dest


def _logits(views, fit, guard):
    from scripts import v6_gated_stream as gated
    from scripts import v6_tone_memory_inputs as memory

    reader = gated.reader("gated")
    check(reader.keys == VIEWS and reader.power == 0, "Gated listener configuration")
    score = []
    for record in fit["models"]["gated"]["cases"][0]:
        guard()
        path = memory.POOL / "heads" / f"gated.0.{record['seed']}.npz"
        with np.load(memory._verified(path, record["file"]), allow_pickle=False) as z:
            state = dict(z)
        temperature = record["inverse_temperature"]
        check(0.25 <= temperature <= 3 and float(state["inverse_temperature"]) == temperature, "Calibration")
        score.append(memory._empty_logits(state, views) * np.float32(temperature))
    original = np.stack(score)
    active = np.empty((3, len(views), 8), dtype=np.float32)
    for i, x in enumerate(views):
        if not i % 32:
            guard()
        active[:, i] = reader.score(x.reshape(960), np.zeros(960, np.float32)).numpy()
    error = _logit_check(active, original)
    return active, error


def _logit_check(actual, expected):
    check(
        actual.shape == expected.shape and actual.shape[0] == 3 and actual.shape[-1] == 8
        and actual.dtype == expected.dtype == np.float32 and np.isfinite(actual).all()
        and np.isfinite(expected).all(), "Gated score dimensions",
    )
    error = float(np.max(np.abs(actual - expected)))
    a, b = actual.mean(0), expected.mean(0)
    check(
        error <= 5e-5 and np.array_equal(route_tone(a).codes, route_tone(b).codes)
        and np.array_equal(a.argmax(1), b.argmax(1)), "Changed empty-history score or route",
    )
    return error


def _bank(split, clips, ticks, guard):
    from scripts import v6_reply_corpus as corpus
    from scripts import v6_tone_memory_inputs as memory

    name = "development" if split == "train" else "cremad"
    fit = receipt("wf_readout_fit")
    plan = receipt("wf_readout_plan")
    check(
        fit["models"]["gated"]["selected"] == 0 and plan["selection"]["exponents"][0] == 0
        and plan["selection"]["names"][2] == "empty" and tuple(plan["views"]["gated"]) == memory.NAMES == VIEWS,
        "Changed selection or projection axes",
    )
    prediction = {} if split == "train" else receipt("wf_readout_predictions")
    rows = memory._ordered(name, prediction)
    selected = matching_rows(rows, [row["audio_path"] for row in clips], ticks)
    for clip, j in zip(clips, selected, strict=True):
        corpus.verify_fold(clip, rows[j])
        check(clip["script_id"] == "cremad_" + rows[j]["sentence_code"], "Script mismatch")
    source = receipt("wf_readout_inputs") if split == "train" else prediction["sources"][name]
    basis = [
        memory._basis(memory.POOL / "pca" / f"{k}.npz", fit["metadata"]["projection"][k], width)
        for k, width in zip(VIEWS, memory.WIDTHS, strict=True)
    ]
    views = _features(source, name, rows, selected, basis, guard)
    scores, err = _logits(views, fit, guard)
    proof = {"numpy_max_abs": err}
    if split != "train":
        info = prediction["arrays"]["gated"]["cremad"]
        path = memory.POOL / "prediction/gated.cremad.npz"
        with np.load(memory._verified(path, info["sha"]), allow_pickle=False) as archive:
            z = archive["logits"]
        check(
            list(z.shape) == info["shape"] and np.array_equal(z[:, 2], np.broadcast_to(z[:, 2, :1], z[:, 2].shape)),
            "Changed empty-history archive",
        )
        proof["frozen_max_abs"] = _logit_check(scores, z[:, 2, 0][:, selected])
    return views.reshape(len(views), 960), scores.mean(0), proof


def _crema(split, guard):
    from scripts import v6_reply_corpus as corpus
    from scripts import v6_reply_data as data

    check(split in ("train", "test"), "Unknown split")
    inputs = corpus.read("inputs")
    spec = inputs["inputs"][split]
    matcher = re.compile(rb'"split"\s*:\s*"' + split.encode() + rb'"')
    with corpus.SOURCE.open("rb") as f:
        rows = corpus.public_rows(line for line in f if matcher.search(line))
    check(all(r["split"] == split for r in rows), "Crossed split")
    panel = corpus.form_panel(rows)
    check(
        corpus.describe(panel) == corpus.PLAN["cohort"][split] and corpus.fingerprint(panel) == spec["order"]
        and sha(read(corpus.META)) == inputs["folds"] and inputs["stops"] == [STOP, PAD],
        "Changed CREMA inventory",
    )
    lang = spec["data"]["language"]
    path = corpus.ROOT / "inputs" / lang["file"]
    check(path.name == f"{split}_language.npz" and sha(read(path)) == lang["sha"], "CREMA language lock")
    clips = panel["clips"]
    with np.load(path, allow_pickle=False) as z:
        check(len(z.files) == len(lang["shape"]) and {k: list(z[k].shape) for k in z.files} == lang["shape"], "Token axes")
        prompts = [unpad(row) for row in z["text"]]
        if split == "train":
            check(np.array_equal(z["pairs"], panel["pairs"]), "Training pair alignment")
            targets = [unpad(row, target=True) for row in z["target"]]
        else:
            targets = [[unpad(option, target=True) for option in row] for row in z["candidates"]]
    hashes, steps = [], []
    for clip in clips:
        guard()
        pcm = data.load_clip(Path(clip["audio_path"]))
        steps.append(len(pcm) // 1280)
        hashes.append(sha(pcm.tobytes()))
    check(
        len(set(hashes)) == len(clips) and corpus.fingerprint(hashes) == spec["pcm_order"]
        and sum(steps) == spec["total_ticks"], "CREMA clock or recording change",
    )
    x, y, proof = _bank(split, clips, steps, guard)
    return panel, prompts, targets, {
        "x": x, "y": y, "ticks": np.asarray(steps, np.int64), "pcm": hashes, "vectors": verify_vectors(x),
        "pairs": np.asarray(panel["pairs"], np.int64), "checks": proof,
    }


def train(guard):
    panel, prompts, targets, data = _crema("train", guard)
    cells = [{"prompt": a, "target": b} for a, b in zip(prompts, targets, strict=True)]
    unique = {digest(v): v for v in cells}
    keys = sorted(unique)
    assignment = np.array([keys.index(digest(v)) for v in cells], np.int64)
    check(
        len(unique) == len(set(map(tuple, targets))) == 34 and len(set(map(tuple, prompts))) == 7
        and len(assignment) == 647 and data["pairs"].shape == (405, 2)
        and data["ticks"].sum() == 19798, "Training cohort",
    )
    for a, b in data["pairs"]:
        check(assignment[a] != assignment[b] and prompts[a] == prompts[b], "Training contrast")
    return data | {
        "cell": assignment, "cells": [unique[k] for k in keys],
        "identities": {
            k: sorted({digest(row[k]) for row in panel["clips"]})
            for k in ("speaker", "script_id", "script_text", "audio_path", "target_reply")
        },
    }


def capture(model, pcm):
    check(pcm.ndim == 1 and pcm.dtype == np.float32 and len(pcm) and np.isfinite(pcm).all(), "Audio format")
    turn = model.stream()
    n = len(pcm) // 1280 * 1280
    if n:
        turn.push(pcm[:n])
    if n < len(pcm):
        turn.push(np.pad(pcm[n:], (0, 1280 - (len(pcm) - n))))
    vector = turn.vector()
    logits = turn.scores().numpy()
    check(
        vector.dtype == np.float32 and vector.shape == (960,) and np.isfinite(vector).all()
        and logits.dtype == np.float32 and logits.shape == (3, 8) and np.isfinite(logits).all(),
        "Listener dimensions",
    )
    return vector, logits.mean(0, dtype=np.float32), (len(pcm) + 1279) // 1280


def _prepared():
    from scripts import v6_aeq_listen as prior

    index = prior._prepared()
    record = receipt("aeq_listen")
    check(
        prior._sha(prior._json(index)) == record["index_sha256"]
        and index["numbers_sha256"] == record["numbers_sha256"]
        and index["origins_sha256"] == record["origins_sha256"]
        and tuple(record["delivery"]) == DELIVERY and index["runtime"] == record["runtime"],
        "AEQ listener index",
    )
    return index, record


def listen(start, end, guard):
    from scripts import v6_aeq_listen as prior

    index, record = _prepared()
    original = prior._sealed(index, "gated")
    logits = np.stack([prior._decode(r["stream"]) for r in original])
    lock = record["arms"]["gated"]
    check(
        prior._sha(prior._json(original)) == lock["capture_sha256"] and prior._sha(logits) == lock["logits_sha256"]
        and prior._runtime() == record["runtime"], "AEQ listener capture",
    )
    reader, model = prior._listener("gated")
    check(model == original[0]["model"] == lock["model_sha256"], "AEQ listener weights")
    guard()
    with prior._archive() as archive:
        files = archive.infolist()
        for script in range(start, end):
            vectors, scores, ticks, times = [], [], [], []
            for i in range(3 * script, 3 * script + 3):
                guard()
                info = index["rows"][i]
                pcm, fields = prior._wave(archive, files[info["member"]])
                check(fields | {"member": info["member"], "speaker": info["speaker"]} == info, "AEQ member identity")
                before = perf_counter()
                x, y, clock = capture(reader.model, pcm)
                times.append(perf_counter() - before)
                check(prior._sha(pcm) == info["pcm_sha256"], "AEQ listener changed its input")
                check(y.tobytes() == logits[i].tobytes(), "AEQ original stream mismatch")
                vectors.append(x)
                scores.append(y)
                ticks.append(clock)
            yield {
                "script": script, "x": np.stack(vectors), "y": np.stack(scores),
                "ticks": ticks, "seconds": times, "model": model,
            }


def _aeq(blocks):
    from scripts import v6_aeq_f64 as f64
    from scripts import v6_aeq_language as language
    from scripts import v6_aeq_listen as prior
    from scripts import v6_reply_data as assets

    index, record = _prepared()
    proof = receipt("aeq_language")
    check(language._manifest() == proof["files"], "AEQ source pins")
    report, groups = f64.collect()
    check(
        prior._pretty(report) == prior._bytes(f64.RESULT) and report["deliveries"]["joint"] == 436
        and len(groups) == 109 and assets.qd.vocabulary_pins() == proof["tokenizer"], "AEQ direct identities",
    )
    render, encode_ids, stops = assets.tokenizer()
    decode = partial(render.args[0].decode, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    def verified(text):
        return language.prior.verified_ids(text, encode_ids, decode)

    token_rows = language.pack(groups, render, verified, stops)
    check(
        language.fingerprint(token_rows) == proof["language_sha256"]
        and prior._sha(prior._json([row.number for row in token_rows])) == record["numbers_sha256"],
        "Changed AEQ tokens or order",
    )
    speakers, rates = prior._arrays(index["rows"])
    check(
        prior._sha(speakers) == record["speakers_sha256"] and prior._sha(rates) == record["rates_sha256"]
        and [v["script"] for v in blocks] == list(range(109))
        and all(v["model"] == record["arms"]["gated"]["model_sha256"] for v in blocks),
        "AEQ listener order",
    )
    x = np.concatenate([v["x"] for v in blocks])
    y = np.concatenate([v["y"] for v in blocks])
    ticks = np.concatenate([v["ticks"] for v in blocks])
    check(
        prior._sha(y) == record["arms"]["gated"]["logits_sha256"]
        and ticks.tolist() == [(row["samples"] + 1279) // 1280 for row in index["rows"]], "AEQ clock or labels",
    )
    pcm = [r["pcm_sha256"] for r in index["rows"]]
    check(len(set(pcm)) == len(pcm) == len(x) == 327, "AEQ repeated recording")
    pairs = []
    for (a, b), count in zip(combinations(range(3), 2), (49, 27, 31), strict=True):
        same = np.flatnonzero(speakers[:, a] == speakers[:, b]).tolist()
        check(len(same) == count, "AEQ same-voice stratum")
        pairs.extend((3 * s + a, 3 * s + b) for s in same)
    check(len(pairs) == 107, "AEQ same-voice count")
    prompts, options, classes, labels = [], [], [], []
    for row in token_rows:
        for i in range(3):
            prompts.append(unpad(row.prompt_ids))
            options.append([unpad(o, target=True) for o in row.targets])
            classes.append(i)
            labels.append(DELIVERY[i])
    return {
        "x": x, "y": y, "ticks": ticks, "pcm": pcm, "vectors": verify_vectors(x),
        "pairs": pairs, "prompts": prompts, "options": options, "classes": classes, "labels": labels,
        "scripts": np.repeat(np.arange(109), 3).tolist(), "actors": speakers.ravel().tolist(),
    }


def _crema_transfer(training, guard):
    panel, prompts, choices, data = _crema("test", guard)
    rows = panel["clips"]
    for key, hashes in training["identities"].items():
        disjoint(hashes, [digest(row[key]) for row in rows])
    labels = [row["delivery"] for row in rows]
    classes = [panel["choices"][r["script_id"]].index(r["target_reply"]) for r in rows]
    script_ids = sorted({r["script_id"] for r in rows})
    actor_ids = sorted({r["speaker"] for r in rows})
    check(len(actor_ids) == 18 and len(script_ids) == 3 and len(data["pairs"]) == 71, "CREMA coverage")
    return data | {
        "prompts": prompts, "options": choices, "classes": classes, "labels": labels,
        "scripts": [script_ids.index(r["script_id"]) for r in rows],
        "actors": [actor_ids.index(r["speaker"]) for r in rows],
    }


def _seal(name, value):
    raw = encode(value)
    path = ROOT / "custody" / f"{name}.json"
    if path.exists():
        check(sha(read(path)) == sha(raw), "Changed prior private seal")
    else:
        save(path, raw)
    return sha(raw)


def unlock(panel, name):
    check(name in ("references", "assignment"), "Unknown private envelope")
    raw = read(ROOT / "custody" / f"{name}.json")
    check(sha(raw) == panel["seals"][name], "Changed private envelope")
    items = json.loads(raw)
    check([row["id"] for row in items] == [row["id"] for row in panel["queries"]], "Broken opaque order")
    return items


def panel(training, blocks, guard):
    crema = _crema_transfer(training, guard)
    guard()
    aeq = _aeq(blocks)
    corpora = (aeq, crema)
    for source in corpora:
        for field in ("vectors", "pcm"):
            disjoint(training[field], source[field])
        disjoint(
            [tuple(row["prompt"]) for row in training["cells"]],
            [tuple(prompt) for prompt in source["prompts"]],
        )
        disjoint(
            [tuple(row["target"]) for row in training["cells"]],
            [tuple(answer) for options in source["options"] for answer in options],
        )
    for field in ("vectors", "pcm"):
        disjoint(aeq[field], crema[field])
    queries, references, assignments = [], [], []
    for dataset, source in zip(PANELS, corpora, strict=True):
        actors = sorted(set(source["actors"]))
        for pair in opaque_pairs(dataset, source["pairs"]):
            a, b = pair["takes"]
            check(
                source["prompts"][a] == source["prompts"][b]
                and source["scripts"][a] == source["scripts"][b]
                and source["options"][a] == source["options"][b]
                and source["actors"][a] == source["actors"][b], "Unmatched transfer pair",
            )
            picks = pair["takes"]
            options, truth = ordered_options(source["options"][a], [source["classes"][k] for k in picks])
            check(len(options) == (3 if dataset == "aeq" else 5), "Incomplete option cover")
            queries.append({
                "id": pair["id"], "prompt": source["prompts"][a], "cap": CAPS[dataset],
                "x": source["x"][picks], "y": source["y"][picks], "ticks": source["ticks"][picks],
            })
            references.append({"id": pair["id"], "options": options})
            roles = [source["labels"][k] for k in sorted(picks)]
            if dataset == "crema":
                roles.sort(key=lambda name: name != "neutral")
            assignments.append({
                "id": pair["id"], "panel": dataset, "truth": truth, "contrast": "_".join(roles),
                "actor": actors.index(source["actors"][a]), "script": source["scripts"][a],
            })
    check(
        len({row["id"] for row in queries}) == len(queries) == 178
        and len(set(aeq["actors"])) == 4 and len(set(aeq["scripts"])) == 109, "Incomplete blind inventory",
    )
    return {
        "queries": queries, "checks": crema["checks"],
        "seals": {
            "references": _seal("references", references),
            "assignment": _seal("assignment", assignments),
        },
    }


def facts(vocab):
    from scripts import v6_grounded_data as prior
    from scripts import v6_reversal_inputs as chat

    seen = set()
    examples = []
    for row in prior.train():
        if row.key.mode != "no_cue" or row.key.fact in seen:
            continue
        check(
            row.key.cue is None and row.key.fact == prior.saved_fact(row.messages)
            and "[Private delivery:" not in row.messages[-1][1], "Contaminated factual control",
        )
        prompt = chat.render(row.messages)
        official = vocab.apply_chat_template(
            [{"role": role, "content": text} for role, text in row.messages],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        check(prompt == official, "Changed reminder template")
        ids = vocab.encode(prompt, add_special_tokens=False)
        check(
            vocab.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) == prompt,
            "Reminder tokenization",
        )
        seen.add(row.key.fact)
        examples.append({"prompt": unpad(ids), "fact": row.key.fact})
        if len(examples) == 12:
            break
    check(len(examples) == 12, "Incomplete factual controls")
    return examples
