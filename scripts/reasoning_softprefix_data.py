import hashlib
import json
import shutil
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from inkling_duplex import reasoning_softprefix as speech
from scripts import reasoning_softprefix_lock as lock
from scripts import v6_reply_corpus as cohort
from scripts import v6_reply_data as original

require = lock.require
PACKS = lock.ROOT / "packs"
LANGUAGE = ("train_language.npz", "test_language.npz", "train_proxy.npz", "test_proxy.npz")
FEATURES = ("train_features.npz", "test_features.npz", "fixed_swap.npz")


def inventory():
    owner = lock.read("owner")
    cfg, prior = lock.plan(), lock.references()
    path = lock.ROOT / "owner.json"
    lock.require_local(path)
    require(lock.digest(path) == owner["public"]
            and owner["source"] == prior["reply_inputs"]["folds"], "Public extraction changed")
    public = json.loads(path.read_bytes())
    rows, metadata = public["rows"], public["metadata"]
    require(cohort.fingerprint(rows) == owner["rows_sha"] == cfg["sources"]["cohort_sha256"]
            and set(metadata) == {row["audio_path"] for row in rows}, "Wrong public cohort")
    panels = {}
    for split, limits in cfg["cohort"].items():
        panel = cohort.form_panel([r for r in rows if r["split"] == split])
        expected = prior["reply_plan"]["cohort"][split]
        ref = prior["reply_inputs"]["inputs"][split]
        require(cohort.describe(panel) == expected and ref["order"] == cohort.fingerprint(panel)
                and all(limits[k] == expected[k] for k in ("clips", "pairs", "speakers"))
                and {r["script_id"][7:] for r in panel["clips"]} == set(limits["scenes"]),
                "Historical panel identity changed")
        unique = set()
        for row in panel["clips"]:
            path = row["audio_path"]
            info = metadata[path]
            cohort.verify_fold(row, info)
            match = cohort.AUDIO_PATH.fullmatch(path)
            key = (row["speaker"], row["script_id"], row["delivery"])
            require(match and info["path"] == path and info["fold"] in limits["folds"]
                    and match[2] == info["sentence_code"] and key not in unique,
                    "A speaker, scenario, delivery or intensity take does not match")
            unique.add(key)
        panels[split] = panel
    cohort.assert_disjoint(panels.values())
    disjoint([{cohort.fingerprint((r["system_prompt"], r["history"], r["script_text"]))
               for r in p["clips"]} for p in panels.values()])
    return panels


def disjoint(groups):
    seen = set()
    for current in groups:
        require(current and not seen.intersection(current), "Cross-split overlap")
        seen.update(current)


def load_tokens():
    from transformers import AutoTokenizer

    pinned = lock.references()["reply_inputs"]["tokenizer"]
    require(original.qd.vocabulary_pins() == pinned, "Unexpected tokenizer")
    with tempfile.TemporaryDirectory() as temp:
        for name, sha in pinned.items():
            target = Path(temp) / name
            shutil.copyfile(original.qd.TOKENIZER / name, target)
            require(lock.digest(target) == sha, "Tokenizer changed during copying")
        return AutoTokenizer.from_pretrained(temp, local_files_only=True, trust_remote_code=False)


def old_archive(split, key, spec):
    item = spec["data"][key]
    name = f"{split}_{key}.npz"
    path = cohort.ROOT / "inputs" / name
    lock.require_local(path)
    require(name == item["file"] and lock.digest(path) == item["sha"], "Prior archive mismatch")
    with np.load(path, allow_pickle=False) as src:
        arrays = {field: src[field] for field in src.files}
    require({k: list(v.shape) for k, v in arrays.items()} == item["shape"], "Prior shape mismatch")
    return arrays


def archive(name, arrays):
    require(name in (*LANGUAGE, *FEATURES), "Unexpected numerical artifact")
    require(all(x.dtype in (np.int32, np.int64, np.bool_, np.float32)
                and x.size and np.isfinite(x).all() for x in arrays.values()),
            "Non-numeric or missing data")
    path = PACKS / name
    lock.require_local(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        np.savez(f, **arrays)
    return {"sha": lock.digest(path), "bytes": path.stat().st_size,
            "shape": {k: list(v.shape) for k, v in arrays.items()}}


def prior_clock(values, lengths):
    require(values.dtype == np.float32 and values.shape == (len(lengths), (max(lengths) + 3) // 4, 388)
            and np.isfinite(values).all(), "Invalid continued384 proxy")
    ticks = np.clip(np.asarray(lengths)[:, None] - 4 * np.arange(values.shape[1]), 0, 4)
    valid = ticks > 0
    require(np.all(values[~valid] == 0)
            and np.allclose(values[..., -3], ticks * 0.08, rtol=0, atol=1e-6)
            and np.allclose(values[..., -4], np.cumsum(ticks, 1) * 0.08 * valid, rtol=0, atol=1e-6),
            "Incorrect partial final slot or elapsed time")
    return valid


def pcm(row):
    path = Path(row["audio_path"])
    lock.require_local(path)
    wave = original.load_clip(path)
    return wave, hashlib.sha256(wave.tobytes()).hexdigest()


def utterance_ids(vocab, row, count, history=None):
    return speech.render(vocab, row["system_prompt"], row["history"] if history is None else history,
                         row["script_text"], int(count))


def commands(vocab, rows, counts, policy):
    result = {}
    for field, audio in (("rule_text", False), ("rule_audio", True)):
        prompts = []
        for row, count in zip(rows, counts, strict=True):
            for word in policy["commands"]:
                rule, ack = policy["command_history"]
                earlier = [{"role": "user", "text": rule.format(word=word)},
                           {"role": "assistant", "text": ack}]
                prompts.append(utterance_ids(vocab, row, count + 1 if audio else 0, earlier))
        matrix = original.right_pad(prompts, 224).reshape(len(rows), 2, -1)
        require((matrix[:, 0] != matrix[:, 1]).any(1).all(), "Command polarity disappeared")
        result[field] = matrix
    return result


def language(vocab, panel, counts, split, ref, cfg):
    def emit(*, system_prompt, history, user_text, num_audio_tokens):
        return speech.render(vocab, system_prompt, history, user_text, num_audio_tokens)

    def encode(s):
        return vocab.encode(s, add_special_tokens=False)

    baseline = original.language(panel, counts, emit, encode, speech.STOP, split == "test")
    old = old_archive(split, "language", ref)
    require(set(baseline) == set(old) and all(np.array_equal(v, old[k]) for k, v in baseline.items()),
            "Earlier reply prompts, targets or reference order changed")
    del baseline["fixed_audio"]
    updated = []
    for row, count, prefix in zip(panel["clips"], counts, old["audio"], strict=True):
        prompt = utterance_ids(vocab, row, count + 1)
        expected = prefix[prefix != speech.PAD].tolist()
        expected.insert(expected.index(speech.END), speech.AUDIO)
        require(prompt == expected, "Adding the summary changed the input transcript")
        updated.append(prompt)
    baseline["audio"] = original.right_pad(updated, 224)
    if split == "test":
        baseline.update(commands(vocab, panel["clips"], counts, cfg["evaluation"]))
    targets = {tuple(encode(s)) for options in panel["choices"].values() for s in options}
    prompts = {tuple(p[p != speech.PAD]) for p in baseline["text"]}
    require(len(prompts) == len(panel["choices"]) and len(targets) == sum(map(len, panel["choices"].values())),
            "Tokenized prompt or target collision")
    return baseline, prompts, targets


def audit():
    cfg = lock.plan()
    panels = inventory()
    refs = lock.references()["reply_inputs"]["inputs"]
    vocab = load_tokens()
    files, counts = {}, {}
    hashes, transcripts, targets, proxies = [], [], [], []
    for split, panel in panels.items():
        ref = refs[split]
        lengths, ordered = [], []
        for row in panel["clips"]:
            wave, sha = pcm(row)
            lengths.append(len(wave) // speech.SAMPLES)
            ordered.append(sha)
        n = len(lengths)
        slots = (np.asarray(lengths) + 3) // 4
        require(cohort.fingerprint(ordered) == ref["pcm_order"] and len(set(ordered)) == n
                and sum(lengths) == cfg["cohort"][split]["ticks"] == ref["total_ticks"]
                and int(slots.sum()) == cfg["cohort"][split]["slots"] == ref["slots"],
                "Mismatched delivery waveform, count or tick order")
        hashes.append(set(ordered))
        proxy = old_archive(split, "continued", ref)["continued"]
        valid = prior_clock(proxy, lengths)
        keys = {hashlib.sha256(x[m, :-4].tobytes()).digest() for x, m in zip(proxy, valid, strict=True)}
        require(len(keys) == n, "Duplicate active continued384 features")
        proxies.append(keys)
        arrays, prompts, answers = language(vocab, panel, slots, split, ref, cfg)
        transcripts.append(prompts)
        targets.append(answers)
        counts[split] = cohort.describe(panel) | {
            "ticks": sum(lengths), "slots": int(slots.sum()),
            "intensities": dict(Counter(cohort.AUDIO_PATH.fullmatch(x["audio_path"])[4]
                                        for x in panel["clips"])),
            "tail_ticks": dict(Counter(str(n % 4) for n in lengths)),
            "pcm_order": ref["pcm_order"], "order": ref["order"],
        }
        if split != "val":
            files[f"{split}_language.npz"] = archive(f"{split}_language.npz", arrays)
            files[f"{split}_proxy.npz"] = archive(f"{split}_proxy.npz", {"continued": proxy})
    for groups in (hashes, transcripts, targets, proxies):
        disjoint(groups)
    require(set(files) == set(LANGUAGE), "Unexpected input packs")
    return {"cohort": counts, "files": files, "tokenizer": original.qd.vocabulary_pins()}


def swapped_order(pairs):
    directions = [(i, j) for a, b in pairs for i, j in ((a, b), (b, a))]
    return sorted(directions, key=lambda ij: hashlib.sha256(f"P97:{ij[0]}:{ij[1]}".encode()).digest())


def resample(donor, size):
    n = len(donor)
    require(n and size > 0 and donor.ndim == 2 and np.isfinite(donor).all(),
            "Missing donor or receiver slots")
    i, j = np.arange(size)[:, None], np.arange(n)[None]
    overlap = np.minimum((i + 1) * n, (j + 1) * size) - np.maximum(i * n, j * size)
    weights = np.maximum(0, overlap) / n
    require(np.allclose(weights.sum(1), 1), "Invalid interval coverage")
    return (weights @ donor).astype(np.float32)


def swap_pack(values, valid, language, pairs):
    ordered = swapped_order(pairs)
    rows = np.asarray([i for i, _ in ordered])
    swapped = values[rows].copy()
    for row, (i, j) in enumerate(ordered):
        require(i != j and np.array_equal(language["text"][i], language["text"][j])
                and np.array_equal(language["candidates"][i], language["candidates"][j]),
                "Wrong fixed-clock donor")
        count = int(valid[i].sum())
        swapped[row, :count, :-4] = resample(values[j, valid[j], :-4], count)
    require(np.array_equal(swapped[..., -4:], values[rows, :, -4:]), "Receiver clocks changed")
    return {"g960": swapped, "valid": valid[rows], "audio": language["audio"][rows],
            "candidates": language["candidates"][rows]}


def load_input(name, files):
    path = PACKS / name
    lock.require_local(path)
    require(name in files and lock.digest(path) == files[name]["sha"], "Input digest changed")
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def validate_swap(panel, observed, language, swapped):
    expected = swap_pack(observed["g960"], observed["valid"], language, panel["pairs"])
    require(set(swapped) == set(expected) and all(
        expected[k].dtype == swapped[k].dtype and np.array_equal(expected[k], swapped[k]) for k in expected
    ), "Changed donor, receiver, prompt or candidate order")


def validate_inputs():
    audit = lock.read("audit")
    inputs = lock.read("inputs")["files"]
    require(set(audit["files"]) == set(LANGUAGE)
            and all(inputs[k] == v for k, v in audit["files"].items()),
            "Changed audited language or proxy")
    panel = inventory()["test"]
    validate_swap(panel, load_input("test_features.npz", inputs),
                  load_input("test_language.npz", inputs), load_input("fixed_swap.npz", inputs))


def capture(listener, wave):
    emitted = []
    turn = speech.Utterance(listener)
    for block in wave.reshape(-1, speech.SAMPLES):
        slots = turn.push(block)
        if slots is not None:
            emitted.append(slots.values[0])
    full = turn.finish()
    scores = turn.score_slots()
    require(turn.tick_count == len(wave) // speech.SAMPLES and not turn.tail_samples
            and full.valid.all() and torch.equal(scores.valid, full.valid)
            and torch.equal(full.values[..., -4:], scores.values[..., -4:]),
            "Turn finalization or score timing differs")
    if emitted:
        require(torch.equal(torch.cat(emitted), full.values[0, :len(emitted)]),
                "Streamed prefix changed at turn close")
    return full.values[0].numpy(), scores.values[0, :, :8].numpy()


def prepare():
    from scripts import v6_gated_stream as gated

    audit_record = lock.read("audit")
    refs = lock.references()
    panels = inventory()
    require(gated.validate() == refs["wf_stream_test"]["inputs"], "Frozen listener changed")
    started = time.monotonic()
    listener = gated.build("gated", gated.reader("gated"))
    load_seconds = time.monotonic() - started
    seen = {"g960": set(), "g8": set()}
    files, results = {}, {}
    for split in ("train", "test"):
        panel = panels[split]
        proxy = load_input(f"{split}_proxy.npz", audit_record["files"])["continued"]
        valid = proxy[..., -3] > 0
        values = np.zeros((*valid.shape, 964), np.float32)
        trace = np.zeros((*valid.shape, 8), np.float32)
        hashes, times = [], []
        max_error = 0.0
        for i, row in enumerate(panel["clips"]):
            wave, sha = pcm(row)
            hashes.append(sha)
            start = time.monotonic()
            x, y = capture(listener, wave)
            times.append(time.monotonic() - start)
            require(len(x) == valid[i].sum() and y.shape == (len(x), 8), "Incorrect slot count")
            error = abs(x[:, -4:] - proxy[i, valid[i], -4:]).max()
            require(error <= 1e-5, "G960 and continued384 have different clocks")
            max_error = max(max_error, float(error))
            values[i, valid[i]], trace[i, valid[i]] = x, y
            for key, matrix in (("g960", x[:, :-4]), ("g8", y)):
                signature = hashlib.sha256(matrix.tobytes()).digest()
                require(signature not in seen[key], "Duplicate active listener sequence")
                seen[key].add(signature)
            if (i + 1) % 64 == 0:
                print(split, i + 1, "clips", flush=True)
        expected = refs["reply_inputs"]["inputs"][split]
        require(cohort.fingerprint(hashes) == expected["pcm_order"], "Feature waveforms changed")
        name = f"{split}_features.npz"
        files[name] = archive(name, {"g960": values, "g8": trace, "valid": valid})
        results[split] = {
            "clips": len(times), "ticks": expected["total_ticks"], "slots": int(valid.sum()),
            "seconds": sum(times), "ms_per_tick": 1000 * sum(times) / expected["total_ticks"],
            "clip_seconds_p50_p95": np.quantile(times, [0.5, 0.95]).tolist(),
            "clock_max_abs": max_error, "pcm_order": expected["pcm_order"],
        }
        if split == "test":
            kept = load_input("test_language.npz", audit_record["files"])
            fixed = swap_pack(values, valid, kept, panel["pairs"])
            files["fixed_swap.npz"] = archive("fixed_swap.npz", fixed)
    require(set(files) == set(FEATURES) and gated.validate() == refs["wf_stream_test"]["inputs"],
            "Unexpected feature pack or listener changed")
    return {"load_seconds": load_seconds, "measured": results, "files": files | audit_record["files"]}
