import hashlib
import io
import json
import re
import wave
from collections import Counter

from policy_reply_pilot import FRAMES, HISTORY, INTEGRITY, MANIFEST, MAP, PACK, PROTOCOL, read, source_hash, stamp
from scripts.maptask_eval import load_records, match

BLIND = {"id", "sha256", "frames", "reference", "word_spans"}


def payload(item):
    if not re.fullmatch(r"[a-f0-9]{24}", item["id"]) or set(item) != BLIND:
        raise ValueError("Invalid recording or outcome in acoustic inputs")
    path = MAP / "audio" / f'{item["id"]}.wav'
    if path.is_symlink() or path.resolve() != path or path.stat().st_size > 200000:
        raise ValueError("Expected a local public training clip")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != item["sha256"]:
        raise ValueError("Public recording changed")
    return data


def clip(row):
    if row["path"] != f'out/maptask/audio/{row["id"]}.wav' or row["sample_rate"] != 20000:
        raise ValueError("Unexpected clip source")
    spans = row["word_spans"]
    if len(spans) != len(row["text"].split()) or not all(0 <= a < b <= row["frames"] for a, b in spans):
        raise ValueError("Unbound reference words")
    item = {k: row[k] for k in ("id", "sha256", "frames", "word_spans")} | {"reference": row["text"]}
    with wave.open(io.BytesIO(payload(item))) as wav:
        if wav.getparams()[:4] != (1, 2, 20000, row["frames"]):
            raise ValueError("Incorrect audio format or duration")
        raw = wav.readframes(row["frames"])
        if len(raw) != 2 * row["frames"] or not any(raw):
            raise ValueError("Truncated or silent clip")
    return item, hashlib.sha256(raw).hexdigest()


def validate_pairs(rows, pairs):
    lookup = {r["id"]: r for r in rows}
    if len(lookup) != len(rows) or len({k for pair in pairs for k in pair}) != 2 * len(pairs):
        raise ValueError("Reused row")
    for i, j in pairs:
        a, b = lookup[i], lookup[j]
        if (a["target"], b["target"]) != (1, 0) or a["act"] not in ("check", "align") or b["act"] != "acknowledge":
            raise ValueError("Incorrect pair orientation")
        if any(a[k] != b[k] for k in ("text", "speaker", "role")):
            raise ValueError("Unmatched words, speaker or role")
    return {k: lookup[k] for pair in pairs for k in pair}


def bind():
    config = read(PROTOCOL)
    source_hash(INTEGRITY, config["integrity_sha256"])
    train = load_records("train", labels=True)
    candidates = [r for r in train if r["target"] is not None]
    pairs = match(candidates)
    if (len(train), len(candidates), len(pairs)) != (10581, 4281, 170):
        raise ValueError("Unexpected training population")
    subset = validate_pairs(candidates, pairs)
    order = [r["id"] for r in train]
    positions = {r["id"]: i for i, r in enumerate(candidates)}
    labels = [r["target"] for r in candidates]
    del train, candidates
    qwen = packed(positions, labels, pairs)
    source_hash(HISTORY, config["context_sha256"])
    context = read(HISTORY)
    if context["ids"] != order:
        raise ValueError("Unbound training histories")
    for key, prior in zip(order, context["histories"], strict=True):
        if key in subset:
            subset[key]["prior"] = [prior[c]["text"] for c in ("self", "partner")]
    del context
    contours(order, subset)
    unseen = []
    pcms = set()
    for row in sorted(subset.values(), key=lambda r: stamp([config["seed"], r["id"]])):
        item, pcm = clip(row)
        if pcm in pcms:
            raise ValueError("Identical PCM in different moves")
        pcms.add(pcm)
        unseen.append(item)
    return [(subset[a], subset[b]) for a, b in pairs], unseen, qwen


def packed(index, labels, pairs):
    import numpy as np

    source_hash(PACK, read(PROTOCOL)["qwen_train_sha256"])
    with np.load(PACK, allow_pickle=False) as data:
        expected = np.array([(index[a], index[b]) for a, b in pairs])
        if not np.array_equal(expected, data["pairs"]) or not np.array_equal(data["labels"], labels):
            raise ValueError("Reconstructed pairs differ from original Qwen supervision")
        lengths, values = data["lengths"], data["values"]
        audio, text = data["audio_ids"], data["text_ids"]
    if np.any(lengths < 1) or values.shape != (lengths.sum(), 324) or not np.isfinite(values).all():
        raise ValueError("Invalid cached audio chunks")
    if not np.array_equal((audio == 248076).sum(1), lengths):
        raise ValueError("Unbound audio placeholders")
    ends = np.r_[0, lengths.cumsum()]
    result = Counter()
    for a, b in expected:
        x, y = (values[ends[i]:ends[i + 1]] for i in (a, b))
        if not np.array_equal(text[a], text[b]):
            raise ValueError("Matched text IDs differ")
        result["same_text_token_ids"] += 1
        result["same_slot_count"] += int(len(x) == len(y))
        result["different_audio_ids"] += int(not np.array_equal(audio[a], audio[b]))
        result["distinct_hidden_means"] += int(not np.allclose(x[:, :320].mean(0), y[:, :320].mean(0)))
        result["distinct_scalar_means"] += int(not np.allclose(x[:, 320:].mean(0), y[:, 320:].mean(0)))
    return dict(result)


def contours(order, subset):
    import numpy as np
    from inkling_duplex.policy_check import contour

    manifest = read(INTEGRITY)["sha256"]["manifest"]
    for i in range(0, len(order), 256):
        keys = order[i:i + 256]
        if subset.keys().isdisjoint(keys):
            continue
        with np.load(FRAMES / f"{i:05}.npz", allow_pickle=False) as data:
            if data["manifest"].item() != manifest or data["ids"].tolist() != keys:
                raise ValueError("Incorrect acoustic cache order")
            frames, sizes = data["frames"], 4 * data["length"]
        if frames.shape != (sizes.sum(), 42) or not np.isfinite(frames).all():
            raise ValueError("Invalid acoustic cache")
        start = 0
        for key, count in zip(keys, sizes, strict=True):
            if key in subset:
                row = subset[key]
                if count != (row["frames"] // 1600) * 4:
                    raise ValueError("Unexpected cropped duration")
                row["usable_contour"] = bool(contour(frames[start:start + count]))
            start += count


def manifest_bytes(items):
    return "".join(json.dumps(r, sort_keys=True) + "\n" for r in items).encode()


def materialize(items):
    content = manifest_bytes(items)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    if not MANIFEST.exists():
        with MANIFEST.open("xb") as stream:
            stream.write(content)
    if MANIFEST.read_bytes() != content:
        raise ValueError("Input order or recordings changed")
