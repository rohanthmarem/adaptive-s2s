from __future__ import annotations

import io
import re
import sys
import zlib
from collections import Counter, defaultdict
from importlib.metadata import version

from . import source as s

PANEL = s.ROOT / "panel.json"
PCM = s.PRIVATE / "pcm"
LOCK = s.RANGES
REFERENCE = s.PRIVATE / "references.json"
KINDS = s.COHORT["kinds"]
PAD = s.SPEC["channel"]["pad_right_samples"]


def inflate(info):
    body = s.content(info)
    if info["method"] == 8:
        decoder = zlib.decompressobj(-15)
        body = decoder.decompress(body, info["size"] + 1)
        if not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
            raise ValueError("Invalid ZIP deflate stream")
    if len(body) != info["size"] or zlib.crc32(body) != info["crc32"]:
        raise ValueError("Size or CRC32 mismatch")
    return body


def inventory(meta, keys):
    labels = {}
    for line in meta.decode("utf-8-sig").splitlines():
        fields = line.split()
        if not fields or not re.fullmatch(r"p?\d{3}", fields[0]):
            continue
        speaker = "p" + fields[0].removeprefix("p")
        if speaker in s.COHORT["exclude"]:
            continue
        if speaker in labels or len(fields) < 4 or not re.fullmatch("[A-Za-z_-]{1,32}", fields[3]):
            raise ValueError("Invalid CSTR metadata")
        required = {f"{speaker}_{i}{ext}" for i in KINDS for ext in (".txt", "_mic1.flac")}
        if fields[3].casefold() != "unknown" and required <= keys:
            labels[speaker] = fields[3]
    return labels


def rank(text):
    return s.sha(f"{s.COHORT['seed']}:{text}".encode())


def draw(labels):
    bins = defaultdict(list)
    for speaker in sorted(labels, key=rank):
        bins[labels[speaker]].append(speaker)
    accents = sorted(bins, key=rank)
    n = s.COHORT["speakers"]
    if len(labels) < n or len(accents) < s.COHORT["minimum_accents"]:
        raise ValueError("Not enough labeled speaker pairs")
    order = [bins[a][i] for i in range(n) for a in accents if i < len(bins[a])]
    selected = set(order[:n])
    grouped = sorted(selected, key=lambda sp: (rank(labels[sp]), rank(sp)))
    items = []
    for j, speaker in enumerate(grouped):
        for pos, (key, kind) in enumerate(KINDS.items()):
            items.append({
                "id": f"{speaker}_{key}", "team": speaker, "accent": labels[speaker],
                "kind": kind, "block": j % 2, "channel": ("clean", "ulaw8")[(j // 2 + pos) % 2],
            })
    rows = sorted(items, key=lambda row: (row["block"], rank("order-" + row["id"])))
    validate_order(rows)
    return rows


def validate_order(rows):
    counts = Counter((r["block"], r["kind"], r["channel"]) for r in rows)
    n = s.COHORT["speakers"]
    by_person = defaultdict(list)
    for row in rows:
        by_person[row["team"]].append(row)
    if (
        len(counts) != 8 or set(counts.values()) != {n // 4}
        or len(by_person) != n or len({r["id"] for r in rows}) != 2 * n
        or len({r["accent"] for r in rows}) < s.COHORT["minimum_accents"]
    ):
        raise ValueError("Unbalanced cohort")
    for speaker, pair in by_person.items():
        if (
            not re.fullmatch("p[0-9]{3}", speaker) or speaker in s.COHORT["exclude"]
            or {r["id"] for r in pair} != {f"{speaker}_{key}" for key in KINDS}
            or any(r["kind"] != KINDS[r["id"].split("_")[1]] for r in pair)
            or {r["channel"] for r in pair} != {"clean", "ulaw8"}
            or len({r["block"] for r in pair}) != 1 or len({r["accent"] for r in pair}) != 1
        ):
            raise ValueError("Invalid speaker pair")


def quantize(x):
    import numpy as np

    return np.clip(np.rint(x), -32768, 32767).astype("<i2")


def convert(samples, channel):
    import numpy as np
    from scipy.signal import resample_poly

    source = samples.astype(np.float64)
    length = (len(source) + 2) // 3
    if channel == "clean":
        audio = resample_poly(source, 1, 3)
    elif channel == "ulaw8":
        import audioop

        narrow = quantize(resample_poly(source, 1, 6))
        encoded = audioop.lin2ulaw(narrow.tobytes(), 2)
        decoded = np.frombuffer(audioop.ulaw2lin(encoded, 2), dtype="<i2")
        audio = resample_poly(decoded.astype(np.float64), 2, 1)[:length]
    else:
        raise ValueError("Unknown channel")
    if len(audio) != length or not np.all(np.isfinite(audio)) or not np.any(audio):
        raise ValueError("Missing or invalid audio")
    return quantize(audio).tobytes() + bytes(PAD * 2)


def prepare(row, members):
    import soundfile as sf
    from decode_live_asr_metrics import tokens

    key, kind = row["id"], row["kind"]
    text = inflate(members[key + ".txt"])
    words = tokens(text.decode("utf-8-sig"))
    target = s.sha(" ".join(words).encode())
    if len(words) != s.COHORT["words"][kind] or target != s.COHORT["targets_sha256"][kind]:
        raise ValueError("Reference mismatch on " + key)
    flac = inflate(members[key + "_mic1.flac"])
    with sf.SoundFile(io.BytesIO(flac)) as f:
        if (
            f.format != "FLAC" or f.subtype != "PCM_16" or f.channels != 1 or f.samplerate != 48000
            or not 0 < f.frames <= 48000 * 14
        ):
            raise ValueError("Unexpected audio format")
        source = f.read(dtype="int16")
        if len(source) != f.frames:
            raise ValueError("Incomplete CSTR file")
    audio = convert(source, row["channel"])
    with (PCM / key).open("xb") as f:
        f.write(audio)
    return row | {
        "ref": len(words), "target": target, "text_file": s.sha(text), "flac": s.sha(flac),
        "source_pcm": s.sha(source.tobytes()), "pcm": s.sha(audio), "samples_48k": len(source),
        "start": 0, "stop": len(audio) // 2,
    }, words


def validate(rows):
    validate_order(rows)
    for k in ("flac", "source_pcm", "pcm"):
        if len({r[k] for r in rows}) != len(rows):
            raise ValueError("Repeated recording")
    for row in rows:
        if (
            row["start"] != 0 or row["stop"] != (row["samples_48k"] + 2) // 3 + PAD
            or row["target"] != s.COHORT["targets_sha256"][row["kind"]]
            or row["ref"] != s.COHORT["words"][row["kind"]]
        ):
            raise ValueError("Changed duration or transcript")


def references():
    result = s.read(REFERENCE)
    if set(result) != set(KINDS.values()) or any(
        s.sha(" ".join(words).encode()) != s.COHORT["targets_sha256"][key]
        for key, words in result.items()
    ):
        raise ValueError("Unexpected private references")
    return result


def audio(row):
    import numpy as np

    raw = (PCM / row["id"]).read_bytes()
    if s.sha(raw) != row["pcm"] or len(raw) != row["stop"] * 2 or any(raw[-2 * PAD:]):
        raise ValueError("Unverified input samples")
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def generate():
    import soundfile as sf

    lock = s.read(LOCK)
    stage = s.read(s.STAGE)
    if (
        lock["staging_sha256"] != s.digest(s.STAGE) or stage["source"] != s.digest(s.PROVENANCE)
        or stage["reserved_bytes"] > s.SOURCE["payload_limit"] or s.digest(s.PLAN) != lock["protocol"]
    ):
        raise ValueError("CSTR selection or pinned sources changed")
    members = stage["members"]
    if any(lock["receipts"][s.member_path(m).name] != m["range_sha256"] for m in members.values()):
        raise ValueError("Unpinned CSTR member range")
    labels = inventory(inflate(members["speakers"]), members.keys())
    plan = draw(labels)
    PCM.mkdir(exist_ok=False)
    rows, ref = [], {}
    for row in plan:
        receipt, words = prepare(row, members)
        rows.append(receipt)
        ref[row["kind"]] = words
    validate(rows)
    s.freeze(REFERENCE, ref)
    references()
    for row in rows:
        audio(row)
    return {
        "lock": s.digest(LOCK), "rate": 16000, "pad": PAD,
        "versions": {
            "python": sys.version, "sndfile": sf.__libsndfile_version__,
            **{key: version(key) for key in ("scipy", "numpy", "soundfile")},
        },
        "eligible": dict(Counter(labels.values())),
        "selected": dict(Counter(r["accent"] for r in rows if r["kind"] == "brief")),
        "samples_per_arm": sum(r["stop"] for r in rows),
        "frames_per_arm": sum((r["stop"] + 511) // 512 for r in rows),
        "words_per_arm": sum(r["ref"] for r in rows),
        "rows": rows,
    }
