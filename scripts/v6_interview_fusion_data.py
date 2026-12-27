from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path("out/encoder_v6")
SLUE = ROOT / "slue"
EXP = Path("experiments/encoder_v6")
PLAN = EXP / "interview_fusion_plan.json"
CFG = json.loads(PLAN.read_bytes())
LABELS = CFG["input"]["normalized_labels"]
SELECTED = CFG["prior"]["selection"].split("_", 1)[0]
AUDIO = (
    "joint",
    "acoustic_frames",
    "v5",
    "partial9",
    "partial12",
    "frozen12",
    "expand18",
    "fork",
    "serial",
)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stamp(values):
    return hashlib.sha256(json.dumps([{}, values], sort_keys=True).encode()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checked(path, expected):
    require(sha(path) == expected, f"Source differs from lock: {path}")
    return path


def codes(values):
    index = {}
    return np.array([index.setdefault(k, len(index)) for k in values], dtype=np.int32)


def split(keys, count):
    require(len(keys) == len(set(keys)), "Repeated clip")
    voices = []
    videos = []
    owner = {}
    for key in keys:
        matched = re.fullmatch(r"(id\d+)_([A-Za-z0-9_-]+)_\d+", key)
        require(matched is not None, "Bad source identifier")
        person, video = matched.groups()
        require(
            owner.setdefault(video, person) == person,
            "Same source video crossed speakers",
        )
        voices.append(person)
        videos.append(video)
    sizes = Counter(voices)
    salt = CFG["partition"]["salt"]
    require(len(sizes) % count == 0 and count >= 3, "Use complete speaker blocks")
    order = sorted(
        sizes,
        key=lambda s: (-sizes[s], hashlib.sha256(f"{salt}:{s}".encode()).digest()),
    )
    assignment = {}
    for i, speaker in enumerate(order):
        block, location = divmod(i, count)
        assignment[speaker] = count - 1 - location if block % 2 else location
    return (
        codes(voices),
        codes(videos),
        np.array([assignment[k] for k in voices], dtype=np.int16),
    )


def groups(values):
    return [np.flatnonzero(values == key) for key in np.unique(values)]


def perturb(keys, speaker, video, lexical):
    permutations = {k: np.arange(len(keys)) for k in ("roll", "matched", "video")}
    for idx in groups(speaker):
        ordered = np.array(sorted(idx, key=keys.__getitem__))
        permutations["roll"][ordered] = np.roll(ordered, 1)
        neighbors = np.array(sorted(idx, key=lambda i: (lexical[i], keys[i])))
        require(len(idx) > 1, "No other same-speaker clip")
        if len(idx) % 2:
            permutations["matched"][neighbors[-3:]] = np.roll(neighbors[-3:], 1)
            neighbors = neighbors[:-3]
        permutations["matched"][neighbors] = neighbors.reshape(-1, 2)[:, ::-1].ravel()
    for idx in groups(video):
        ordered = np.array(sorted(idx, key=keys.__getitem__))
        permutations["video"][ordered] = np.roll(ordered, 1)
    for key, perm in permutations.items():
        require(
            len(set(perm)) == len(keys) and np.array_equal(speaker, speaker[perm]),
            "Invalid substitution",
        )
        if key != "video":
            require((perm != np.arange(len(keys))).all(), "Unshifted voice")
    return permutations


def labels(keys, source):
    import pyarrow as pa
    import pyarrow.parquet as pq

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    raw = []
    for name, fingerprint in source["files"].items():
        path = checked(SLUE / Path(name).name, fingerprint)
        with pq.ParquetFile(path, pre_buffer=False) as archive:
            for batch in archive.iter_batches(
                batch_size=512, columns=["file", "label"], use_threads=False
            ):
                current = batch.column(0).to_pylist()
                require(
                    current == keys[len(raw) : len(raw) + len(current)],
                    "Label join mismatch",
                )
                raw.extend(batch.column(1).to_pylist())
    normalized = [v.casefold().strip().strip("<>[]") for v in raw]
    converted = [
        -1 if label in CFG["input"]["exclude"] else LABELS.index(label)
        for label in normalized
    ]
    require(len(raw) == len(keys), "Incomplete labels")
    return np.array(converted, dtype=np.int8), dict(Counter(raw))


@dataclass(frozen=True)
class Clips:
    speaker: np.ndarray
    recording: np.ndarray
    fold: np.ndarray
    words: np.ndarray
    seconds: np.ndarray
    voice: dict

    def subset(self, indices):
        return Clips(
            *(
                v[indices]
                for v in (
                    self.speaker,
                    self.recording,
                    self.fold,
                    self.words,
                    self.seconds,
                )
            ),
            {k: v[indices] for k, v in self.voice.items()},
        )


def read():
    prior = CFG["prior"]
    checked(Path("scripts/v6_slue_eval.py"), prior["scorer"])
    source, lock, established = [
        json.loads(checked(EXP / f"slue_{name}.json", prior[key]).read_bytes())
        for name, key in (
            ("plan", "plan"),
            ("predictions", "predictions"),
            ("eval", "evaluation"),
        )
    ]
    require(
        established["predictions"] == prior["predictions"]
        and lock["selected"] == SELECTED,
        "Unexpected parent",
    )
    index = json.loads(checked(SLUE / "index.json", lock["index"]).read_bytes())
    keys = [key for shard in index["shards"] for key in shard["names"]]
    require(
        stamp(keys) == lock["order"] and len(keys) == CFG["input"]["raw_clips"],
        "Clip order mismatch",
    )
    speaker, video, fold = split(keys, CFG["partition"]["outer"])
    word_path = SLUE / "offload" / lock["word_job"] / "scores.npy"
    words = np.load(
        checked(word_path, lock["word_output"]["scores"]), allow_pickle=False
    ).astype(float)
    audio_path = ROOT / "nv/transfer" / lock["voice_job"] / "slue.npz"
    with np.load(
        checked(audio_path, lock["voice_outputs"]["slue.npz"]), allow_pickle=False
    ) as scores:
        require(set(scores.files) == set(AUDIO), "Changed acoustic arms")
        voice = {k: scores[k].astype(float) for k in AUDIO}
    require(
        words.shape == (len(keys),) and np.isfinite(words).all(), "Bad word margins"
    )
    require(
        all(v.shape == (len(keys), 3) and np.isfinite(v).all() for v in voice.values()),
        "Bad voice forecasts",
    )
    seconds = []
    for shard in index["shards"]:
        with np.load(SLUE / "acoustics" / shard["file"], allow_pickle=False) as pack:
            seconds.extend(pack["samples"] / source["rate"])
    seconds = np.array(seconds)
    require((seconds > 0).all(), "Missing durations")
    swaps = perturb(keys, speaker, video, words)
    for k, perm in swaps.items():
        voice[k] = voice[SELECTED][perm]
    baseline = {k: voice[k][:, 0] for k in AUDIO}
    baseline.update(
        words=words,
        seconds=seconds,
        selected=baseline[SELECTED],
        misaligned=voice["roll"][:, 0],
    )
    for name in ("selected", "misaligned", "v5"):
        baseline[name + "_plus_words"] = baseline[name] + words
    require(
        {k: stamp(v.tolist()) for k, v in baseline.items()} == lock["arms"],
        "Prior forecast parity failed",
    )
    targets, counts = labels(keys, source)
    valid = targets >= 0
    require(
        counts == established["counts"] and valid.sum() == CFG["input"]["scored_clips"],
        "Target counts changed",
    )
    clips = Clips(speaker, video, fold, words, seconds, voice).subset(valid)
    require(
        len(set(clips.speaker)) == CFG["input"]["speakers"]
        and len(set(video)) == CFG["input"]["recordings"],
        "Unexpected groups",
    )
    summary = {
        "plan": sha(PLAN),
        "source_order": lock["order"],
        "arms_verified": len(baseline),
        "index": lock["index"],
        "labels": stamp(targets.tolist()),
        "label_counts": counts,
        "dimensions": ["valence", "arousal", "dominance"],
        "scored_clips": int(valid.sum()),
        "scored_recordings": len(set(clips.recording)),
        "fold_assignment": stamp(fold.tolist()),
        "outer": [
            {
                "clips": len(idx),
                "speakers": len(set(clips.speaker[idx])),
                "recordings": len(set(clips.recording[idx])),
            }
            for idx in groups(clips.fold)
        ],
        "substitutions": {
            kind: {
                "sha256": stamp(perm.tolist()),
                "fixed_points_pre_exclusion": int((perm == np.arange(len(keys))).sum()),
                "absolute_margin_difference_p50_p95": np.quantile(
                    np.abs(words - words[perm])[valid], [0.5, 0.95]
                ).tolist(),
            }
            for kind, perm in swaps.items()
        },
    }
    return (
        clips,
        targets[valid],
        {k: v[valid] for k, v in baseline.items()},
        established,
        summary,
    )
