import argparse
import hashlib
import itertools
import json
import re
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT = Path("experiments/encoder_v6")
DESIGN = ROOT / "rhapsodie_protocol.json"
SPEC = json.loads(DESIGN.read_bytes())
WORK = Path("out/encoder_v6/rhapsodie")
CFG = SPEC["words"]
TIER = re.compile(r'(?m)^\s*name\s*=\s*"([^"]+)"')
INTERVAL = re.compile(
    r'intervals\s*\[\d+\]:\s*xmin\s*=\s*([\deE+.-]+)\s*xmax\s*=\s*([\deE+.-]+)\s*text\s*=\s*"((?:[^"]|"")*)"'
)


def digest(file):
    with file.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def domain(planning, interaction):
    if interaction not in {"interactive", "semi-interactive", "non-interactive"}:
        raise ValueError("Unrecognized interaction type")
    if planning == "spontaneous":
        if interaction in SPEC["metadata"]["spontaneous_dialogue"]["interactivity"]:
            return "spontaneous_dialogue"
        return "spontaneous_monologue"
    if planning in {"semi-spontaneous", "planned"}:
        return planning.replace("-", "_")
    raise ValueError("Unrecognized planning type")


def metadata(source):
    def tag(name):
        found = re.findall(rf"<{name}\b[^>]*>([^<]*)</{name}>", source)
        if len(found) != 1:
            raise ValueError(f"Missing or ambiguous {name}")
        return found[0].strip()

    return domain(tag("PlanningType"), tag("Interactivity"))


def parse(source):
    parts = TIER.split(source)
    tiers = {}
    for key, block in zip(parts[1::2], parts[2::2], strict=True):
        count = re.search(r"intervals:\s*size\s*=\s*(\d+)", block)
        if key in tiers or not count:
            raise ValueError(f"Missing or duplicate tier {key}")
        rows = [
            (float(a), float(b), text.replace('""', '"').strip())
            for a, b, text in INTERVAL.findall(block)
        ]
        if len(rows) != int(count[1]) or any(b < a for a, b, _ in rows):
            raise ValueError(f"Invalid intervals in {key}")
        if any(a[0] > b[0] for a, b in itertools.pairwise(rows)):
            raise ValueError(f"Unordered tier {key}")
        tiers[key] = rows
    return tiers


@dataclass(frozen=True)
class Word:
    start: float
    end: float
    text: str
    speaker: str
    targets: tuple[bool, bool, bool]
    turn: int


def align(rows):
    centers = [(a + b) / 2 for a, b, text in rows]
    if not centers or sorted(centers) != centers:
        raise ValueError("No ordered syllables")

    def labels(start, end):
        first, last = bisect_left(centers, start), bisect_left(centers, end)
        return {text for _, _, text in rows[first:last]} - {"_", "%"}

    return labels


def tokens(tiers, stop):
    names = [key for key in CFG["levels"] if key in tiers]
    if len(names) != 1:
        raise ValueError("Expected one word tier")
    prom, hes = (align(tiers[key]) for key in ("prom", "hes"))
    speakers = tiers[CFG["single_speaker"]]
    starts = [a for a, _, _ in speakers]
    stats = Counter()
    words = []
    for start, end, text in tiers[names[0]]:
        stats["intervals"] += 1
        if text in CFG["drop"]:
            stats["silent"] += 1
            continue
        if end <= start or start >= stop:
            stats["outside"] += 1
            continue
        center = (start + end) / 2
        turn = bisect_right(starts, center) - 1
        if turn < 0 or center >= speakers[turn][1]:
            stats["speaker_missing"] += 1
            continue
        speaker = speakers[turn][2]
        if not re.fullmatch(r"\$L\d+", speaker):
            stats["overlap" if "-" in speaker else "speaker_missing"] += 1
            continue
        emphasis, disfluent = prom(start, end), hes(start, end)
        if not emphasis or not disfluent:
            stats["unannotated"] += 1
            continue
        if not emphasis <= {"0", "W", "S"} or not disfluent <= {"", "H"}:
            raise ValueError("Unmapped annotation")
        labels = ("S" in emphasis, bool(emphasis & {"W", "S"}), "H" in disfluent)
        words.append(Word(start, min(end, stop), text, speaker, labels, turn))
    stats["eligible"] = len(words)
    return words, stats


def blocks(words):
    phrase = []
    for word in words:
        if phrase and (
            word.turn != phrase[-1].turn
            or word.start - phrase[-1].end >= CFG["gap_s"]
            or word.end - phrase[0].start > CFG["max_s"]
            or len(phrase) == CFG["max_words"]
        ):
            if len(phrase) >= CFG["min_words"]:
                yield phrase
            phrase = []
        phrase.append(word)
    if len(phrase) >= CFG["min_words"]:
        yield phrase


def differences(values, reference):
    if not values:
        raise ValueError("No eligible recordings")
    names = sorted(next(iter(values.values())))
    if reference not in names or any(sorted(r) != names for r in values.values()):
        raise ValueError("Unpaired recordings")
    mat = np.array([[row[key] for key in names] for row in values.values()])
    if not np.isfinite(mat).all():
        raise ValueError("Invalid metric")
    cfg = SPEC["bootstrap"]
    idx = np.random.default_rng(cfg["seed"]).integers(
        len(mat), size=(cfg["draws"], len(mat))
    )
    result = {}
    for j, key in enumerate(names):
        diff = mat[:, j] - mat[:, names.index(reference)]
        result[key] = {
            "ap": float(mat[:, j].mean()),
            "delta": float(diff.mean()),
            "wins": int((diff > 0).sum()),
            "ties": int((diff == 0).sum()),
            "ci95": np.quantile(diff[idx].mean(axis=1), [0.025, 0.975]).tolist(),
        }
    return result


def verify():
    for filename, sha in SPEC["files"].items():
        if digest(WORK / Path(filename).name) != sha:
            raise ValueError(f"Changed file {filename}")
    for name, sha in SPEC["inputs"].items():
        if digest(ROOT / (name + ".json")) != sha:
            raise ValueError(f"Changed input {name}")


def audio(waves, name):
    import soundfile as sf
    import soxr

    rate = SPEC["audio"]["sample_rate"]
    with waves.open(name + ".wav") as handle, sf.SoundFile(handle) as source:
        if source.channels != 1 or source.frames < 1:
            raise ValueError(f"Unexpected channel count or length in {name}")
        converted = soxr.ResampleStream(source.samplerate, rate, 1, dtype="float32")
        output = np.empty(
            round(source.frames * rate / source.samplerate) + 1, np.float32
        )
        total = 0
        for block in source.blocks(blocksize=65536, dtype="float32"):
            chunk = converted.resample_chunk(block, last=source.tell() == source.frames)
            output[total : total + len(chunk)] = chunk
            total += len(chunk)
    if not np.isfinite(output[:total]).all() or len(output) - total not in (0, 1, 2):
        raise ValueError(f"Unexpected audio in {name}")
    return output[:total]


def inventory(meta, labels, waves):
    data = {}
    for filename in sorted(k for k in labels.namelist() if k.endswith("-Pro.TextGrid")):
        name = Path(filename).name.removesuffix("-Pro.TextGrid")
        if name in data or name + ".wav" not in waves.namelist():
            raise ValueError("Unpaired annotations")
        data[name] = (filename, metadata(meta.read(name + "-meta.xml").decode()))
    if Counter(k for _, k in data.values()) != SPEC["metadata"]["expected"]:
        raise ValueError("Unexpected number of recordings")
    return data


def project(phrase, visible, heads):
    words = [r.text for r in phrase]
    lo = max(0, int(phrase[0].start / 0.08))
    hi = int(np.ceil(phrase[-1].end / 0.08))
    times = [(max(0.0, r.start * 50 - 4 * lo), r.end * 50 - 4 * lo) for r in phrase]
    scores = {
        name: head.predict(words, times, visible[lo:hi]) for name, head in heads.items()
    }
    if any(len(v) != len(words) or not np.all(v) for v in scores.values()):
        raise ValueError("Missing word projections")
    scores["rotated"] = np.roll(scores["listeners"], 1)
    scores["duration"] = np.array([r.end - r.start for r in phrase])
    return scores


def precision(y, scores):
    if (
        y.ndim != 1
        or scores.shape != y.shape
        or not np.isfinite(scores).all()
        or not 0 < y.sum() < len(y)
    ):
        raise ValueError("Missing classes or invalid scores")
    order = np.argsort(-scores, kind="stable")
    stops = np.flatnonzero(np.r_[np.diff(scores[order]) != 0, True])
    positives = y[order].cumsum()[stops]
    return float(np.diff(positives, prepend=0) @ (positives / (1 + stops)) / y.sum())


def evaluate(grid, hidden, heads):
    cfg = SPEC["audio"]
    if any(h.lag != cfg["lag"] for h in heads.values()):
        raise ValueError("Wrong tick lag")
    visible = hidden[cfg["lag"] :]
    words, stats = tokens(grid, len(visible) * cfg["hop"] / cfg["sample_rate"])
    y = []
    x = defaultdict(list)
    for phrase in blocks(words):
        for name, values in project(phrase, visible, heads).items():
            x[name].append(values)
        y.extend(w.targets for w in phrase)
        stats["phrases"] += 1
    stats["scored"] = len(y)
    result = {}
    for task, labels in zip(SPEC["targets"], np.asarray(y).T, strict=True):
        stats[task] = int(labels.sum())
        if 0 < stats[task] < len(labels):
            table = {
                k: precision(labels, np.concatenate(rows)) for k, rows in x.items()
            }
            table["prevalence"] = float(labels.mean())
            result[task] = table
    return {"coverage": dict(stats), "ap": result}


def combine(data):
    result = {}
    for subset in (*SPEC["metadata"]["expected"], "all"):
        selected = {
            k: v for k, v in data.items() if subset == "all" or v["domain"] == subset
        }
        coverage = Counter()
        for row in selected.values():
            coverage.update(row["coverage"])
        metrics = {}
        for target in SPEC["targets"]:
            paired = {
                k: v["ap"][target] for k, v in selected.items() if target in v["ap"]
            }
            metrics[target] = {
                "recordings": len(paired),
                "vs_timing": differences(paired, "timing") if paired else {},
            }
        result[subset] = {
            "recordings": len(selected),
            "coverage": dict(coverage),
            "metrics": metrics,
        }
    return result


def run():
    import torch
    import v6_ivie_bench as bench

    from adaptive_s2s.affect_runtime import AffectRuntime
    from scripts.v6_libri_features import TICKS
    from scripts.v6_listener_calibrate import read_heads

    verify()
    torch.set_num_threads(1)
    if any(
        SPEC["audio"][key] != bench.CFG[key] for key in ("lag", "overlap", "stride")
    ):
        raise ValueError("Mismatched processing clock")
    models = {"alpha157": AffectRuntime.load(TICKS)}
    heads, _ = read_heads()
    hashes = {
        "design": digest(DESIGN),
        "code": digest(Path(__file__)),
        "reader": digest(Path(bench.__file__)),
        "calibration": digest(ROOT / "listener_calibration.json"),
    }
    result = {}
    cache = WORK / "focus"
    cache.mkdir(exist_ok=True)
    with (
        ZipFile(WORK / "Rhap-meta.zip") as meta,
        ZipFile(WORK / "Rhap-proso-all-textgrids.zip") as labels,
        ZipFile(WORK / "Rhap-sound-wav.zip") as waves,
    ):
        files = inventory(meta, labels, waves)
        for name, (filename, subset) in files.items():
            path = cache / (name + ".json")
            if path.exists():
                saved = json.loads(path.read_bytes())
                if saved["hashes"] != hashes or saved["source"] != name:
                    raise ValueError("Mismatched replay cache")
                record = saved["record"]
            else:
                with torch.inference_mode():
                    states = bench.encode(audio(waves, name), models)[0]
                record = evaluate(
                    parse(labels.read(filename).decode()), states["alpha157"], heads
                )
                del states
                saved = {"hashes": hashes, "source": name, "record": record}
                path.with_suffix(".tmp").write_text(json.dumps(saved, allow_nan=False))
                path.with_suffix(".tmp").replace(path)
            result[name] = {"domain": subset, **record}
            print(name, len(result), record["coverage"]["scored"], flush=True)
    return {
        **hashes,
        "credit": SPEC["credit"],
        "terms": SPEC["terms"],
        "results": combine(result),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, required=True)
    options = cli.parse_args()
    report = run()
    options.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    primary = SPEC["primary"]
    print(report["results"][primary["domain"]]["metrics"][primary["task"]])
