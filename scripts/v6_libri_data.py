import argparse
import hashlib
import io
import itertools
import json
import re
import subprocess
import tarfile
import wave
from collections import defaultdict
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "experiments/encoder_v6/libri_protocol.json"
CFG = json.loads(PROTOCOL.read_bytes())
WORK = ROOT / "out/encoder_v6/libri_prom"
ARCHIVE = "train-clean-100.tar.gz"
ID = re.compile(r"[0-9]+_[0-9]+_[0-9]{6}_[0-9]{6}")


def digest(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def ensure(name, fetch):
    url, expected = CFG["sources"][name]
    path = WORK / name
    algorithm = "md5" if name == ARCHIVE else "sha256"
    if fetch and not path.exists():
        part = path.with_suffix(path.suffix + ".part")
        subprocess.run(["curl", "-fsSL", "--connect-timeout", "8", "--max-time", "3600",
                        "--speed-time", "90", "--speed-limit", "65536", "-C", "-", "--output", str(part), url],
                       stdin=subprocess.DEVNULL, check=True)
        if digest(part, algorithm) != expected:
            raise ValueError("Unexpected download for " + name)
        part.replace(path)
    elif digest(path, algorithm) != expected:
        raise ValueError("Changed source " + name)
    return path


def aggregate(workers):
    table = {}
    ratings = defaultdict(lambda: defaultdict(list))
    count = 0
    for worker, record in workers.items():
        for row in record["annotations"]:
            stem, words, labels = row["stem"], row["words"], row["score"]
            if (not ID.fullmatch(stem) or not words or len(words) != len(labels)
                    or any(v not in (0, 1) for v in labels)
                    or any(not text or not 0 <= a < b < 90 for text, a, b in words)
                    or any(a[2] > b[1] + 1e-6 for a, b in itertools.pairwise(words))
                    or table.setdefault(stem, {"words": words})["words"] != words):
                raise ValueError("Inconsistent human prominence annotations")
            ratings[stem][worker].append(labels)
            count += 1
    for stem, raters in ratings.items():
        scores = [[fmean(col) for col in zip(*rows, strict=True)] for rows in raters.values()]
        table[stem].update(target=[fmean(col) for col in zip(*scores, strict=True)], listeners=len(scores))
    return table, count


def partitions(stems, split):
    membership = {}
    for name, items in split.items():
        for stem in items:
            if stem in membership:
                raise ValueError("Duplicate utterance in source partitions")
            membership[stem] = name
    if membership.keys() != set(stems):
        raise ValueError("Unassigned or unknown utterances")
    return membership


def load(fetch=False):
    workers = json.loads(ensure("annotations.json", fetch).read_bytes())
    splits = json.loads(ensure("splits.json", fetch).read_bytes())
    table, reviews = aggregate(workers)
    membership = partitions(table, splits)
    for stem, rec in table.items():
        rec["speaker"] = stem.split("_")[0]
        rec["split"] = membership[stem]
    report = {"participants": len(workers), "responses": reviews, "utterances": len(table),
              "speaker_ids": len({r["speaker"] for r in table.values()}),
              "unique_votes": sum(r["listeners"] for r in table.values()),
              "words": sum(len(r["words"]) for r in table.values()),
              "splits": {k: len(v) for k, v in splits.items()}}
    if any(CFG[k] != v for k, v in report.items()):
        raise ValueError("Unexpected prominence cohort")
    return table, report


def collect(archive, stems, folder):
    folder.mkdir(exist_ok=True, parents=True)
    records = {}
    wanted = {}
    for stem in stems:
        if not ID.fullmatch(stem):
            raise ValueError("Invalid audio identifier")
        speaker, chapter = stem.split("_")[:2]
        wanted[f"LibriTTS/train-clean-100/{speaker}/{chapter}/{stem}.wav"] = stem
    with tarfile.open(archive, "r|gz", bufsize=2 ** 20) as stream:
        for member in stream:
            stream.members.clear()
            if member.name not in wanted:
                continue
            name = wanted[member.name]
            if not member.isfile() or not 44 < member.size < 5_000_000 or name in records:
                raise ValueError("Expected one regular file per utterance")
            with stream.extractfile(member) as handle:
                data = handle.read()
            with wave.open(io.BytesIO(data), "rb") as wav:
                if (wav.getparams()[:3] != (1, 2, 24000) or wav.getcomptype() != "NONE"
                        or len(wav.readframes(wav.getnframes())) != wav.getnframes() * 2):
                    raise ValueError("Invalid mono 24 kHz source")
                records[name] = {"samples": wav.getnframes(), "sha256": hashlib.sha256(data).hexdigest()}
            path = folder / (name + ".wav")
            tmp = path.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(path)
            if len(records) % 500 == 0:
                print("read", len(records), flush=True)
    if records.keys() != set(stems):
        raise ValueError(f"Missing {len(stems) - len(records)} utterances")
    return records


def main(args):
    WORK.mkdir(exist_ok=True, parents=True)
    table, counts = load(args.fetch)
    print(counts, flush=True)
    if not args.audio:
        return
    archive = ensure(ARCHIVE, args.fetch)
    records = collect(archive, table, WORK / "audio")
    receipt = {"protocol": digest(PROTOCOL), "source": digest(Path(__file__)), "rows": records}
    dest = WORK / "samples.json"
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(receipt, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(dest)
    print(len(records), sum(r["samples"] for r in records.values()) / 24000, digest(dest), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--fetch", action="store_true")
    cli.add_argument("--audio", action="store_true")
    main(cli.parse_args())
