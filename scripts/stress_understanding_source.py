from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import urllib.parse
import urllib.request
import wave
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "out/stress_understanding"
REVISION = "cf2730d7d2a6276d91b7ecc7ccabeae03429b26d"
VIEWER = "https://datasets-server.huggingface.co/rows?dataset=slprl%2FStressTest&config=default&split=test"
COUNT = 218
MAX_BYTES = 135_000_000
MANIFEST = "18e99ac407d2ef70c3a687c0de796786c9fe3a56eb7810fd1c63c9a045267021"
TRANSCRIPTS = "948daa8ca5e34fcbe49a31eb06914bf653136779a5c271ce72624e39e76411ab"
ANNOTATIONS = "e139f8a248b81d6268abfdc9326473be0dfecd72598de8f932571fb969be471e"
APPLE = "https://raw.githubusercontent.com/apple-aiml-research/ml-speech-is-more-than-words/b6e82fd9a629e0ad9664871e31092f356fd5a8cb/data/"
CAST = "https://huggingface.co/datasets/slprl/CAST-benchmark/resolve/5678b4302418b62a5654a6d726991355002e5a68/data/test.jsonl"
WORDNET = (
    "https://github.com/globalwordnet/english-wordnet/releases/download/2025-edition/english-wordnet-2025.zip"
)
APPLE_TABLES = {
    "en_de.csv": "5f343559f771d2fa606879f744c2c44885e658122ef0049d97b5e3fe967ef4f5",
    "en_es.csv": "04b23a3b814dd5acfcdbb09a2214a34c966cc40a9a3585b24ff1854a8cc4f2ff",
    "en_ja.csv": "f0c848f7573f7dba22c6d0bf823a51645159a59562d823e33d1883ca98fae111",
}
RESOURCES = {
    **{name: (APPLE + name, fingerprint) for name, fingerprint in APPLE_TABLES.items()},
    "cast.jsonl": (CAST, "e90501fef23283ec32efc3da17af6795fd322134e2e34b4ff396c47a5b611b12"),
    "english-wordnet-2025.zip": (WORDNET, "73355e48f8117a24ca9ebc23ed75b35434e6cd21cc9dd3984e80aff5a5f63636"),
}


@dataclass(frozen=True)
class Question:
    id: str
    text: str
    options: tuple[str, str]
    label: int
    positions: tuple[int, ...]

    def __post_init__(self):
        n = len(self.text.split())
        if not n or len(self.options) != 2 or not all(s.strip() for s in self.options):
            raise ValueError("Incomplete question")
        if self.options[0].casefold() == self.options[1].casefold() or self.label not in (0, 1):
            raise ValueError("Ambiguous alternatives")
        if not self.positions or tuple(sorted(set(self.positions))) != self.positions:
            raise ValueError("Expected unique ordered positions")
        if any(type(i) is not int or not 0 <= i < n for i in self.positions):
            raise ValueError("Unbound occurrence")


def counterparts(questions):
    groups = defaultdict(list)
    for item in questions:
        groups[item.text, tuple(sorted(item.options))].append(item)
    pairs = {}
    for group in groups.values():
        if len(group) == 2:
            a, b = group
            if a.positions != b.positions and a.options[a.label] != b.options[b.label]:
                pairs[a.id] = b.id
                pairs[b.id] = a.id
    return pairs


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(rows):
    return "".join(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n" for x in rows).encode()


def atomic(path, data):
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_bytes(data)
    os.replace(temp, path)


def checked(path, digest):
    raw = path.read_bytes()
    if sha(raw) != digest:
        raise ValueError(f"Fingerprint mismatch for {path.name}")
    return raw


def resource(name, *, fetch=False):
    url, digest = RESOURCES[name]
    path = WORK / "download" / name
    if fetch and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=20) as response:
            raw = response.read(11_000_000)
        if sha(raw) != digest:
            raise ValueError(f"Unexpected release for {name}")
        atomic(path, raw)
    checked(path, digest)
    return path


def stress_test(folder=WORK, verify_audio=False):
    def load(name, digest):
        return map(json.loads, checked(folder / name, digest).splitlines())

    output = []
    for clip, neutral, gold in zip(
        load("manifest.jsonl", MANIFEST),
        load("neutral.jsonl", TRANSCRIPTS),
        load("evaluation/labels.jsonl", ANNOTATIONS),
        strict=True,
    ):
        if not clip["id"] == neutral["id"] == gold["id"] == clip["sha256"][:24]:
            raise ValueError("Broken row join")
        if verify_audio:
            check_wave(checked(ROOT / clip["path"], clip["sha256"]))
        output.append(
            Question(
                clip["id"], neutral["text"], tuple(gold["options"]), gold["label"], tuple(gold["positions"])
            )
        )
    return output


def apple_positions(text, marked):
    if marked.replace("*", "").casefold() != text.casefold() or marked.count("*") % 2:
        raise ValueError("Emphasis markup changed source words")
    spans = list(re.finditer(r"\*[^*]+\*", marked))
    return tuple(
        i
        for i, token in enumerate(re.finditer(r"\S+", marked))
        if any(span.start() < token.end() and token.start() < span.end() for span in spans)
    )


def matched(text, choices, masks):
    for i, positions in enumerate(masks):
        yield Question(sha(encode([text, i]))[:24], text, choices, i, positions)


def contraprost():
    seen = set()
    output = []
    for name in APPLE_TABLES:
        with resource(name).open(encoding="utf-8-sig", newline="") as source:
            for row in csv.DictReader(source):
                text = row["sentence"]
                if row["category"] != "Sentence Stress" or text.casefold() in seen:
                    continue
                seen.add(text.casefold())
                choices = row["meaning_1"], row["meaning_2"]
                masks = [apple_positions(text, row[f"prosody_{i}"]) for i in (1, 2)]
                output.extend(matched(text, choices, masks))
    return output


def cast():
    groups = defaultdict(list)
    for line in resource("cast.jsonl").read_text().splitlines():
        row = json.loads(line)
        if len(row["mask"]) != len(row["sentence"].split()):
            raise ValueError("Mismatched CAST annotation")
        positions = tuple(i for i, v in enumerate(row["mask"]) if v)
        if positions != (row["stressed_index"],):
            raise ValueError("Inconsistent CAST mask")
        groups[row["sentence"]].append((row["context"], positions))
    return [q for text, entries in groups.items() for q in matched(text, *zip(*entries, strict=True))]


def read_rows():
    for offset in range(0, COUNT, 100):
        n = min(100, COUNT - offset)
        with urllib.request.urlopen(f"{VIEWER}&offset={offset}&length={n}", timeout=15) as response:
            if response.headers.get("X-Revision") != REVISION:
                raise ValueError("Unexpected upstream revision")
            payload = json.loads(response.read(1_000_000))
        if payload["num_rows_total"] != COUNT or len(payload["rows"]) != n or payload["partial"]:
            raise ValueError("Incomplete source")
        for i, row in enumerate(payload["rows"], offset):
            if row["row_idx"] != i or row["truncated_cells"]:
                raise ValueError("Invalid source row")
            yield row["row"]


def validate(item):
    text = item["transcription"]
    choices = item["possible_answers"]
    mask = item["stress_pattern"]["binary"]
    gold = item["stress_pattern"]["indices"]
    if not isinstance(text, str) or not text.strip() or any(c in text for c in "*_<>[]"):
        raise ValueError("Expected unmarked source text")
    if (
        not isinstance(choices, list)
        or len(choices) != 2
        or any(not isinstance(x, str) or not x.strip() for x in choices)
        or len(set(choices)) != 2
    ):
        raise ValueError("Expected two distinct readings")
    if type(item["label"]) is not int or item["label"] not in (0, 1):
        raise ValueError("Expected index label")
    if (
        len(mask) != len(text.split())
        or any(v not in (0, 1) for v in mask)
        or not gold
        or [i for i, b in enumerate(mask) if b] != gold
    ):
        raise ValueError("Unable to bind original word occurrences")
    return {"options": choices, "label": item["label"], "positions": gold}


def check_wave(raw):
    if len(raw) > 3_000_000:
        raise ValueError("Unexpected file size")
    with wave.open(io.BytesIO(raw), "rb") as stream:
        if (
            stream.getnchannels() != 1
            or stream.getframerate() != 48000
            or stream.getsampwidth() != 2
            or not 0 < stream.getnframes() <= 48000 * 30
        ):
            raise ValueError(f"Unexpected PCM metadata {stream.getparams()}")
        if len(stream.readframes(stream.getnframes())) != stream.getnframes() * 2:
            raise ValueError("Truncated PCM")


def clip(item, folder, allowance):
    files = [i["src"] for i in item["audio"] if i["type"] == "audio/wav"]
    if len(files) != 1:
        raise ValueError("Expected one unmodified WAV rendition")
    url = files[0]
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or parsed.hostname != "datasets-server.huggingface.co":
        raise ValueError("Unexpected media source")
    key = sha((REVISION + item["interpretation_id"] + item["transcription_id"]).encode())
    ledger = folder / "cache" / key
    if ledger.exists():
        old = ledger.read_text().strip()
        if len(old) != 64 or any(c not in "0123456789abcdef" for c in old):
            raise ValueError("Invalid content fingerprint")
        raw = (folder / "audio" / (old[:24] + ".wav")).read_bytes()
        if sha(raw) != old:
            raise ValueError("Local file changed")
    else:
        if allowance < 3_000_000:
            raise ValueError("Download limit")
        with urllib.request.urlopen(url, timeout=15) as response:
            raw = response.read(3_000_001)
        check_wave(raw)
        atomic(folder / "audio" / (sha(raw)[:24] + ".wav"), raw)
        atomic(ledger, sha(raw).encode())
    check_wave(raw)
    checksum = sha(raw)
    identifier = checksum[:24]
    path = folder / "audio" / (identifier + ".wav")
    return {"id": identifier, "sha256": checksum, "path": str(path.relative_to(ROOT))}, len(raw)


def build(folder=WORK):
    for d in ("audio", "cache", "evaluation"):
        (folder / d).mkdir(parents=True, exist_ok=True)
    records = {}
    total = 0
    for ordinal, item in enumerate(read_rows(), 1):
        gold = validate(item)
        media, size = clip(item, folder, MAX_BYTES - total)
        identifier = media["id"]
        if identifier in records:
            raise ValueError("Ambiguous duplicate recording")
        total += size
        records[identifier] = (
            media,
            {"id": identifier, "text": item["transcription"]},
            {"id": identifier, **gold},
        )
        if ordinal % 25 == 0:
            print(ordinal, total, flush=True)
    if len(records) != COUNT:
        raise ValueError("Incomplete manifest")
    for filename, digest, rows in zip(
        ("manifest.jsonl", "neutral.jsonl", "evaluation/labels.jsonl"),
        (MANIFEST, TRANSCRIPTS, ANNOTATIONS),
        zip(*(records[k] for k in sorted(records)), strict=True),
        strict=True,
    ):
        data = encode(rows)
        if sha(data) != digest:
            raise ValueError(f"Source changed for {filename}")
        atomic(folder / filename, data)
        print(filename, len(rows), sha(data))
    print("wav_bytes", total)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fetch", action="store_true", help="Download StressTest WAV renditions")
    p.add_argument("--resources", action="store_true", help="Download text controls and Open English WordNet")
    p.add_argument("--verify", action="store_true", help="Check all local files and pair counts offline")
    args = p.parse_args()
    if args.fetch:
        build()
    if args.resources:
        for name in RESOURCES:
            print(resource(name, fetch=True))
    if args.verify:
        resource("english-wordnet-2025.zip")
        seen = set()
        for name, data, rows, pairs in [
            ("StressTest", stress_test(verify_audio=True), 218, 99),
            ("ContraProST", contraprost(), 1086, 543),
            ("CAST", cast(), 226, 113),
        ]:
            texts = {x.text.casefold() for x in data}
            if len(data) != rows or len(counterparts(data)) != 2 * pairs or seen & texts:
                raise ValueError(f"Unexpected holdout structure for {name}")
            if len({x.id for x in data}) != rows:
                raise ValueError(f"Duplicate IDs in {name}")
            seen.update(texts)
            print(name, len(data), len(texts), pairs)
    if not any(vars(args).values()):
        p.error("Specify --fetch, --resources or --verify")


if __name__ == "__main__":
    main()
