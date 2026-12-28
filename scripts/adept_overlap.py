from __future__ import annotations

import csv
import hashlib
import io
import re
from collections import Counter
from dataclasses import dataclass, field

from scripts.adept_inventory import LIMIT, audio, fingerprint, normalize
from scripts.reasoning_direct_store import ROOT, digest, parse, require, sha
from scripts.stress_understanding_source import APPLE_TABLES, RESOURCES

STRESS = ROOT / "out/stress_understanding"
ENCODER = ROOT / "out/encoder_v6"


def checked(path, expected, limit=48 * 2**20):
    require(path.resolve() == path and 0 < path.stat().st_size <= limit, "prior_scope")
    raw = path.read_bytes()
    require(sha(raw) == expected, "prior_digest")
    return raw


def compact(words):
    return sha("".join(c for c in words if c.isalnum()).encode())


@dataclass
class Bank:
    texts: set = field(default_factory=set)
    pcm: set = field(default_factory=set)
    flac: set = field(default_factory=set)
    counts: Counter = field(default_factory=Counter)

    def script(self, text):
        self.counts["scripts_with_repeats"] += 1
        self.texts.add(normalize(text))

    def clip(self, path, expected, *, expresso_source=False):
        try:
            raw = checked(path, expected, LIMIT)
        except FileNotFoundError:
            self.counts["audio_absent"] += 1
            return
        if raw.startswith(b"fLaC"):
            require(len(raw) >= 42 and raw[4] & 127 == 0 and int.from_bytes(raw[5:8], "big") == 34, "flac_header")
            if any(raw[26:42]):
                self.flac.add(raw[26:42].hex())
                self.counts["flac_streaminfo_md5_only"] += 1
            else:
                self.counts["compressed_audio_unchecked"] += 1
            return
        size = int.from_bytes(raw[4:8], "little") + 8
        if expresso_source and size < len(raw):
            require(raw[:4] == b"RIFF" and b"data" not in raw[size:], "legacy_container")
            try:
                value = audio(raw[:size])
            except ValueError:
                self.counts["legacy_invalid_unchecked"] += 1
                return
            self.counts["legacy_trailer"] += 1
        else:
            value = audio(raw)
        self.pcm.add(value.pcm)
        self.counts["pcm_compared"] += 1

    def compare(self, rows):
        forms = {fingerprint(t) for t in self.texts}
        squeezed = {compact(t) for t in self.texts}
        flac = [r for r in rows if self.flac and
                hashlib.md5(r.wave.payload, usedforsecurity=False).hexdigest() in self.flac]
        matches = {
            "exact": {fingerprint(r.text) for r in rows} & forms,
            "compact": {fingerprint(r.text) for r in rows if compact(r.text) in squeezed},
            "pcm": {fingerprint(r.text) for r in rows if r.wave.pcm in self.pcm},
            "flac": {fingerprint(r.text) for r in flac},
        }
        hits = set().union(*matches.values())
        report = {
            **self.counts,
            "scripts": len(forms),
            "exact_scripts": len(matches["exact"]),
            "compact_scripts": len(matches["compact"]),
            "pcm_hit_clips": sum(r.wave.pcm in self.pcm for r in rows),
            "flac_md5_hit_clips": len(flac),
            "overlap_scripts_any": len(hits),
            "text_set": digest(sorted(forms)),
            "pcm_set": digest(sorted(self.pcm)) if self.pcm else None,
            "flac_set": digest(sorted(self.flac)) if self.flac else None,
        }
        return report, hits


def public_speech(bank, folder, pins, count):
    clips = checked(folder / "manifest.jsonl", pins["manifest"])
    texts = checked(folder / "neutral.jsonl", pins["neutral"])
    keys = set()
    for line, item in zip(clips.splitlines(), texts.splitlines(), strict=True):
        clip, reference = parse(line), parse(item)
        key = clip["id"]
        require(key == reference["id"] == clip["sha256"][:24] and key not in keys, "prior_join")
        require(re.fullmatch("[0-9a-f]{24}", key), "prior_key")
        keys.add(key)
        bank.script(reference["text"])
        bank.clip(folder / "audio" / (key + ".wav"), clip["sha256"])
    require(len(keys) == count, "prior_count")


def text_only(bank, target):
    for name in (APPLE_TABLES if target == "contraprost" else ("cast.jsonl",)):
        raw = checked(STRESS / "download" / name, RESOURCES[name][1])
        if target == "contraprost":
            for record in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
                bank.script(record["sentence"])
        else:
            for line in raw.splitlines():
                bank.script(parse(line)["sentence"])


def expresso(bank, stamp):
    root = ENCODER / "expresso"
    for row in parse(checked(root / "sources.json", stamp)):
        require(re.fullmatch(r"ex0[1-4]_[a-z_]+_[0-9]{5}", row["id"]), "expresso_key")
        bank.script(row["text"].replace("*", ""))
        bank.clip(root / "clips" / (row["id"] + ".wav"), row["sha"], expresso_source=True)


def alignment(bank, stamp):
    for row in parse(checked(ENCODER / "alignment/clips.json", stamp))["rows"]:
        require(row["kind"] in ("ami", "expresso") and row["split"] in ("train", "validation"), "clock_scope")
        bank.script(" ".join(row["words"]))
        bank.counts["resampled_pcm_unchecked"] += 1


def libri(bank, pins, sizes):
    folder = ENCODER / "libri_prom"
    records = parse(checked(folder / "samples.json", pins["samples"]))["rows"]
    metadata = parse(checked(folder / "annotations.json", pins["annotations"]))
    seen = set()
    for worker in metadata.values():
        for row in worker["annotations"]:
            key = row["stem"]
            if key not in seen:
                bank.script(" ".join(t[0] for t in row["words"]))
                seen.add(key)
    require(seen == records.keys() and len(seen) == 3626, "libri_join")
    for stem, row in records.items():
        require(re.fullmatch(r"[0-9]+_[0-9]+_[0-9]{6}_[0-9]{6}", stem), "libri_key")
        if 2 * row["samples"] in sizes:
            bank.clip(folder / "audio" / (stem + ".wav"), row["sha256"])
        else:
            bank.counts["pcm_impossible_by_byte_length"] += 1


def iud(bank, pins):
    folder = ROOT / "out/policy_iud"
    path = folder / "source/instructions_ambiguous_with_ids.json"
    require(path.resolve() == path and path.stat().st_size < 2**20, "iud_scope")
    source = parse(path.read_bytes())
    words = {r["id"]: r["instruction"] for r in source}
    require(len(source) == len(words) == 35 and digest(words) == pins["words"], "iud_words")
    for text in words.values():
        bank.script(text)
    records = parse(checked(folder / "audio.json", pins["audio"]))
    require(len(records) == 1540, "iud_count")
    for row in records:
        bank.pcm.add(row["pcm"])
        bank.counts["pcm_from_manifest"] += 1


def review(rows, config):
    pins = config["prior_sha256"]
    known = set(config["published_example_sha256"])
    hits = known & {fingerprint(r.text) for r in rows}
    overlaps = {"paper": hits}
    summary = {"paper": {"demonstrated": len(known), "matched_scripts": len(hits)}}
    sizes = {len(r.wave.payload) for r in rows}
    readers = {
        "stress": (public_speech, STRESS, pins["stress"], 218),
        "epd": (public_speech, STRESS / "epd", pins["epd"], 550),
        "expresso": (expresso, pins["expresso"]),
        "alignment": (alignment, pins["alignment"]),
        "libri": (libri, pins["libri"], sizes),
        "iud": (iud, pins["iud"]),
        "contraprost": (text_only, "contraprost"),
        "cast": (text_only, "cast"),
    }
    for name, (load, *args) in readers.items():
        bank = Bank()
        try:
            load(bank, *args)
        except FileNotFoundError:
            bank.counts["source_incomplete"] += 1
        if name == "stress":
            require(bank.counts["pcm_compared"] == 218, "stress_required")
        summary[name], overlaps[name] = bank.compare(rows)
    return summary, overlaps
