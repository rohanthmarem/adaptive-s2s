from __future__ import annotations

import json
import wave
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import groupby
from zipfile import ZipFile

import numpy as np

from scripts import policy_ami_yeah as study
from scripts import policy_ami_yeah_features as data
from scripts import policy_ami_yeah_headers as headers
from scripts.policy_ami_yeah import floor, require

PROPOSAL = study.PLAN.with_name("deep_voice_proposal.json")
AUDIO = floor.SCENES / "audio_samples"
LIMIT = 0.002


@dataclass(frozen=True, slots=True)
class Window:
    item: data.Item
    part: str
    reason: str
    first: int
    tick: int
    complete: bool

    @property
    def ticks(self):
        return 0 if self.first < 0 else (self.item.point.stop - self.first) // 4

    def identity(self):
        return [self.item.key, self.part, self.reason, self.first, self.item.point.stop, self.tick,
                self.ticks, self.complete]


def recording(name):
    path = AUDIO / f"{name}.Mix-Headset.wav"
    require(path.parent == AUDIO and not path.is_symlink(), "invalid recording path")
    return path


def statuses(rows, target):
    require(headers.inventory() == target, "header membership changed")
    digest = sha256()
    valid = defaultdict(list)
    found = {}
    for row in rows:
        meeting = row["meeting"]
        status = headers.classify(recording(meeting), row["samples"])
        require(status in ("absent", "not_mono", "header_ok") and meeting not in found, "unexpected header")
        digest.update(floor.line([row["part"], meeting, row["samples"], status]).encode())
        valid[row["team"]].append(status == "header_ok")
        found[meeting] = status
    require(digest.hexdigest() == target["status_sha256"], "unstable header membership")
    return found, {team for team, good in valid.items() if all(good)}


def select(item, part, header, complete, prior):
    require(item.role is None, "labelled input at export")
    first = tick = -1
    if item.point.issue is not None:
        reason = "original_offset_issue"
    elif item.key not in prior:
        reason = "no_complete_legacy_offset_window"
    else:
        source = prior[item.key]
        data.aligned(item, part, source)
        first, tick = source[2], source[4]
        reason = {"header_ok": "eligible", "absent": "header_absent", "not_mono": "header_not_mono"}[header]
    return Window(item, part, reason, first, tick, item.team in complete)


class Words:
    def __init__(self, archive):
        self.archive = archive

    def read(self, name):
        require(name.startswith("words/") and name.endswith(".words.xml") and ".." not in name,
                "non-transcript request in export")
        return self.archive.read(name)


def membership(rows, facts, prior, availability, complete):
    seen = set()
    result = {}
    with ZipFile(floor.ARCHIVE) as z, floor.INDEX.open("rb") as stream:
        archive = Words(z)
        for part, group in groupby(rows, key=lambda row: row["part"]):
            digest = sha256()
            result[part] = batch = []
            for row in group:
                events, exact, _ = study.transcript(archive, row, Counter())
                cached = study.replay(row, events, stream)
                for word, reason, points in study.anchors(events, exact, row["ticks"] * 4, row["samples"]):
                    key = word.opaque
                    require(key not in seen, "duplicate trigger")
                    seen.add(key)
                    binding = [key, row["meeting"], row["team"], word.speaker, word.start, reason]
                    digest.update(floor.line(binding).encode())
                    if reason != "admitted":
                        continue
                    for clock, p in points.items():
                        digest.update(floor.line([key, clock, p.cut, p.first, p.stop, p.overlap, p.issue]).encode())
                    item = data.Item(key, row["meeting"], row["team"], word.speaker, row["split"] == "validation",
                                     word.start, points["offset"], None)
                    require((word.key in cached) == (key in prior), "legacy identity changed")
                    batch.append(select(item, part, availability[item.meeting], complete, prior))
            require(digest.hexdigest() == facts[part]["membership_sha256"], "trigger digest changed")
        require(not stream.read(1) and tuple(result) == floor.PARTS, "unverified legacy index")
    return result


def coverage(windows):
    require(len({w.item.key for w in windows}) == len(windows)
            and all(w.item.role is None for w in windows), "repeated or labelled window")
    eligible = [w for w in windows if w.reason == "eligible"]
    represented = [w.item for w in eligible]
    lengths = Counter(w.ticks for w in eligible)
    return {
        "n": len(windows), "eligible": len(eligible), "pre_header": sum(w.first >= 0 for w in windows),
        "identity": data.identity([w.item for w in windows]),
        "window_sha256": floor.sha("".join(floor.line(w.identity()) for w in windows)),
        "reasons": dict(Counter(w.reason for w in windows)),
        "meetings": len({i.meeting for i in represented}), "teams": len({i.team for i in represented}),
        "speakers": len({i.speaker for i in represented}),
        "complete_teams": len({w.item.team for w in eligible if w.complete}),
        "overlap": sum(int(i.point.overlap) for i in represented),
        "ticks": sum(w.ticks for w in eligible),
        "length_histogram": {str(k): lengths[k] for k in sorted(lengths)},
    }


def cohort():
    spec, facts, rows = data.inventory()
    expected = json.loads(PROPOSAL.read_bytes())["eligibility"]
    availability, complete = statuses(rows, expected["replay"])
    manifest, prior = data.verify_export(spec, rows)
    panels = membership(rows, facts, prior, availability, complete)
    summary = {part: coverage(windows) for part, windows in panels.items()}
    for part, counts in summary.items():
        require(counts["n"] == expected["original_denominators"][part]
                and counts["pre_header"] == expected["pre_header_eligible"][part], "changed support")
    return rows, manifest, prior, panels, summary


def samples(stream, window):
    require(window.reason == "eligible" and 1 <= window.ticks <= 16
            and window.item.point.stop - window.first == window.ticks * 4, "unsupported audio")
    stream.setpos(320 * window.first)
    raw = stream.readframes(1280 * window.ticks)
    require(len(raw) == 2560 * window.ticks, "incomplete audio")
    return raw


def waveform(raw):
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / np.float32(32768)


def mel_bank():
    hz = np.linspace(0, 8_000, 513)
    edges = 700 * np.expm1(np.linspace(0, np.log1p(8_000 / 700), 34))
    left = (hz[:, None] - edges[:-2]) / (edges[1:-1] - edges[:-2])
    right = (edges[2:] - hz[:, None]) / (edges[2:] - edges[1:-1])
    bands = np.maximum(0, np.minimum(left, right))
    return (bands / bands.sum(0)).astype(np.float32)


MEL = mel_bank()
TAPER = np.hanning(640).astype(np.float32)


def spectrum(x):
    require(x.ndim == 1 and x.dtype == np.float32 and len(x) >= 1280 and len(x) % 1280 == 0,
            "invalid four-frame PCM")
    frames = np.lib.stride_tricks.sliding_window_view(x, 640)[::320]
    fft = np.fft.rfft(frames * TAPER, n=1024, axis=1)
    power = (fft.real * fft.real + fft.imag * fft.imag).astype(np.float32)
    return (10.0 * np.log10(np.maximum(1e-12, power @ MEL))).astype(np.float32)


def alignment(db, native):
    require(native.ndim == 2 and native.shape[1] == 42 and db.shape == (len(native), 32) and len(db)
            and np.isfinite(db).all() and np.isfinite(native).all(), "invalid native comparison")
    db = db.astype(np.float64)
    reference = native[:, :32].astype(np.float64)
    normalized = db / 15
    minimum = np.where(reference - LIMIT <= -4, -np.inf, reference - LIMIT - normalized).max(axis=1)
    maximum = np.where(reference + LIMIT >= 4, np.inf, reference + LIMIT - normalized).min(axis=1)
    require((np.abs(reference) <= 4).all() and (minimum <= maximum).all(), "spectrum does not align")
    tilt = np.clip((db[:, 16:].mean(axis=1) - db[:, :8].mean(axis=1)) / 20, -4, 4)
    gap = float(np.max(np.abs(tilt - native[:, 38])))
    require(gap <= LIMIT, "spectral tilt does not align")
    return gap


def scan(rows, panels, spectrum):
    expected = {r["meeting"]: r for r in rows}
    ordered = sha256()
    extent = count = 0
    tilt_gap = 0.0
    digests = {}
    for part in floor.PARTS:
        selected = (w for w in panels[part] if w.reason == "eligible")
        for meeting, group in groupby(selected, key=lambda w: w.item.meeting):
            row = expected[meeting]
            path = recording(meeting)
            require(headers.classify(path, row["samples"]) == "header_ok", "unavailable recording")
            with wave.open(str(path), "rb") as pcm, floor.frame_path(meeting).open("rb") as raw:
                offset = floor.frame_offset(raw, row["ticks"])
                for window in group:
                    block = samples(pcm, window)
                    key = window.item.key
                    require(key not in digests and row["part"] == part, "duplicate audio")
                    digests[key] = sha256(block).hexdigest()
                    ordered.update(floor.line([*window.identity(), digests[key]]).encode())
                    native = data.read_block(raw, offset, window.first + 1, window.item.point.stop, 42)
                    tilt_gap = max(tilt_gap, alignment(spectrum(waveform(block)), native))
                    extent += len(block)
                    count += len(native)
    return digests, {"windows": len(digests), "ordered_pcm_sha256": ordered.hexdigest(),
                     "aligned_frames": count, "bytes": extent, "max_tilt_error": tilt_gap}


def fingerprint(panels, digests):
    lines = []
    keys = set()
    for part in floor.PARTS:
        for window in panels[part]:
            key = window.item.key
            digest = None
            if window.reason == "eligible":
                require(key not in keys and key in digests, "missing or repeated audio fingerprint")
                digest = digests[key]
                require(len(digest) == 64 and all(c in "0123456789abcdef" for c in digest), "invalid audio fingerprint")
                keys.add(key)
            lines.append(floor.line([*window.identity(), digest]))
    require(keys == set(digests), "unexpected audio fingerprint")
    return "".join(lines).encode()


def save_manifest(path, panels, digests):
    payload = fingerprint(panels, digests)
    with path.open("xb") as fp:
        fp.write(payload)
    require(floor.digest(path) == sha256(payload).hexdigest(), "failed to persist exact order")
    return floor.digest(path)


def load_manifest(path, panels, expected):
    require(not path.is_symlink() and path.is_file() and floor.digest(path) == expected, "changed manifest")
    digest = {}
    with path.open("rb") as fp:
        for line in fp:
            key, *_, checksum = json.loads(line)
            if checksum is not None:
                digest[key] = checksum
    require(fingerprint(panels, digest) == path.read_bytes(), "changed support or order")
    return digest


def fetch(rows, windows, digests):
    index = {row["meeting"]: row for row in rows}
    waves = []
    for meeting, group in groupby(windows, key=lambda w: w.item.meeting):
        path = recording(meeting)
        row = index[meeting]
        require(headers.classify(path, row["samples"]) == "header_ok", "changed input recording")
        with wave.open(str(path), "rb") as fp:
            for window in group:
                raw = samples(fp, window)
                require(window.part == row["part"] and sha256(raw).hexdigest() == digests[window.item.key],
                        "changed waveform or partition")
                waves.append(waveform(raw))
    return waves
