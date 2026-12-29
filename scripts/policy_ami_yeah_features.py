from __future__ import annotations

import json
import math
import statistics
import sys
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from itertools import accumulate
from time import perf_counter_ns
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np

from scripts import policy_ami_yeah as study
from scripts.policy_ami_yeah import floor, require

sys.path.insert(0, str(floor.ROOT / "scripts"))
try:
    from reasoning_floor_context import HASH_WIDTH, NATIVE, POOL, STATE, coverage, history_hash
    from reasoning_floor_model import summarize
finally:
    sys.path.pop(0)

CENSUS = study.PLAN.with_name("join.host3.json")
GUIDE = floor.CACHE / "guided.npy"
EXPORT = floor.CACHE / "guided.json"
HISTORY = 30 * floor.CLOCK
SPANS = (160_000, 640_000, 2_560_000, floor.HISTORY)
DURATION = 5
SPEAKER = 8
CONTEXT = DURATION + SPEAKER + 2 * (len(SPANS) + 1) + 1 + HASH_WIDTH


def past_stats(words, onset):
    recent = [w for w in words if w.end > onset - HISTORY]
    if not recent:
        return (0, 0, 0, 1)
    duration = statistics.median(w.end - w.start for w in recent)
    return (len(recent), duration / floor.CLOCK, sum(w.text == "yeah" for w in recent) / len(recent), 0)


def activity(items, onset):
    latest = max((min(w.end, onset) for w in items if w.start < onset), default=onset - floor.HISTORY)
    return [(onset - latest) / floor.CLOCK, *(coverage(items, onset - span, onset) for span in SPANS)]


class History:
    def __init__(self, events):
        self.events = events
        self.starts = [w.start for w in events]
        self.latest = list(accumulate((w.end for w in events), max))
        self.words = sorted((w for w in events if w.text), key=lambda w: (w.end, w.start, w.text))
        self.ends = [w.end for w in self.words]

    def at(self, onset, speaker, point):
        stop = bisect_right(self.ends, onset)
        spoken = [[], []]
        for i in range(stop - 1, -1, -1):
            w = self.words[i]
            if w.end <= onset - HISTORY and min(map(len, spoken)) >= 8:
                break
            spoken[int(w.speaker != speaker)].append(w)
        history = [x for side in spoken for x in past_stats(side, onset)]
        words = [[w.text for w in reversed(side[:8])] for side in spoken]
        first = bisect_right(self.latest, onset - floor.HISTORY)
        final = bisect_left(self.starts, point.cut)
        own, partners = [], []
        for w in self.events[first:final]:
            (own if w.speaker == speaker else partners).append(w)
        length = point.cut - onset
        share = coverage(partners, onset, point.cut) if length else 0.0
        elapsed = math.log(max(length, 1) / floor.CLOCK)
        duration = [elapsed, elapsed**2, max(0, point.stop - point.first),
                    ((point.first - 1) * floor.FRAME - onset) / floor.FRAME,
                    (point.cut - point.stop * floor.FRAME) / floor.FRAME]
        return [*duration, *history, *activity(own, onset), *activity(partners, onset),
                share, *history_hash(*words)]


@dataclass(frozen=True, slots=True)
class Item:
    key: str
    meeting: str
    team: str
    speaker: str
    validation: bool
    start: int
    point: study.Prefix
    role: str | None

    @property
    def elapsed(self):
        return self.point.cut - self.start

    def pair_row(self):
        return self.key, self.meeting, self.speaker, self.point.overlap, self.elapsed, self.role

    def identity(self):
        return [self.key, self.meeting, self.team, self.speaker, self.validation, self.start,
                self.point.cut, self.point.first, self.point.stop, self.point.overlap, self.point.issue]


def annotations(archive, row, channels, *, scoring):
    part = row["part"]
    require(part in floor.PARTS and (part == "evaluation") == scoring, "wrong reference partition")
    if part == "fit":
        return study.fit_roles(archive, row, channels)
    require(scoring or row["split"] == "train", "unapproved calibration")
    mapping = {}
    for agent, keys in channels.items():
        name = f"{row['meeting']}.{agent}"
        data = archive.read(f"dialogueActs/{name}.dialog-act.xml")
        mapping.update(study.links(ElementTree.fromstring(data), keys, name))
    return mapping


def examples(archive, row, *, scoring=False):
    events, exact, channels = study.transcript(archive, row, Counter())
    blind = row["part"] == "evaluation" and not scoring
    labels = {} if blind else annotations(archive, row, channels, scoring=scoring)
    history = None if scoring else History(events)
    frames = row["ticks"] * 4
    for w, reason, points in study.anchors(events, exact, frames, row["samples"]):
        if reason != "admitted":
            continue
        for clock, point in points.items():
            item = Item(w.opaque, row["meeting"], row["team"], w.speaker, row["split"] == "validation",
                        w.start, point, None if blind else labels.get(w.key, "missing"))
            yield clock, item, history


def identity(items):
    checksum = sha256()
    for item in items:
        checksum.update(floor.line(item.identity()).encode())
    return checksum.hexdigest()


def donors(items):
    earlier = {}
    source = np.full(len(items), -1, dtype=np.int32)
    for i, item in enumerate(items):
        if item.point.issue is not None:
            continue
        bucket = item.meeting, item.speaker, item.point.overlap, item.elapsed // 40_000
        if bucket in earlier:
            j = earlier[bucket]
            require(items[j].point.cut <= item.start and items[j].start < item.start, "future donor")
            source[i] = j
        earlier[bucket] = i
    return source

def inventory(*, replay=False):
    spec = json.loads(study.PLAN.read_bytes())
    census = json.loads(CENSUS.read_bytes())
    proof = census["result"]
    require(census["ok"] and census["stage"] == "join" and proof["labels_opened"] == ["fit"]
            and not proof["frame_payload_reads"] and proof["protocol_sha256"] == floor.digest(study.PLAN),
            "wrong census")
    if replay:
        require(study.census() == proof, "membership differs from census")
    return spec, proof["parts"], study.partitions(spec)


def verify_export(spec, rows):
    require(floor.digest(EXPORT) == spec["sources"]["offset_export"], "changed export metadata")
    manifest = json.loads(EXPORT.read_bytes())
    require(manifest["windows_sha256"] == floor.digest(floor.INDEX)
            and manifest["features_sha256"] == floor.digest(GUIDE)
            and manifest["width"] == STATE, "unverified cached representation")
    provenance = {r["meeting"]: floor.digest(floor.frame_path(r["meeting"])) for r in rows}
    require(sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
            == manifest["frame_archive_sha256"], "changed recording features")
    windows = {}
    tick = 0
    with floor.INDEX.open("rb") as stream:
        for line in stream:
            row = json.loads(line)
            first, stop = row["start_frame"], row["end_frame"]
            key = row["id"]
            require(key not in windows and stop > first >= 0 and not (stop - first) % 4, "window extent")
            windows[key] = (row["split"], row["meeting"], first, stop, tick)
            tick += (stop - first) // 4
    require(len(windows) == manifest["rows"] and tick == manifest["ticks"], "wrong tick count")
    require({w[1] for w in windows.values()} == set(provenance), "changed meeting set")
    return manifest, windows


def header(source, manifest):
    require(np.lib.format.read_magic(source) == (1, 0), "guided archive version")
    shape, fortran, dtype = np.lib.format.read_array_header_1_0(source)
    start = source.tell()
    require(shape == (manifest["ticks"], STATE) and not fortran and dtype == np.dtype("<f2")
            and GUIDE.stat().st_size == start + manifest["ticks"] * STATE * 2, "guided layout")
    return start


def read_block(source, start, first, stop, width):
    require(0 <= first < stop, "empty block")
    source.seek(start + first * width * 2)
    values = np.frombuffer(source.read((stop - first) * width * 2), dtype="<f2")
    require(values.size == (stop - first) * width and np.isfinite(values).all(), "bad frame block")
    return values.reshape(-1, width).astype(np.float32)


def aligned(item, part, window):
    split, meeting, first, stop, tick = window
    require(part == split and meeting == item.meeting and stop == item.point.stop
            and 0 <= first - item.point.first < 4 and 0 < stop - first <= 64
            and not (stop - first) % 4, "misaligned cached window")
    return first - item.point.first, tick, tick + (stop - first) // 4


def projection(chunks):
    count = 0
    total = np.zeros(STATE, dtype=np.float64)
    gram = np.zeros((STATE, STATE), dtype=np.float64)
    for values in chunks:
        require(values.ndim == 2 and values.shape[1] == STATE, "guided projection width")
        values = values.astype(np.float64, copy=False)
        total += values.sum(0)
        gram += values.T @ values
        count += len(values)
    require(count > NATIVE, "insufficient training ticks")
    center = total / count
    eigenvalues, axes = np.linalg.eigh(gram / count - np.outer(center, center))
    basis = axes[:, ::-1][:, :NATIVE].copy()
    peaks = np.argmax(np.abs(basis), axis=0)
    basis *= np.sign(basis[peaks, np.arange(NATIVE)])
    require(eigenvalues[-NATIVE] > 0 and np.isfinite(basis).all(), "degenerate projection")
    ratio = eigenvalues[-NATIVE:].sum() / eigenvalues.sum()
    return center.astype(np.float32), basis.astype(np.float32), float(ratio), count


class Table:
    def __init__(self, n, clock, *, metadata_only=False):
        self.items = []
        self.clock = clock
        width = CONTEXT + POOL * (3 if clock == "offset" else 1)
        self.x = None if metadata_only else np.zeros((n, width), np.float32)
        self.matched = np.zeros(n, bool)
        self.hidden = {}
        self.extract_ns = []

    def add(self, item, history, source, start, part, windows):
        tic = perf_counter_ns()
        i = len(self.items)
        self.items.append(item)
        row = self.x[i]
        point = item.point
        row[:CONTEXT] = history.at(item.start, item.speaker, point)
        if point.issue is None:
            raw = read_block(source, start, point.first, point.stop, NATIVE)
            summarize(raw, row[CONTEXT:CONTEXT + POOL])
            if self.clock == "offset" and item.key in windows:
                delta, first, stop = aligned(item, part, windows[item.key])
                summarize(raw[delta:], row[CONTEXT + POOL:CONTEXT + 2 * POOL])
                self.matched[i] = True
                self.hidden[i] = first, stop
        self.extract_ns.append(perf_counter_ns() - tic)

    def complete(self, counts, part):
        require(len(self.items) == len(self.matched) == len({item.key for item in self.items}), "lost trigger")
        self.valid = np.array([item.point.issue is None for item in self.items])
        self.donor = donors(self.items)
        require(self.valid.sum() == counts[self.clock + "_usable"], "support changed")
        require(self.matched.sum() == (counts["guided_usable"] if self.clock == "offset" else 0),
                "cached support changed")
        require(all((item.role is None) == (part == "evaluation") for item in self.items), "unsealed references")
        if part == "fit":
            labels = Counter(item.role for item in self.items)
            require(all(counts[self.clock + "_fit_" + role] == count for role, count in labels.items()),
                    "fit role counts changed")
        require(self.x is None or np.isfinite(self.x).all(), "invalid design")

    def coverage(self):
        return {"identity": identity(self.items), "n": len(self.items), "valid": int(self.valid.sum()),
                "matched": int(self.matched.sum()), "donors": int((self.donor >= 0).sum()),
                "donor_sha256": sha256(self.donor.astype("<i4").tobytes()).hexdigest()}


def fit_ticks(table, source, offset):
    queue, count = [], 0
    for i, (start, stop) in table.hidden.items():
        role = table.items[i].role
        require(role is not None, "held projection")
        if role not in study.ROLES:
            continue
        queue.append(read_block(source, offset, start, stop, STATE))
        count += stop - start
        if count >= 512:
            yield np.vstack(queue)
            queue, count = [], 0
    if queue:
        yield np.vstack(queue)


def extract(part, rows, facts, windows, source, offset, axes=None):
    counts = facts[part]["counts"]
    require((part == "fit") == (axes is None), "frozen basis required")
    tables = {clock: Table(counts[clock + "_anchors"], clock) for clock in study.CLOCKS}
    with ZipFile(floor.ARCHIVE) as archive:
        for row in rows:
            if row["part"] != part:
                continue
            with floor.frame_path(row["meeting"]).open("rb") as raw:
                start = floor.frame_offset(raw, row["ticks"])
                for clock, item, history in examples(archive, row):
                    tables[clock].add(item, history, raw, start, part, windows)
    for table in tables.values():
        table.complete(counts, part)
    table = tables["offset"]
    if axes is None:
        axes = projection(fit_ticks(table, source, offset))
    center, basis, _, _ = axes
    for i, (first, stop) in table.hidden.items():
        block = read_block(source, offset, first, stop, STATE)
        summarize((block - center) @ basis, table.x[i, -POOL:])
    require(np.isfinite(table.x).all(), "nonfinite projected features")
    return tables, axes
