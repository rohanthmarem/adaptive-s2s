from __future__ import annotations

import resource
import wave
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch
from zipfile import ZipFile

import decode_live_asr_panel as ami

from .. import sources
from ..cadence import cohort
from ..cadence.schedule import PACKET, RATE
from ..cadence_feasibility import eligibility, inventory
from .protocol import CENSUS, DESIGN, LABELS, LOCK, PANEL, PREPARE, ROOT, source

PAIR = DESIGN["pairing"]
TARGET = DESIGN["panel"]
STRICT = CENSUS["ami"]["capacity"]["gap608"]["witness"]
ORIGINAL_LOAD = cohort.load


def allocation(rows):
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate candidate")
    seat = PAIR["block_counts"]
    groups = defaultdict(list)
    for row in rows:
        groups[row["kind"], row["meeting"][:2]].append(row)
    if set(groups) != {(k, site) for k, sites in seat["A"].items() for site in sites}:
        raise ValueError("Missing or unexpected site and duration stratum")
    seed = PAIR["seed"]
    blocks = [[], []]
    for (kind, site), members in groups.items():
        a, b = [seat[label][kind][site] for label in LABELS]
        if len(members) != a + b or abs(a - b) > 1:
            raise ValueError("Wrong number of site and duration seats")
        members.sort(key=lambda r: (r["samples"], r["id"]))
        if a != b:
            blocks[int(a < b)].append(members.pop(len(members) // 2))
        for first, second in zip(members[::2], members[1::2], strict=True):
            bit = int(eligibility.digest([seed, "pair", first["id"], second["id"]])[-1], 16) % 2
            blocks[bit].append(first)
            blocks[1 - bit].append(second)
    result = []
    for block, members in enumerate(blocks):
        def order(row):
            return eligibility.digest([seed, "order", LABELS[block], row["id"]]), row["id"]

        result.extend(r | {"block": block} for r in sorted(members, key=order))
    return result


def validate(rows):
    if (
        eligibility.digest(sorted(r["id"] for r in rows)) != TARGET["sorted_ids_sha256"]
        or rows != allocation(rows) or len({r["pcm"] for r in rows}) != len(rows)
        or eligibility.overlap_count(rows)
    ):
        raise ValueError("Changed panel identity, order or overlap")
    speakers = []
    for block, label in enumerate(LABELS):
        sub = [r for r in rows if r["block"] == block]
        speakers.append({r["speaker"] for r in sub})
        for kind, counts in PAIR["block_counts"][label].items():
            group = [r for r in sub if r["kind"] == kind]
            if (
                len(group) != PAIR["slots_per_block"][kind]["count"]
                or Counter(r["meeting"][:2] for r in group) != counts
            ):
                raise ValueError("Changed duration or site mix")
    for r in rows:
        if (
            r["id"] != cohort.key(r["meeting"], r["start"], r["stop"])
            or r["samples"] != r["stop"] - r["start"] or r["samples"] % PACKET
            or cohort.category(r["words"][-1][2] - r["words"][0][1], len(r["words"])) != r["kind"]
        ):
            raise ValueError("Changed candidate timestamps")
    totals = {
        "windows": len(rows), "words": sum(len(r["words"]) for r in rows),
        "speakers": len(set.union(*speakers)), "recordings": len({r["recording"] for r in rows}),
    }
    samples = sum(r["samples"] for r in rows)
    if samples != TARGET["samples_per_arm"] or any(v != TARGET["expected"][k] for k, v in totals.items()):
        raise ValueError("Changed paired denominator")
    return totals | {
        "samples": samples, "shared_block_speakers": len(set.intersection(*speakers)),
        "panel_sha256": source.digest(PANEL), "pcm_order_sha256": eligibility.digest([r["pcm"] for r in rows]),
        "block_samples": [sum(r["samples"] for r in rows if r["block"] == i) for i in range(len(LABELS))],
    }


def load():
    path = ROOT / "prepare.json"
    if path.exists() and source.digest(PANEL) != source.read(path)["data"]["panel_sha256"]:
        raise ValueError("Changed sealed reference words or PCM times")
    return ORIGINAL_LOAD()


def extract(manifest):
    catalog = source.read(Path(TARGET["private_catalog"]))["ami"]
    ids = catalog["witness_ids"]["gap608"]
    if eligibility.digest(ids) != TARGET["sorted_ids_sha256"]:
        raise ValueError("Unexpected selected identifiers")
    selected = {r["id"]: r for r in catalog["inventory"] if r["id"] in ids}
    if eligibility.summarize(list(selected.values())) != STRICT:
        raise ValueError("Changed metadata witness")
    inputs = inventory.Inputs()
    excluded, files, actors, tracks, audit = inventory.history(
        inputs, manifest, source.read(LOCK)["files"], lambda _: None
    )
    if audit != CENSUS["ami"]["audit"] or any(
        inventory.overlap(selected.values(), intervals) != DESIGN["basis"]["exposure"][name]
        for name, intervals in tracks.items()
    ):
        raise ValueError("Changed ASR, timing or pretraining exposure")
    recordings = {r["recording"] for r in selected.values()}
    train = {
        name: r for name, r in manifest.items() if r["split"] == "train" and r["audio_sha256"] in recordings
    }
    if len(train) != len(recordings) or set(train) & excluded or recordings & files:
        raise ValueError("Invalid or previously measured source")
    rows = []
    with ZipFile(ami.MANUAL) as bank:
        for name, meeting in sorted(train.items()):
            events = ami.events(inventory.ArchivedWords(bank, meeting), meeting)
            cuts = [r for r in cohort.candidates(events, meeting) if r["id"] in selected]
            info = eligibility.describe(cuts, events, meeting["audio_sha256"], name[:2], "ami")
            for cut, descriptor in zip(cuts, info, strict=True):
                if (
                    descriptor != selected.pop(cut["id"]) or cut["speaker"] in actors
                    or descriptor["preceding_gap"] < 19 * PACKET
                ):
                    raise ValueError("Changed selected interval or participant")
                rows.append(cut | {"recording": descriptor["recording"]})
    if selected:
        raise ValueError("Missing selected intervals")
    return allocation(rows), train


def audit(rows, meetings):
    previous = {r["pcm"] for r in source.read(sources.TARGET).values()}
    fingerprint = sources.fingerprint
    seen = set()

    def checked_recording(path):
        record = fingerprint(path)
        identity = record["pcm"]
        if identity in previous or identity in seen:
            raise ValueError("Recording PCM alias")
        seen.add(identity)
        return record

    with patch.object(sources, "fingerprint", checked_recording):
        coverage = cohort.audit(rows, meetings)
    links = {
        "prior_asr": "earlier_asr", "gamma_timing_train": "timing_fit",
        "gamma_timing_validation": "timing_selection", "gamma_ssl": "gamma232_ssl",
    }
    for key, group in links.items():
        entry = coverage[group]
        reference = DESIGN["basis"]["exposure"][key]
        if (
            entry["shared_actors"] != reference["shared_speakers"]
            or entry["same_recording_meetings"] != reference["shared_recordings"]
            or entry["overlapping_clips"] != reference["overlapping_windows"]
            or entry["overlapping_samples"] != round(reference["overlapping_s"] * RATE)
        ):
            raise ValueError("Different measured PCM coverage")
    if len(seen) != len(meetings):
        raise ValueError("Incomplete recording audit")
    return coverage


def worker():
    begin, cpu = perf_counter(), process_time()
    if source.digest(ami.MANUAL) != cohort.MANUAL_SHA:
        raise ValueError("Changed AMI manual archive")
    manifest = {r["meeting"]: r for r in source.read(ami.SPEAKERS)}
    rows, meetings = extract(manifest)
    coverage = audit(rows, meetings)
    previous = {r["pcm"] for v in source.read(ami.DATA)["panels"].values() for r in v["rows"]}
    for row in rows:
        with wave.open(str(cohort.path(row["meeting"]))) as stream:
            if (
                (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (RATE, 1, 2)
                or stream.getnframes() != meetings[row["meeting"]]["samples"]
            ):
                raise ValueError("Changed source geometry")
            stream.setpos(row["start"])
            pcm = stream.readframes(row["samples"])
        row["pcm"] = source.sha(pcm)
        if len(pcm) != row["samples"] * 2 or row["pcm"] in previous:
            raise ValueError("Truncated or previously measured waveform")
        previous.add(row["pcm"])
        with (PREPARE / (row["id"] + ".pcm")).open("xb") as file:
            file.write(pcm)
    source.freeze(PANEL, rows)
    return validate(rows) | {
        "exposure": coverage, "payload_bytes": 0, "manual_sha256": cohort.MANUAL_SHA,
        "ids_sha256": TARGET["sorted_ids_sha256"], "wall_s": perf_counter() - begin,
        "cpu_s": process_time() - cpu, "peak": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
