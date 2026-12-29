from __future__ import annotations

import hashlib
import os
import re
import wave
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from scripts import decode_d18_meta as meta
from scripts.decode_d18_launch import CATALOG, CENSUS, ROOT, locked, parse, sha
from scripts.decode_d18_pilot_guard import require
from scripts.decode_d18_shadow_contract import Panel, digest, fingerprint

GAMMA = CENSUS.parent.parent
LOCK = GAMMA / "cadence_paired/registration.json"
WITNESS = GAMMA / "cadence_paired_exploratory/prepare.json"
PREVIOUS = CATALOG.parent.parent / "cadence_paired_exploratory/prepare/panel.json"
MANIFEST = Path("data/conversation/manifest.json")
RATE = 16000


class Scope:
    def __init__(self, stage):
        self.stage = stage
        self.waves = set()
        self.catalog_opens = 0
        self.turns = set()
        self.metadata = {p.absolute() for p in (
            CATALOG, PREVIOUS, MANIFEST, MANIFEST.parent / "ami_scenario/manifest.json",
            MANIFEST.parent / "ami_public_manual_1.6.2.zip", Path("out/encoder_v6/alignment/clips.json"),
            Path("out/encoder_v6/extended/shards/ssl.json"),
        )}

    def allow_timing(self, path):
        require(self.stage == "preparation" and path.parent == MANIFEST.parent / "ami_scenario/turns"
                and path.suffix == ".jsonl", "timing")
        self.turns.add(path.absolute())

    def allow_wave(self, path):
        require(self.stage != "synthetic", "synthetic_wave")
        path = Path(path)
        require(path.parent == MANIFEST.parent / "audio"
                and re.fullmatch(r"(EN|IN)[a-zA-Z0-9]+\.Mix-Headset\.wav", path.name), "training_audio")
        self.waves.add(path.absolute())

    def __call__(self, event, args):
        if event in ("socket.connect", "socket.bind", "socket.sendto", "socket.getaddrinfo"):
            raise PermissionError("offline")
        if self.stage != "measurement":
            require(event not in ("subprocess.Popen", "os.fork", "os.system", "os.posix_spawn"), "subprocess")
            if event == "import":
                require(args[0].split(".")[0] not in {"torch", "mlx", "onnxruntime", "transformers", "ctranslate2"},
                        "inference")
        if event not in ("open", "os.listdir", "os.scandir") or not args or not isinstance(args[0], (str, bytes)):
            return
        path = Path(os.fsdecode(args[0])).absolute()
        name = str(path).casefold().replace("_", "").replace("-", "")
        require(not any(term in name for term in ("maptask", "hcrc", "icsi")), "corpus")
        if self.stage == "synthetic":
            require(not any(path.is_relative_to(Path(p).absolute()) for p in ("out", "data")), "synthetic_data")
        if event != "open":
            return
        write = args[2] & (os.O_RDWR | os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
        if self.stage != "measurement":
            require(not write, "write")
            require(path.suffix.lower() not in {".onnx", ".npz", ".npy", ".pt", ".bin", ".safetensors"}, "weights")
        if self.stage == "preparation" and any(path.is_relative_to(Path(p).absolute()) for p in ("out", "data")):
            require(path in self.waves or path in self.metadata or path in self.turns, "private_scope")
        if path.suffix.lower() in {".wav", ".flac", ".mp3", ".pcm", ".f32", ".m4a"}:
            require(path in self.waves and not write, "audio")
        if path == CATALOG.absolute():
            self.catalog_opens += 1
            require(self.catalog_opens == 1, "catalog")


def signed(path, pin):
    require(path.absolute() == path.resolve(strict=True) and path.stat().st_size <= 32 * 2**20, "metadata_path")
    raw = path.read_bytes()
    require(sha(raw) == pin, "metadata_pin")
    return raw


def train_only(rows, selected):
    manifest = {row["meeting"]: row for row in rows}
    require(len(rows) == len(manifest), "duplicate_meeting")
    avoid = {s for row in rows if row["split"] != "train" for s in row["speakers"].values()}
    sources = {entry["recording"] for entry in selected}
    chosen = {}
    for name, row in manifest.items():
        file_id = row["audio_sha256"]
        if file_id not in sources:
            continue
        require(row["split"] == "train" and re.fullmatch(r"(EN|IN)[a-zA-Z0-9]+", name), "not_train")
        require(file_id not in chosen and not avoid.intersection(row["speakers"].values()), "source_alias")
        chosen[file_id] = row
    require(set(chosen) == sources, "absent_recording")
    for entry in selected:
        info = chosen[entry["recording"]]
        require(entry["site"] == info["meeting"][:2] and 0 <= entry["start"] < entry["stop"] <= info["samples"],
                "geometry")
        require(entry["actor"] in {digest(["ami", s]) for s in info["speakers"].values()}, "actor")
    return manifest, {row["meeting"]: row for row in chosen.values()}


def witness_hashes(data, expected):
    values = [s.decode("ascii") for s in re.findall(rb'"pcm"\s*:\s*"([a-f0-9]{64})"', data)]
    require(len(values) == len(set(values)) == 36 and digest(values) == expected, "witness")
    return set(values)


def recording(row, record, known):
    require(record["sha256"] == row["audio_sha256"] and record["channels"] == 1
            and record["frames"] == row["samples"], "recording")
    require(fingerprint(record["pcm"]) and record["pcm"] not in known, "recording_alias")
    known.add(record["pcm"])


def coverage(rows, intervals):
    sources = defaultdict(list)
    people = set()
    for file_id, first, stop, actors in intervals:
        require(0 <= first < stop, "interval")
        sources[file_id].append((first, stop))
        people.update(digest(["ami", speaker]) for speaker in actors)
    covered = []
    samples = 0
    for row in rows:
        start, end = row["start"], row["stop"]
        count = 0
        for left, right in sorted(sources.get(row["recording"], ())):
            if right <= start or left >= end:
                continue
            count += min(end, right) - max(start, left)
            start = min(end, right)
            if start == end:
                break
        if count:
            covered.append(row)
            samples += count
    return {
        "shared_speakers": len({r["actor"] for r in rows} & people),
        "shared_recordings": len({r["recording"] for r in rows} & sources.keys()),
        "overlapping_windows": len(covered),
        "overlapping_recordings": len({r["recording"] for r in covered}),
        "overlapping_actors": len({r["actor"] for r in covered}),
        "overlapping_samples": samples, "overlapping_s": samples / RATE,
    }


def block_seal(block, rows, signals):
    hashes = [sha(raw) for raw in signals]
    require(len(rows) == len(hashes) == len(set(hashes)), "duplicate_pcm")
    return digest([block, [(row["id"], pcm) for row, pcm in zip(rows, hashes, strict=True)]])


def select(study, proposal):
    selection = proposal["selection"]
    census = parse(signed(CENSUS, selection["census_sha256"]))
    catalog = parse(signed(CATALOG, selection["catalog_sha256"]))
    report = parse(locked(ROOT / "metadata.result.json", study["upstream"]["metadata_result_sha256"]))
    require(meta.evaluate(catalog, census, selection) == report["counts"], "selection")
    panel = Panel.from_receipt(report)
    rows, prior = meta.inventory(catalog, census["ami"]["capacity"])
    disjoint = meta.cuts.best_intervals([r for r in rows if r["preceding_gap"] >= 19 * 512])
    blocks = meta.allocate([r for r in disjoint if r["id"] not in prior], selection)
    selected = blocks["A"] + blocks["B"]
    require(digest([r["id"] for r in selected]) == panel.ordered == study["panel"]["ordered_ids_sha256"], "order")
    for i, key in enumerate(meta.BLOCKS):
        require(digest([r["id"] for r in blocks[key]]) == panel.blocks[i], "block_order")
    witness = [r for r in rows if r["id"] in prior]
    meta.disjoint(selected, witness)
    pins = parse(LOCK.read_bytes())["files"]
    manifest, train = train_only(parse(signed(MANIFEST, pins[str(MANIFEST)])), selected)
    require(len(train) == study["panel"]["recordings"], "recording_count")
    return blocks, witness, pins, manifest, train, census["ami"]


def wave_path(name):
    path = MANIFEST.parent / "audio" / (name + ".Mix-Headset.wav")
    require(path.absolute() == path.resolve(strict=True), "wave_path")
    return path


def clips(scope, rows, train):
    recordings = {info["audio_sha256"]: info for info in train.values()}
    pcm = []
    for row in rows:
        info = recordings[row["recording"]]
        path = wave_path(info["meeting"])
        scope.allow_wave(path)
        with wave.open(str(path), "rb") as stream:
            require((stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) == (RATE, 1, 2)
                    and stream.getnframes() == info["samples"], "format")
            stream.setpos(row["start"])
            count = row["stop"] - row["start"]
            raw = stream.readframes(count)
            require(len(raw) == count * 2, "truncated")
            pcm.append(raw)
    return pcm


def audit_cuts(train, rows, excluded):
    import decode_live_asr_panel as corpus

    from scripts.decode_live_asr_gamma.cadence import cohort
    from scripts.decode_live_asr_gamma.cadence_feasibility.inventory import ArchivedWords

    with corpus.MANUAL.open("rb") as raw:
        require(hashlib.file_digest(raw, "sha256").hexdigest() == cohort.MANUAL_SHA, "archive")
    expected = {row["id"]: row for row in rows}
    with ZipFile(corpus.MANUAL) as bank:
        for name, meeting in sorted(train.items()):
            reader = ArchivedWords(bank, meeting)
            events = corpus.events(reader, meeting)
            require(not reader.allowed, "annotations")
            cuts = [c for c in cohort.candidates(events, meeting) if c["id"] in expected]
            descriptors = meta.cuts.describe(cuts, events, meeting["audio_sha256"], name[:2], "ami")
            for cut, record in zip(cuts, descriptors, strict=True):
                require(record == expected.pop(cut["id"]) and cut["speaker"] not in excluded, "original_cut")
    require(not expected, "missing_cut")
    return cohort.MANUAL_SHA


def prepare(scope, study, proposal):
    from scripts.decode_live_asr_gamma import sources
    from scripts.decode_live_asr_gamma.cadence_feasibility import inventory

    blocks, witness, pins, manifest, train, census = select(study, proposal)
    selected = blocks["A"] + blocks["B"]
    inputs = inventory.Inputs()
    excluded, known, actors, tracks, history = inventory.history(inputs, manifest, pins, scope.allow_timing)
    require(history == census["audit"] and not excluded.intersection(train)
            and not known.intersection(r["recording"] for r in selected), "exposure_history")
    exposure = {}
    for name, spans in tracks.items():
        observed = coverage(selected, spans)
        archived = inventory.overlap(selected, spans)
        require(all(observed[k] == v for k, v in archived.items()), "exposure_disagreement")
        require(name == "gamma_ssl" or observed["overlapping_samples"] == 0, "prior_overlap")
        exposure[name] = observed
    ssl = exposure["gamma_ssl"]["overlapping_windows"]
    low, high = study["panel"]["exposure"]["gamma_ssl_panel_overlapping_windows_bounds"]
    require(low <= ssl <= high, "ssl")
    prior = study["panel"]["exposure"]
    exposure["prior_witness"] = {
        "shared_speakers": len({r["actor"] for r in selected} & {r["actor"] for r in witness}),
        "shared_recordings": len({r["recording"] for r in selected} & {r["recording"] for r in witness}),
        "overlapping_windows": 0, "overlapping_actors": 0, "overlapping_recordings": 0,
        "overlapping_s": 0, "overlapping_samples": 0,
    }
    require(exposure["prior_witness"]["shared_speakers"] == prior["prior_witness_shared_actors"]
            and exposure["prior_witness"]["shared_recordings"] == prior["prior_witness_shared_recordings"], "witness")
    archive = audit_cuts(train, selected, actors)
    seen = {info["pcm"] for info in parse(sources.TARGET.read_bytes()).values()}
    for name, info in sorted(train.items()):
        path = wave_path(name)
        scope.allow_wave(path)
        recording(info, sources.fingerprint(path), seen)
    previous = parse(WITNESS.read_bytes())["data"]
    hashes = witness_hashes(signed(PREVIOUS, previous["panel_sha256"]), previous["pcm_order_sha256"])
    original = parse((GAMMA.parent / "inputs.json").read_bytes())["panels"]
    hashes.update(row["pcm"] for part in original.values() for row in part["rows"])
    seals = {}
    for block, rows in blocks.items():
        signals = clips(scope, rows, train)
        seals[block] = block_seal(block, rows, signals)
        for raw in signals:
            key = sha(raw)
            require(key not in hashes, "pcm_alias")
            hashes.add(key)
    return {
        "blocks": seals, "ordered_ids_sha256": study["panel"]["ordered_ids_sha256"],
        "windows": len(selected), "actors": len({r["actor"] for r in selected}), "recordings": len(train),
        "samples": sum(r["stop"] - r["start"] for r in selected), "exposure": exposure,
        "manual_sha256": archive, "prior_witness_pcm_checks": 36,
        "zero": {key: 0 for key in study["panel"]["required_zero"]},
    }


def verified_block(scope, study, proposal, previous, block):
    blocks, _, _, _, train, _ = select(study, proposal)
    rows = blocks[block]
    signals = clips(scope, rows, train)
    require(block_seal(block, rows, signals) == previous["blocks"][block], "pcm_root")
    return list(zip(rows, signals, strict=True))
