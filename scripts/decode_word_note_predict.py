from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import decode_word_note_panel as panel
import decode_word_note_stats as stats
import numpy as np
from decode_word_note_align import Retimer, identity
from decode_word_note_scores import assign, boundary_errors, evaluate
from spoken_reasoning import digest, sha
from v6_alignment_data import audio as meeting_audio
from v6_ivie import points

from adaptive_s2s.note_codec import NoteCodec


def round_trip(trace, transcript, codec):
    raw = codec.pack(trace)
    note = NoteCodec.load(codec.serialize()).unpack(raw)
    expected = [(word.text, word.start, word.end, word.prob) for word in transcript.words]
    decoded = [(word["text"], word["start"], word["end"], word["prob"]) for word in note["words"]]
    if (
        note["text"] != transcript.text
        or decoded != expected
        or "".join(transcript.text.split()) != "".join("".join(w.text.split()) for w in transcript.words)
        or [w.get("focus_id", 0) for w in trace["words"]] != [w.get("focus_id", 0) for w in note["words"]]
    ):
        raise ValueError("Packet lost transcript, time, confidence or scores")
    kept = {k: note[k] for k in ("audio_ms", "delay_ms", "text", "focus")}
    kept["words"] = [
        {k: w[k] for k in ("text", "start", "end", "prob", "focus_id") if k in w} for w in note["words"]
    ]
    return kept, sha(raw)


class Capture:
    def __init__(self, heads):
        self.heads = heads

    def attach(self, trace, hidden):
        self.hidden = np.asarray(hidden, dtype=np.float32)
        if self.heads:
            self.heads["timing"].attach(trace, hidden)
            self.timing = {**trace, "words": [w.copy() for w in trace["words"]]}
            self.heads["listeners"].attach(trace, hidden)


class Models:
    def __init__(self, with_focus):
        import torch
        from faster_whisper.utils import _MODELS

        from adaptive_s2s.affect_runtime import AffectRuntime
        from adaptive_s2s.asr import cached_model_path
        from adaptive_s2s.event_stream import EventProfile
        from adaptive_s2s.note_asr import NoteASR

        torch.set_num_threads(1)
        locked = panel.read(panel.SOURCES)
        model = panel.SPEC["asr"]["name"]
        path = Path(cached_model_path(_MODELS[model]))
        if (
            path.name != locked["whisper"]["revision"]
            or digest(path / "model.bin") != locked["whisper"]["model"]
        ):
            raise ValueError("Changed Whisper weights")
        self.asr = NoteASR(model, device="cpu", compute_type="int8")
        self.runtime = AffectRuntime.load(panel.ENCODER)
        self.profile = EventProfile.load(panel.EVENTS, panel.ENCODER)
        self.retime = Retimer(panel.GAMMA, self.profile.encoder)
        self.heads = None
        if with_focus:
            from scripts.v6_focus_release import calibrated

            self.heads, profiles = calibrated(
                panel.ENCODER, panel.FOCUS, panel.EVIDENCE / "gamma232_focus.json"
            )
            if {k: v.threshold for k, v in profiles.items()} != panel.SPEC["ivie"]["thresholds"]:
                raise ValueError("Changed calibrated thresholds")
            self.codec = NoteCodec.from_units(self.runtime.units)

    def encode(self, pcm, transcript):
        from scripts.v6_event_note import encode_note

        tape = Capture(self.heads)
        trace = encode_note(pcm, self.runtime, self.profile, transcript, chunk=32, focus=tape)
        decoded = {}
        if self.heads:
            sounds, packet = round_trip(trace, transcript, self.codec)
            timing, control = round_trip(tape.timing, transcript, self.codec)
            decoded = {"acoustic": sounds, "timing": timing, "sha256": packet, "timing_sha256": control}
        return tape.hidden, decoded

    def predict(self, pcm):
        start = perf_counter()
        raw = self.asr.transcribe(pcm)
        asr_ms = (perf_counter() - start) * 1000
        features, baseline = self.encode(pcm, raw)
        arms, latency = self.retime(pcm, raw, features)
        notes = {"whisper": baseline}
        if self.heads:
            for name in panel.ARMS[1:]:
                hidden, notes[name] = self.encode(pcm, arms[name])
                if not np.array_equal(features, hidden):
                    raise ValueError("Acoustic features changed between timing arms")
        accounting = {
            "transcript": panel.signature(identity(raw)),
            "words": len(raw.words),
            "samples": len(pcm),
            "asr_ms": asr_ms,
            "retime_ms": latency,
            "moved": {
                k: sum((a.start, a.end) != (b.start, b.end) for a, b in zip(raw.words, v.words, strict=True))
                for k, v in arms.items()
            },
        }
        return arms, notes, accounting


def audit(rows):
    timing = {}
    for name in ("whisper", *panel.ARMS[1:]):
        latency = [r["asr_ms"] if name == "whisper" else r["retime_ms"][name] for r in rows]
        timing[name] = {
            "moved": sum(r["moved"][name] for r in rows),
            "total_ms": sum(latency),
            "median_ms": float(np.median(latency)),
            "p95_ms": float(np.percentile(latency, 95)),
        }
    return {
        "inputs": len(rows),
        "words": sum(r["words"] for r in rows),
        "samples": sum(r["samples"] for r in rows),
        "recognition_digest": panel.signature([r["transcript"] for r in rows]),
        "time": timing,
    }


def run_ami():
    rows = panel.select()
    models = Models(False)
    receipts, estimates = [], []
    for i, row in enumerate(rows, 1):
        arms, _, receipt = models.predict(meeting_audio(row))
        estimates.append(arms)
        receipts.append(receipt)
        if i % 10 == 0 or i == len(rows):
            print("ami", i, "of", len(rows), flush=True)
    scored = []
    for row, arms in zip(rows, estimates, strict=True):
        ref = [(w, a, b) for w, (a, b) in zip(row["words"], row["reference"], strict=True)]
        scored.append(
            boundary_errors(ref, arms, (row["stop"] - row["start"]) / panel.SR) | {"team": row["team"]}
        )
    return {"audit": audit(receipts), "results": stats.ami(scored)}


def verify_baseline(row, expected):
    delivered = row["arms"]["whisper"]
    if delivered["sha256"] != expected["sha256"] or row["ledger"]["whisper_words"] != expected["words"]:
        raise ValueError("Whisper packet does not reproduce the original")
    for name, profile in delivered["profiles"].items():
        original = expected["emitted"][name]
        for key, control in (
            ("acoustic", "acoustic"),
            ("timing_same_phrase", "timing"),
            ("longest_same_phrase", "length"),
            ("rotated_same_phrase", "rotated"),
        ):
            entry = profile[key]
            if (
                entry["calls"] != original["n"]
                or entry["hits"] != original[control]["hits"]
                or entry["marks"] != original[control]["covered"]
                or entry["near_hits"] != original[control]["near"]
            ):
                raise ValueError("Changed baseline highlight or matched control")


def packet_identity(notes):
    def identity_of(packed):
        return packed["text"], [(w["text"], w["prob"]) for w in packed["words"]]

    expected = identity_of(notes["whisper"]["acoustic"])
    if set(notes) != set(panel.ARMS) or any(
        identity_of(packet[k]) != expected for packet in notes.values() for k in ("acoustic", "timing")
    ):
        raise ValueError("Post-pack word support changed")


def run_ivie():
    import soundfile as sf

    models = Models(True)
    keys = panel.read(panel.SOURCES)["ivie"]["keys"]
    receipts, outputs = [], {}
    for i, key in enumerate(keys, 1):
        pcm, rate = sf.read(panel.IVIE / f"audio/{key}.wav", dtype="float32")
        if rate != panel.SR or pcm.ndim != 1 or not np.isfinite(pcm).all():
            raise ValueError("Invalid IViE recording")
        _, outputs[key], receipt = models.predict(pcm)
        packet_identity(outputs[key])
        receipts.append(receipt)
        print("ivie", i, "of", len(keys), flush=True)
    expected = panel.read(panel.BASE)["clocks"]["bounded_whisper_base.en"]["recordings"]
    if any(outputs[k]["whisper"]["sha256"] != expected[k]["sha256"] for k in keys):
        raise ValueError("Original packet replay differs before IViE evaluation")
    with np.load(panel.IVIE / "emphasis_clocks.npz", allow_pickle=False) as data:
        clocks = json.loads(data["data"].tobytes())
    if list(clocks) != keys:
        raise ValueError("Incomplete fixed clocks")
    recordings = []
    for key, notes in outputs.items():
        marks = points((panel.IVIE / f"labels/{key}.pms").read_bytes())
        surfaces = [w["text"] for w in notes["whisper"]["acoustic"]["words"]]
        labels = assign(clocks[key], marks, surfaces)
        scores = {}
        for name, packets in notes.items():
            scores[name] = evaluate(packets["acoustic"], packets["timing"], labels) | {
                k: packets[k] for k in ("sha256", "timing_sha256")
            }
        row = {
            "id": key,
            "annotated_s": labels.annotation[1] - labels.annotation[0],
            "ledger": labels.ledger,
            "arms": scores,
        }
        verify_baseline(row, expected[key])
        recordings.append(row)
    return {"audit": audit(receipts), "results": stats.ivie(recordings), "recordings": recordings}
