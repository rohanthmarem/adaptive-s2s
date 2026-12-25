import itertools
from bisect import bisect_left

import numpy as np
import torch

from .conversation_model import LABELS, TICK, WINDOW, detections
from .delivery_model import SAMPLES, acoustic_frames, pack_codes

AGENT_PEAK = 0.955
JOINT_AGENT_PEAK = 0.945


@torch.inference_mode()
def segments(audio, model):
    from .delivery import _contour

    width = WINDOW * SAMPLES
    if model.frontend == "wavlm":
        from .conversation_speech import speech_encoder, speech_features

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        encoder = speech_encoder(device)
        features = speech_features(encoder, audio).astype(np.float16)
        if not np.isfinite(features).all():
            raise ValueError("Non-finite speech features")
        codes = model.codec.encode(torch.tensor(features, dtype=torch.float32))
        ids = pack_codes(codes).tolist()
    result = []
    for index, start in enumerate(range(0, len(audio), width)):
        block, db, pitch = acoustic_frames(audio[start : start + width])
        batch = (
            ids[index * WINDOW : (index + 1) * WINDOW]
            if model.frontend == "wavlm"
            else model.codec.tokenize(block)
        )
        result.append({"ids": batch, "contour": _contour(db, pitch)})
    if not result:
        raise ValueError("Empty recording")
    return result


def events(pieces, model, duration):
    scores = np.concatenate([model.predict(s["ids"]) for s in pieces])
    result = []
    for dim, name in enumerate(LABELS):
        for start, end in detections(scores[:, dim], model.thresholds[dim]):
            result.append(
                {
                    "kind": name,
                    "start": round(start * TICK, 3),
                    "end": min(round(end * TICK, 3), duration),
                    "peak_score": round(float(scores[start:end, dim].max()), 4),
                }
            )
    return sorted(result, key=lambda r: r["start"])


def nearby(words, start, end, ends=None):
    if not words:
        return None
    if ends is None:
        candidates = range(len(words))
    else:
        pivot = bisect_left(ends, start)
        left = bisect_left(ends, ends[pivot - 1]) if pivot else 0
        candidates = (left, pivot) if pivot < len(words) else (left,)
    i = min(candidates, key=lambda j: max(0, words[j]["start"] - end, start - words[j]["end"]))
    if words[i]["end"] < start - 1 or words[i]["start"] > end + 1:
        return None
    return " ".join(
        w["text"].strip()
        for w in words[max(0, i - 2) : i + 3]
        if w["start"] <= end + 1.5 and w["end"] >= start - 1.5
    )


def _selected_cues(result, min_peak=None):
    if min_peak is None:
        min_peak = JOINT_AGENT_PEAK if "phrases" in result else AGENT_PEAK
    cues = []
    for event in result["events"]:
        if event["kind"] == "filler" and event["peak_score"] >= min_peak:
            cues.append({"start": event["start"], "end": event["end"], "cue": "possible um or uh"})
    for pause in result["pauses"]:
        if pause["end"] - pause["start"] >= 0.4 - 1e-6:
            cues.append({**pause, "cue": "pause"})
    return sorted(cues, key=lambda r: r["start"])


def agent_input(result, *, min_peak=None):
    cues = _selected_cues(result, min_peak)
    words = result["words"]
    ordered = all(a["start"] <= b["start"] and a["end"] <= b["end"] for a, b in itertools.pairwise(words))
    ends = [w["end"] for w in words] if ordered else None
    for cue in cues:
        text = nearby(words, cue["start"], cue["end"], ends)
        if text:
            cue["near"] = text
    return {"transcript": result["text"], "audible_cues": cues}


def annotated_text(result):
    text = result["text"]
    words = result["words"]
    if text is None or not words:
        raise ValueError("Inline annotations need a transcript with word timings")
    offsets = [pos for pos, char in enumerate(text) if not char.isspace()]
    flat = "".join(text[pos] for pos in offsets)
    consumed = 0
    positions = []
    times = []
    for word in words:
        value = "".join(word["text"].split())
        if not value or not flat.startswith(value, consumed):
            raise ValueError("Transcript differs from timed words. Use --agent-input for separate cues")
        pos = offsets[consumed]
        while pos < len(text) and pos > 0 and not text[pos - 1].isspace():
            pos += 1
        positions.append(pos)
        consumed += len(value)
        times.append((word["start"] + word["end"]) / 2)
    if consumed != len(flat) or any(b < a for a, b in itertools.pairwise(times)):
        raise ValueError("Inconsistent word alignment. Use --agent-input for separate cues")
    positions.append(len(text))
    at = {}
    for cue in _selected_cues(result):
        index = bisect_left(times, cue["start"])
        label = cue["cue"]
        if label == "possible um or uh":
            if any(
                w["text"].lower().strip(".,?!:;") in {"um", "uh"}
                and w["start"] < cue["end"]
                and w["end"] > cue["start"]
                for w in words[max(0, index - 2) : index + 3]
            ):
                continue
            label = "possible um/uh"
        at.setdefault(positions[index], []).append(f"[{label} {cue['end'] - cue['start']:.2f}s]")
    pieces = []
    previous = 0
    for offset, annotations in at.items():
        pieces.append(text[previous:offset])
        if offset and not text[offset - 1].isspace():
            pieces.append(" ")
        pieces.append(" ".join(annotations))
        if offset < len(text):
            pieces.append(" ")
        previous = offset
    return "".join(pieces) + text[previous:]
