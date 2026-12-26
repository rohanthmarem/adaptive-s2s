import json
import math

import numpy as np
from v6_focus_source import SPEC, WORK, sha, stress, training, words

from adaptive_s2s.focus_cue import peak
from adaptive_s2s.word_focus import WordFocus, encoder_digest, quantize_focus


def calibrate(rows):
    neutral = sorted(gap for gap, requested, _ in rows if not requested)
    index = math.ceil(.95 * (len(neutral) + 1)) - 1
    if not 0 <= index < len(neutral):
        raise ValueError("Too few unmarked calibration clips")
    gap = neutral[index]
    return {
        "min_gap_exclusive": gap, "unmarked": len(neutral), "requested": len(rows) - len(neutral),
        "baseline_fires": sum(d > gap for d in neutral),
        "requested_calls": sum(marked and d > gap for d, marked, _ in rows),
        "correct_calls": sum(marked and hit and d > gap for d, marked, hit in rows),
    }


def predictions(work, *, benchmark=False):
    encoder = work.parent / "alpha157"
    declarations = json.loads((work / "folds/manifest.json").read_text())
    folder = work / "features"
    metadata = json.loads((folder / "features.json").read_text())
    if (sha(work / "sources.json") != SPEC["sources"] or sha(folder / "features.json") != declarations["training"]
            or metadata["encoder"] != encoder_digest(encoder) or declarations["encoder"] != metadata["encoder"]):
        raise ValueError("Different clips or model")
    clips = json.loads((work / "sources.json").read_text())
    selected = training(clips, {r["id"] for r in clips if r["split"] == "benchmark"})
    if selected != {r["id"] for r in clips if r["split"] == "probe"}:
        raise ValueError("Held-out clips in calibration")
    heads = {}
    for speaker in {r["speaker_id"] for r in clips}:
        path = work / "folds" / (speaker + ".npz")
        if declarations["heads"][speaker] != sha(path):
            raise ValueError("Mismatched held-out fold")
        heads[speaker] = WordFocus.load(path, encoder)
    arrays = []
    for key in ("shape", "duration", "alpha157"):
        name = f"aligned_{key}.npy"
        if sha(folder / name) != metadata["arrays"][name]:
            raise ValueError("Changed features")
        arrays.append(np.load(folder / name, mmap_mode="r"))
    start = 0
    rows = []
    for clip in clips:
        end = start + len(words(clip["text"]))
        if (clip["split"] == "benchmark") == benchmark:
            head = heads[clip["speaker_id"]]
            x = np.column_stack([a[start:end] for a in arrays])
            p = 1 / (1 + np.exp(-np.clip(x @ head.weights + head.bias, -50, 50)))
            rows.append((clip["speaker_id"], quantize_focus(p).tolist(), stress(clip["text"])))
        start = end
    if any(len(a) != start for a in arrays) or (not benchmark and len(rows) != len(selected)):
        raise ValueError("Unexpected calibration boundaries")
    return declarations, rows


def estimate(work):
    declarations, predictions_by_actor = predictions(work)
    rows = []
    for _, codes, requested in predictions_by_actor:
        top = peak(codes)
        if top is not None:
            index, diff = top
            rows.append((diff, any(requested), bool(requested[index])))
    return {
        "version": 1, "training": declarations["training"], "encoder": declarations["encoder"],
        "projection": sha(work / "focus.npz"), "folds": sha(work / "folds/manifest.json"),
        "excluded": len(predictions_by_actor) - len(rows), "criterion": "gap_q95_unmarked_oof", **calibrate(rows),
    }


if __name__ == "__main__":
    report = estimate(WORK)
    (WORK / "gate.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["min_gap_exclusive"], report["baseline_fires"], report["unmarked"],
          report["requested_calls"], report["correct_calls"], report["requested"])
