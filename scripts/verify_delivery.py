import argparse
import json
from pathlib import Path

import numpy as np
import torch

from adaptive_s2s.audio import load_audio
from adaptive_s2s.delivery import decode, encode
from adaptive_s2s.delivery_model import (
    LABELS,
    RATE,
    acoustic_frames,
    blocks,
    load_model,
    unpack_codes,
)


@torch.inference_mode()
def verify(directory):
    model = load_model(directory / "model.pt")
    metrics = json.loads((directory / "metrics.json").read_text())
    rows = [json.loads(line) for line in (directory / "heldout.jsonl").read_text().splitlines()]
    assert metrics["model_sha256"] == model.fingerprint
    assert len(rows) == metrics["clips"] == len({r["path"] for r in rows})
    split = metrics["split"]
    for group in ("train", "validation"):
        for field in ("speakers", "sentences"):
            assert set(split["test"][field]).isdisjoint(split[group][field])
    measured, recovered = [], []
    correct = unique = confident = decided = right = stable = 0
    for row in rows:
        audio, rate = load_audio(row["path"])
        assert rate == RATE
        assert row["speaker"] in split["test"]["speakers"] and row["sentence"] in split["test"]["sentences"]
        packet = json.loads(json.dumps(encode(audio, model)))
        (segment,) = packet["segments"]
        assert segment["ids"] == row["ids"]
        (reading,) = decode(packet, model)["windows"]
        predicted = reading["perceived_tone"]
        np.testing.assert_allclose(
            [predicted[k] for k in LABELS], [row["predicted"][k] for k in LABELS], atol=1e-6
        )
        top = max(predicted, key=predicted.get)
        reduced = encode(audio * 0.25, model)
        scores = decode(reduced, model)["windows"][0]["perceived_tone"]
        stable += int(bool(scores) and top == max(scores, key=scores.get))
        confident += int(reading["majority_prediction"] is not None)
        votes = row["votes"]
        if votes.count(max(votes)) == 1:
            winner = LABELS[votes.index(max(votes))]
            unique += 1
            correct += int(winner == top)
            decided += int(reading["majority_prediction"] is not None)
            right += int(reading["majority_prediction"] == winner)
        measured.append(blocks(acoustic_frames(audio)[0]).mean(1))
        recovered.append(model.reconstruct(unpack_codes(torch.tensor(segment["ids"]))).numpy())
    assert (correct, unique) == (metrics["tokens"]["correct_unique"], metrics["unique_winners"])
    x, y = np.vstack(measured), np.vstack(recovered)
    voiced = x[:, -2] == 1
    return {
        "json_roundtrips": len(rows),
        "same_top_at_quarter_amplitude": stable,
        "over_half": confident,
        "unique_winners": unique,
        "correct_unique": correct,
        "over_half_unique": decided,
        "correct_over_half_unique": right,
        "learned_ids_only": {
            "blocks": len(x),
            "fully_voiced_blocks": int(voiced.sum()),
            "relative_level_mae_db": float(np.abs(x[:, -5] - y[:, -5]).mean() * 12),
            "pitch_mae_semitones_fully_voiced": float(np.abs(x[voiced, -4] - y[voiced, -4]).mean() * 9),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("out/delivery"))
    args = parser.parse_args()
    print(json.dumps(verify(args.out), indent=2))
