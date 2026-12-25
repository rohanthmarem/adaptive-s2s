import argparse
import json
from pathlib import Path

import numpy as np
import torch
from train_conversation import dataset, predict

from adaptive_s2s.conversation import agent_input, events
from adaptive_s2s.conversation_model import LABELS, WINDOW, load_conversation
from adaptive_s2s.conversation_speech import speech_encoder, speech_features
from adaptive_s2s.delivery_model import RATE, SAMPLES, pack_codes


def positions(data, model):
    x, labels, spans = data
    scores, tokens = predict(model, x, True, "cpu")
    for s in spans.values():
        remainder = (s.stop - s.start) % WINDOW
        if remainder:
            region = slice(s.stop - remainder, s.stop)
            scores[region] = model.predict(tokens[region].tolist())
    index = np.arange(len(scores)) % WINDOW
    labels = labels.flatten(0, 1).numpy()
    zones = {
        "start": index < 7,
        "interior": (index >= 7) & (index < WINDOW - 7),
        "end": index >= WINDOW - 7,
    }
    result = {}
    for j, key in enumerate(LABELS):
        result[key] = {}
        for name, mask in zones.items():
            negative = (labels[:, j] == 0) & mask
            fired = scores[negative, j] >= model.thresholds[j]
            result[key][name] = {
                "negative_ticks": int(negative.sum()),
                "false_ticks": int(fired.sum()),
                "rate": float(np.mean(fired)),
            }
    return result


@torch.inference_mode()
def controls(models):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    encoder = speech_encoder(device)
    n = 2 * WINDOW * SAMPLES
    signals = {
        "silence": np.zeros(n),
        "white_noise": 0.02 * np.random.default_rng(9).normal(size=n),
        "steady_tone": 0.2 * np.sin(2 * np.pi * 200 * np.arange(n) / RATE),
    }
    output = {k: {} for k in models}
    for key, signal in signals.items():
        x = torch.from_numpy(speech_features(encoder, signal.astype(np.float32))).half().float()
        for tag, model in models.items():
            segments = [
                {"ids": batch} for batch in pack_codes(model.codec.encode(x)).reshape(-1, WINDOW).tolist()
            ]
            found = events(segments, model, n / RATE)
            parsed = {"text": None, "words": [], "pauses": [], "events": found}
            if hasattr(model, "unit_head"):
                parsed["phrases"] = []
            exported = agent_input(parsed)["audible_cues"]
            if exported:
                raise ValueError(f"False agent cue on {key} with {tag}")
            output[tag][key] = {"raw": found, "exported": exported}
    return output


def main(args):
    torch.set_num_threads(3)
    models = {
        "meeting": load_conversation(args.out / "wavlm-42/scratch.pt"),
        "joint": load_conversation(args.out / "joint/42.pt"),
    }
    report = {}
    for name, directory in (("AMI", args.data), ("ICSI", args.data / "icsi")):
        data = dataset(directory, json.loads((directory / "manifest.json").read_text()), "test", "wavlm")
        report[name] = {k: positions(data, m) for k, m in models.items()}
        del data
        print(
            name,
            {
                k: {
                    event: {n: round(zone["rate"], 5) for n, zone in zones.items()}
                    for event, zones in rates.items()
                }
                for k, rates in report[name].items()
            },
            flush=True,
        )
    report["controls"] = controls(models)
    (args.out / "controls.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["controls"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/conversation"))
    p.add_argument("--out", type=Path, default=Path("out/conversation"))
    main(p.parse_args())
