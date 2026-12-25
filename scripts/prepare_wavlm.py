import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from adaptive_s2s.conversation_speech import CHANNELS, speech_encoder, speech_features
from adaptive_s2s.delivery_model import RATE


def prepare(directory, device):
    encoder = speech_encoder(device)
    rows = json.loads((directory / "manifest.json").read_text())
    output = directory / "wavlm"
    output.mkdir(exist_ok=True)
    for row in rows:
        name = row["meeting"]
        target = output / f"{name}.npy"
        audio, rate = sf.read(directory / "audio" / f"{name}.Mix-Headset.wav", dtype="float32")
        if len(audio) != row["samples"] or rate != RATE:
            raise ValueError(name)
        values = speech_features(encoder, audio).astype(np.float16)
        if values.shape != (row["ticks"], CHANNELS) or not np.isfinite(values).all():
            raise ValueError(f"Invalid speech features for {name}")
        np.save(target, values)
        print(name, len(values), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/conversation"))
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(3)
    prepare(args.data, args.device)
