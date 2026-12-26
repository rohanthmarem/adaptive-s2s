import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from e2v_causal import baseline, encode
from e2v_features import ROOT, V4, V5, datasets, digest, read_turn
from train_causal_v4 import _load_audio_16k


def compare(saved, current):
    with np.load(saved) as a, np.load(current) as b:
        if str(b["sha256"]) != digest(V5):
            raise ValueError("Reloaded cache was written for a different model")
        for field in ("lengths", "ids", "hashes"):
            if not np.array_equal(a[field], b[field]):
                raise ValueError(f"Different baseline recordings in {field}")
        changes = {}
        for field in ("x", "logits"):
            old, new = a[field], b[field]
            np.testing.assert_allclose(old, new, atol=1e-5, rtol=1e-5)
            changes[field] = float(np.max(np.abs(old - new)))
        return {
            "cached_checkpoint": str(a["sha256"]),
            "cache_sha256": digest(saved),
            "examples": len(a["ids"]),
            "max_absolute_difference": changes,
        }


def main(output):
    model, _ = baseline()
    clips, _, turns = datasets()
    report = {"encoder": digest(V4), "checkpoint": digest(V5)}
    sources = {"affect": ([r["path"] for r in clips], lambda key: _load_audio_16k(Path(key))), "turns": (turns, read_turn)}
    for name, (keys, reader) in sources.items():
        with TemporaryDirectory() as folder:
            path = Path(folder)
            encode(model, keys, reader, name, output=path)
            file = f"causal_{name}.npz"
            report[name] = compare(ROOT / file, path / file)
            print(name, report[name], flush=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("experiments/encoder_v6/basecheck.json"))
    torch.set_num_threads(1)
    main(parser.parse_args().out)
