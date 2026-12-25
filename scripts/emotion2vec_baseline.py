import argparse
import json
import logging
import os
import sys
import warnings
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

warnings.filterwarnings("ignore")
LABELS = {"angry": "angry", "disgusted": "disgusted", "fearful": "fearful", "happy": "happy", "neutral": "neutral",
          "sad": "sad", "surprised": "surprised"}
ALIASES = {"anxious": "fearful", "calm": "neutral"}


def load_16k(path):
    audio, rate = sf.read(path, dtype="float32")
    audio = audio if audio.ndim == 1 else audio.mean(axis=1)
    if rate != 16000:
        import librosa

        audio = librosa.resample(audio, orig_sr=rate, target_sr=16000)
    return audio


def run(args):
    from funasr import AutoModel
    from adaptive_s2s.asr import cached_model_path

    logging.disable(logging.CRITICAL)
    with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
        model = AutoModel(model=cached_model_path("emotion2vec/emotion2vec_plus_base"), hub="hf",
                          disable_update=True, disable_pbar=True, device="cpu")
    manifest = json.loads((args.root / "manifest.json").read_text())
    scores, embeddings = [], []
    for index, clip in enumerate(manifest, 1):
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            result = model.generate(load_16k(clip["file"]), granularity="utterance", extract_embedding=True,
                                    disable_pbar=True)[0]
        scores.append({label.rsplit("/", 1)[-1]: float(s) for label, s in zip(result["labels"], result["scores"])})
        embeddings.append(np.asarray(result["feats"], dtype=np.float32).reshape(-1))
        if index % 200 == 0:
            print(f"{index}/{len(manifest)}", flush=True)
    out = args.root / "emotion2vec"
    out.mkdir(exist_ok=True)
    np.save(out / "embeddings.npy", np.stack(embeddings))
    (out / "scores.json").write_text(json.dumps(scores))
    analyse(args)


def analyse(args):
    from probe_compare import logistic_accuracy

    manifest = json.loads((args.root / "manifest.json").read_text())
    out = args.root / "emotion2vec"
    scores = json.loads((out / "scores.json").read_text())
    embeddings = np.load(out / "embeddings.npy").astype(np.float64)
    labels = np.array([c["emotion"] for c in manifest])
    groups = np.array([c["voice"] for c in manifest])
    present = sorted(set(labels))
    mapped = {e: ALIASES.get(e, e) for e in present}
    usable = np.array([mapped[e] in LABELS for e in labels])
    zero_shot = []
    for s, label in zip(scores, labels):
        candidates = {e: s.get(LABELS.get(mapped[e], ""), -1) for e in present if mapped[e] in LABELS}
        zero_shot.append(max(candidates, key=candidates.get))
    zero_shot = np.array(zero_shot)
    report = {"clips": len(labels), "zero_shot_on_mappable_labels": float((zero_shot == labels)[usable].mean()),
              "mappable_fraction": float(usable.mean()),
              "embedding_probe_logistic": float(logistic_accuracy(embeddings, labels, groups).mean()),
              "chance": 1 / len(present)}
    (out / "summary.json").write_text(json.dumps(report, indent=2))
    print(args.root, json.dumps(report))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--analyse-only", action="store_true")
    args = parser.parse_args()
    analyse(args) if args.analyse_only else run(args)


if __name__ == "__main__":
    main()
