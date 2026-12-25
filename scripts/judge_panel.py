import argparse
import hashlib
import json
import logging
import os
import random
import shutil
import subprocess
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")

OUT = ROOT / "out/judges"
CLIPS = OUT / "clips"
EMOTIONS = ("neutral", "happy", "sad", "angry", "fearful", "disgusted", "surprised")
ALIASES = {"calm": "neutral", "joy": "happy", "sadness": "sad", "anger": "angry", "fear": "fearful", "disgust": "disgusted", "surprise": "surprised",
           "happiness": "happy", "excitement": "happy", "frustration": "angry", "ridicule": "disgusted", "laughing": "happy"}
MUSTARD = ROOT / "out/bench/raw/mustard-pp"
EXPRESSO = ROOT / "out/bench/raw/expresso/clips.json"
EXPRESSO_STYLES = ("confused", "default", "emphasis", "enunciated", "happy", "laughing", "sad", "whisper")
EXTRA_SAMPLE = {"mustard": 200, "expresso": 128}
GEMINI_MODEL = "gemini-3.8-flash-medium"
OPENROUTER_MODEL = "google/gemini-3.8-flash"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_PROMPT = ("Listen to this audio clip. Judge ONLY the voice (how it is said), never the words. "
                     "emotion_mixture = probabilities summing to 1 as a panel of listeners would split; valence, arousal, dominance in [-1,1]; "
                     "sarcasm 0-1 (voice and words together); intensity 0-1; confidence 0-1; short delivery description.")
GEMINI_PROMPT = ("Listen to the audio file {name} in this directory (open it as audio). Judge ONLY the voice (how it is said), never the words. "
                 "emotion_mixture = probabilities summing to 1 as a panel of listeners would split; valence, arousal, dominance in [-1,1]; "
                 "sarcasm 0-1 (voice and words together); intensity 0-1; confidence 0-1; short delivery description.")
GEMINI_SCHEMA = {"type": "object", "properties": {
    "emotion_mixture": {"type": "object", "properties": {e: {"type": "number"} for e in EMOTIONS}, "required": list(EMOTIONS)},
    "valence": {"type": "number"}, "arousal": {"type": "number"}, "dominance": {"type": "number"},
    "sarcasm": {"type": "number"}, "intensity": {"type": "number"}, "confidence": {"type": "number"}, "delivery": {"type": "string"}},
    "required": ["emotion_mixture", "valence", "arousal", "dominance", "sarcasm", "intensity", "confidence", "delivery"]}
SAMPLE = {"crema-d": 240, "ravdess": 160, "meld": 140}


def opaque_name(ident):
    return f"{int(hashlib.sha1(ident.encode()).hexdigest(), 16) % 10**12:012d}.wav"


def place_clip(row):
    target = CLIPS / opaque_name(row["id"])
    if not target.exists():
        shutil.copy(row["source"], target)
    row["file"] = str(target)


def normalise(mixture):
    vector = np.zeros(len(EMOTIONS))
    for name, value in mixture.items():
        name = ALIASES.get(name.lower(), name.lower())
        if name in EMOTIONS:
            vector[EMOTIONS.index(name)] += max(float(value), 0.0)
    total = vector.sum()
    return vector / total if total > 0 else np.full(len(EMOTIONS), 1 / len(EMOTIONS))


def jensen_shannon(p, q):
    p, q = np.asarray(p, float) + 1e-12, np.asarray(q, float) + 1e-12
    p, q = p / p.sum(), q / q.sum()
    m = (p + q) / 2
    return float((np.sum(p * np.log2(p / m)) + np.sum(q * np.log2(q / m))) / 2)


def reference(dataset, clip):
    if dataset == "crema-d":
        return {"kind": "crowd", "mixture": normalise(clip["human_counts"]).tolist(), "intended": clip["emotion"], "raters": clip["human_raters"]}
    if dataset == "mustard":
        implicit = ALIASES.get(clip["Implicit_Emotion"].lower(), clip["Implicit_Emotion"].lower())
        explicit = ALIASES.get(clip["Explicit_Emotion"].lower(), clip["Explicit_Emotion"].lower())
        return {"kind": "annotated", "mixture": normalise({implicit: 2, explicit: 1}).tolist(), "intended": implicit,
                "explicit": explicit, "sarcasm": int(clip["Sarcasm"]), "sarcasm_type": clip["Sarcasm_Type"],
                "valence": (float(clip["Valence"]) - 5) / 4, "arousal": (float(clip["Arousal"]) - 5) / 4}
    if dataset == "expresso":
        emotion = ALIASES.get(clip["style"], clip["style"])
        mixture = normalise({emotion: 1}).tolist() if emotion in EMOTIONS else None
        return {"kind": "style", "mixture": mixture, "intended": emotion if emotion in EMOTIONS else None, "style": clip["style"]}
    return {"kind": "intended", "mixture": normalise({clip["emotion"]: 1}).tolist(), "intended": ALIASES.get(clip["emotion"], clip["emotion"])}


def extra_sources(rng):
    import csv

    rows = []
    labelled = [r for r in csv.DictReader(open(MUSTARD / "MUStARD++/mustard++_text.csv"))
                if r["Sarcasm"] in ("0", "1") and r["KEY"].endswith("_u") and (MUSTARD / f"audio/u_audio_cut/{r['KEY']}_a.wav").exists()]
    for flag in ("0", "1"):
        for clip in rng.sample([r for r in labelled if r["Sarcasm"] == flag], EXTRA_SAMPLE["mustard"] // 2):
            rows.append({"id": f"mustard-{clip['KEY']}", "dataset": "mustard", "source": str(MUSTARD / f"audio/u_audio_cut/{clip['KEY']}_a.wav"),
                         "speaker": f"{clip['SHOW']}-{clip['SPEAKER']}", "text": clip["SENTENCE"], "reference": reference("mustard", clip)})
    expresso = {c["id"]: c for c in json.loads(EXPRESSO.read_text())}.values()
    for style in EXPRESSO_STYLES:
        for clip in rng.sample(sorted([c for c in expresso if c["style"] == style], key=lambda c: c["id"]), EXTRA_SAMPLE["expresso"] // len(EXPRESSO_STYLES)):
            rows.append({"id": f"expresso-{clip['id']}", "dataset": "expresso", "source": clip["file"], "speaker": clip["speaker"],
                         "text": clip["text"], "reference": reference("expresso", clip)})
    return rows


def anonymise(args):
    rows = json.loads((OUT / "manifest.json").read_text())
    for row in rows:
        old = Path(row["file"])
        row["file"] = str(CLIPS / opaque_name(row["id"]))
        if old.exists() and old != Path(row["file"]):
            old.rename(row["file"])
    (OUT / "manifest.json").write_text(json.dumps(rows, indent=1))
    leaks = leaked_names(rows)
    print(len(rows), "clips renamed;", len(leaks), "names still carry a label")


def leaked_names(rows):
    words = set(EMOTIONS) | set(ALIASES) | set(EXPRESSO_STYLES) | {"ang", "dis", "fea", "hap", "neu", "sad", "sarcas", "crema", "ravdess", "meld", "mustard", "expresso"}
    return [r["file"] for r in rows if any(w in Path(r["file"]).stem.lower() for w in words)]


def build_extra(args):
    rows = json.loads((OUT / "manifest.json").read_text())
    known = {r["id"] for r in rows}
    added = [r for r in extra_sources(random.Random(1)) if r["id"] not in known]
    for row in added:
        place_clip(row)
    (OUT / "manifest.json").write_text(json.dumps(rows + added, indent=1))
    print(len(added), "added", {d: sum(r["dataset"] == d for r in added) for d in EXTRA_SAMPLE})


def cached(name):
    path = OUT / name
    return json.loads(path.read_text()) if path.exists() else {}


def build(args):
    rng = random.Random(0)
    rows = []
    for dataset, count in SAMPLE.items():
        manifest = json.loads((ROOT / f"out/real/{dataset}/manifest.json").read_text())
        by_label = {}
        for clip in manifest:
            by_label.setdefault(clip["emotion"], []).append(clip)
        per_label = max(1, count // len(by_label))
        for label in sorted(by_label):
            for clip in rng.sample(by_label[label], min(per_label, len(by_label[label]))):
                ident = f"{dataset}-{Path(clip['file']).stem}"
                rows.append({"id": ident, "dataset": dataset, "source": clip["file"], "speaker": str(clip["voice"]),
                             "text": clip.get("text"), "reference": reference(dataset, clip)})
    CLIPS.mkdir(parents=True, exist_ok=True)
    for row in rows:
        place_clip(row)
    (OUT / "manifest.json").write_text(json.dumps(rows, indent=1))
    print(len(rows), "clips", {d: sum(r["dataset"] == d for r in rows) for d in SAMPLE})


def load_16k(path):
    import soundfile as sf

    audio, rate = sf.read(path, dtype="float32")
    audio = audio if audio.ndim == 1 else audio.mean(axis=1)
    if rate != 16000:
        import librosa

        audio = librosa.resample(audio, orig_sr=rate, target_sr=16000)
    return audio


def emotion2vec_scorer():
    from funasr import AutoModel
    from adaptive_s2s.asr import cached_model_path

    logging.disable(logging.CRITICAL)
    with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
        model = AutoModel(model=cached_model_path("emotion2vec/emotion2vec_plus_large"), hub="hf", disable_update=True, disable_pbar=True, device="cpu")

    def score(audio, embedding=False):
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            out = model.generate(audio, granularity="utterance", disable_pbar=True, extract_embedding=embedding)[0]
        raw = {label.rsplit("/", 1)[-1]: float(s) for label, s in zip(out["labels"], out["scores"])}
        result = {"raw": raw, "mixture": normalise(raw).tolist(), "unmapped_mass": float(sum(v for k, v in raw.items() if ALIASES.get(k, k) not in EMOTIONS))}
        if embedding:
            result["embedding"] = np.asarray(out["feats"], dtype=float).ravel().tolist()
        return result

    return score


def run_emotion2vec(args):
    rows = json.loads((OUT / "manifest.json").read_text())
    score = emotion2vec_scorer()
    results = cached("emotion2vec.json")
    for index, row in enumerate(rows, 1):
        if row["id"] in results:
            continue
        results[row["id"]] = score(load_16k(row["file"]))
        if index % 100 == 0:
            print("emotion2vec", index, len(rows), flush=True)
    (OUT / "emotion2vec.json").write_text(json.dumps(results, indent=1))


def dimensional_scorer():
    import torch
    from torch import nn
    from transformers import Wav2Vec2Model, Wav2Vec2PreTrainedModel, Wav2Vec2Processor
    from adaptive_s2s.asr import cached_model_path

    class RegressionHead(nn.Module):
        def __init__(self, config):
            super().__init__()
            self.dense = nn.Linear(config.hidden_size, config.hidden_size)
            self.dropout = nn.Dropout(config.final_dropout)
            self.out_proj = nn.Linear(config.hidden_size, config.num_labels)

        def forward(self, features):
            return self.out_proj(self.dropout(torch.tanh(self.dense(self.dropout(features)))))

    class EmotionModel(Wav2Vec2PreTrainedModel):
        def __init__(self, config):
            super().__init__(config)
            self.wav2vec2 = Wav2Vec2Model(config)
            self.classifier = RegressionHead(config)
            self.post_init()

        def forward(self, input_values):
            return self.classifier(self.wav2vec2(input_values)[0].mean(dim=1))

    path = cached_model_path("audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim")
    processor = Wav2Vec2Processor.from_pretrained(path)
    model = EmotionModel.from_pretrained(path).eval()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device)

    def score(audio):
        values = processor(audio, sampling_rate=16000)["input_values"][0]
        with torch.no_grad():
            arousal, dominance, valence = model(torch.tensor(values)[None].to(device))[0].cpu().numpy().tolist()
        return {"arousal": 2 * arousal - 1, "dominance": 2 * dominance - 1, "valence": 2 * valence - 1}

    return score


def run_dimensional(args):
    rows = json.loads((OUT / "manifest.json").read_text())
    score = dimensional_scorer()
    results = cached("dimensional.json")
    for index, row in enumerate(rows, 1):
        if row["id"] in results:
            continue
        results[row["id"]] = score(load_16k(row["file"]))
        if index % 100 == 0:
            print("dimensional", index, len(rows), flush=True)
    (OUT / "dimensional.json").write_text(json.dumps(results, indent=1))


def parse_gemini(text):
    payload = json.loads(text)
    output = payload.get("structured_output") or json.loads(payload["response"])
    output["mixture"] = normalise(output["emotion_mixture"]).tolist()
    return output


def gemini_one(row, cache):
    target = cache / f"{row['id']}.json"
    if target.exists():
        return "cached"
    schema = cache / "schema.json"
    result = subprocess.run(["agy", "-p", GEMINI_PROMPT.format(name=Path(row["file"]).name), "--model", GEMINI_MODEL,
                             "--json-schema", str(schema), "--output-format", "json", "--print-timeout", "240s"],
                            cwd=CLIPS, capture_output=True, text=True, timeout=300)
    try:
        output = parse_gemini(result.stdout)
    except (ValueError, KeyError, TypeError):
        (cache / f"{row['id']}.error").write_text(result.stdout[-2000:] + "\n" + result.stderr[-2000:])
        return "error"
    target.write_text(json.dumps(output, indent=1))
    return "ok"


def openrouter_key():
    return json.loads((Path.home() / ".local/share/opencode/auth.json").read_text())["openrouter"]["key"]


def wav_base64(path):
    import base64
    import io
    import soundfile as sf

    buffer = io.BytesIO()
    sf.write(buffer, load_16k(path), 16000, format="WAV", subtype="PCM_16")
    return base64.b64encode(buffer.getvalue()).decode()


def openrouter_request(audio_b64, model=OPENROUTER_MODEL, options=None):
    return {**(options or {}), "model": model, "temperature": 0,
            "messages": [{"role": "user", "content": [{"type": "text", "text": OPENROUTER_PROMPT},
                                                      {"type": "input_audio", "input_audio": {"data": audio_b64, "format": "wav"}}]}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "voice_judgement", "strict": True, "schema": GEMINI_SCHEMA}},
            "usage": {"include": True}}


def parse_openrouter(payload):
    content = payload["choices"][0]["message"]["content"]
    output = json.loads(content[content.find("{"): content.rfind("}") + 1])
    output["mixture"] = normalise(output["emotion_mixture"]).tolist()
    output["cost"] = (payload.get("usage") or {}).get("cost")
    output["model"] = payload.get("model")
    return output


def openrouter_one(row, cache, key, model=OPENROUTER_MODEL, options=None):
    import urllib.request

    target = cache / f"{row['id']}.json"
    if target.exists():
        return 0.0
    body = json.dumps(openrouter_request(wav_base64(row["file"]), model, options)).encode()
    for attempt in range(6):
        request = urllib.request.Request(OPENROUTER_URL, data=body, headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                output = parse_openrouter(json.loads(response.read()))
            target.write_text(json.dumps(output, indent=1))
            return output["cost"] or 0.0
        except Exception as error:
            failure = f"{type(error).__name__}: {getattr(error, 'code', '')} {str(error)[:300]}"
            import time

            time.sleep(3 * 2 ** attempt)
    (cache / f"{row['id']}.error").write_text(failure)
    return 0.0


def run_openrouter(args):
    cache = OUT / "gemini"
    cache.mkdir(parents=True, exist_ok=True)
    rows = json.loads((OUT / "manifest.json").read_text())
    if args.limit:
        rows = rows[: args.limit]
    key = openrouter_key()
    spent, done = 0.0, 0
    with ThreadPoolExecutor(args.workers) as pool:
        for cost in pool.map(lambda r: openrouter_one(r, cache, key), rows):
            spent += cost
            done += 1
            if done % 50 == 0:
                print("openrouter", done, len(rows), f"${spent:.4f}", flush=True)
            if spent > args.budget:
                raise SystemExit(f"stopped: spent ${spent:.4f}, over the ${args.budget} budget")
    print("openrouter done", done, f"${spent:.4f}", "errors", len(list(cache.glob("*.error"))))


def run_gemini(args):
    cache = OUT / "gemini"
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "schema.json").write_text(json.dumps(GEMINI_SCHEMA))
    rows = json.loads((OUT / "manifest.json").read_text())
    leaks = leaked_names(rows)
    if leaks:
        raise SystemExit(f"refusing to run: {len(leaks)} clip names reveal labels, e.g. {leaks[0]}; run anonymise first")
    if args.limit:
        rows = rows[: args.limit]
    done = 0
    with ThreadPoolExecutor(args.workers) as pool:
        for status in pool.map(lambda r: gemini_one(r, cache), rows):
            done += 1
            if done % 20 == 0:
                print("gemini", done, len(rows), flush=True)
    print("gemini errors", len(list(cache.glob("*.error"))))


def disagreement(row, judges):
    mixtures = {name: np.array(j["mixture"]) for name, j in judges.items() if j and "mixture" in j}
    if row["reference"].get("mixture") is not None:
        mixtures["reference"] = np.array(row["reference"]["mixture"])
    names = sorted(mixtures)
    pairs = [jensen_shannon(mixtures[a], mixtures[b]) for i, a in enumerate(names) for b in names[i + 1:]]
    tops = {name: EMOTIONS[int(np.argmax(m))] for name, m in mixtures.items()}
    dimensional = [judges[n] for n in ("dimensional", "gemini") if judges.get(n)]
    gap = float(np.mean([abs(dimensional[0][k] - dimensional[1][k]) for k in ("valence", "arousal")])) if len(dimensional) == 2 else 0.0
    return {"score": float(np.mean(pairs)) + gap / 4, "mean_pairwise_js": float(np.mean(pairs)), "valence_arousal_gap": gap,
            "tops": tops, "distinct_tops": len(set(tops.values()))}


def auc(scores, labels):
    scores, labels = np.asarray(scores, float), np.asarray(labels, int)
    positive, negative = scores[labels == 1], scores[labels == 0]
    if not len(positive) or not len(negative):
        return None
    wins = (positive[:, None] > negative[None, :]).sum() + 0.5 * (positive[:, None] == negative[None, :]).sum()
    return float(wins / (len(positive) * len(negative)))


def sarcasm_report(rows):
    if not rows:
        return {}
    rated = [r for r in rows if "gemini" in r["judges"]]
    return {"clips": len(rows), "gemini_rated": len(rated),
            "gemini_auc": auc([r["judges"]["gemini"]["sarcasm"] for r in rated], [r["reference"]["sarcasm"] for r in rated])}


def human_dimension_report(rows):
    if len(rows) < 3:
        return {}
    report = {}
    for judge in ("gemini", "dimensional"):
        rated = [r for r in rows if judge in r["judges"]]
        if len(rated) < 3:
            continue
        for key in ("valence", "arousal"):
            report[f"{judge}_{key}_r"] = float(np.corrcoef([r["judges"][judge][key] for r in rated], [r["reference"][key] for r in rated])[0, 1])
    return report


def analyse(args):
    rows = json.loads((OUT / "manifest.json").read_text())
    load = lambda name: json.loads((OUT / name).read_text()) if (OUT / name).exists() else {}
    e2v, dim = load("emotion2vec.json"), load("dimensional.json")
    gemini = {p.stem: json.loads(p.read_text()) for p in (OUT / "gemini").glob("*.json") if p.stem != "schema"}
    scored, stats = [], {}
    for row in rows:
        judges = {"emotion2vec": e2v.get(row["id"]), "dimensional": dim.get(row["id"]), "gemini": gemini.get(row["id"])}
        if not (judges["emotion2vec"] and judges["dimensional"]):
            continue
        judges = {k: v for k, v in judges.items() if v}
        verdict = disagreement(row, judges)
        scored.append({**row, "judges": judges, "disagreement": verdict})
        for name in [n for n in ("emotion2vec", "gemini") if n in judges]:
            bucket = stats.setdefault(row["dataset"], {}).setdefault(name, {"n": 0, "matches_intended": 0, "js_to_reference": 0.0})
            if row["reference"].get("mixture") is None:
                continue
            bucket["n"] += 1
            bucket["matches_intended"] += verdict["tops"][name] == ALIASES.get(row["reference"]["intended"], row["reference"]["intended"])
            bucket["js_to_reference"] += jensen_shannon(judges[name]["mixture"], row["reference"]["mixture"])
    for dataset, judges in stats.items():
        for bucket in judges.values():
            bucket["matches_intended"] /= max(bucket["n"], 1)
            bucket["js_to_reference"] /= max(bucket["n"], 1)
    pairs = [(r["judges"]["dimensional"], r["judges"]["gemini"]) for r in scored if "gemini" in r["judges"]]
    correlation = {k: float(np.corrcoef([a[k] for a, _ in pairs], [b[k] for _, b in pairs])[0, 1]) for k in ("valence", "arousal", "dominance")} if len(pairs) > 2 else {}
    scored.sort(key=lambda r: -r["disagreement"]["score"])
    summary = {"clips_scored": len(scored), "per_dataset": stats, "dimensional_vs_gemini_correlation": correlation,
               "sarcasm": sarcasm_report([r for r in scored if r["dataset"] == "mustard"]),
               "human_dimensions": human_dimension_report([r for r in scored if r["dataset"] == "mustard"]),
               "contentious_threshold": scored[min(args.top, len(scored)) - 1]["disagreement"]["score"] if scored else None}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    (OUT / "contentious.json").write_text(json.dumps(scored[: args.top], indent=1))
    (OUT / "scored.json").write_text(json.dumps(scored, indent=1))
    print(json.dumps(summary, indent=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["build", "build-extra", "anonymise", "emotion2vec", "dimensional", "gemini", "openrouter", "analyse"])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--top", type=int, default=60)
    parser.add_argument("--budget", type=float, default=3.0)
    args = parser.parse_args()
    {"build": build, "build-extra": build_extra, "anonymise": anonymise, "emotion2vec": run_emotion2vec, "dimensional": run_dimensional, "gemini": run_gemini, "openrouter": run_openrouter, "analyse": analyse}[args.mode](args)


if __name__ == "__main__":
    main()
