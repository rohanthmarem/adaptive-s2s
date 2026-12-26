import argparse
import json
from pathlib import Path

import numpy as np
from v6_focus_align import read_clip, spans
from v6_focus_source import SPEC, WORK, sha, words


def segments(items):
    result = []
    for name, start, end in items:
        if not 0 <= start <= end < np.inf:
            raise ValueError("Invalid ASR timing")
        tokens = words(name.replace("’", "'"))
        lengths = np.cumsum([0] + [len(t) for t in tokens])
        if tokens:
            bounds = (50 * start + max(1., 50 * (end - start)) * lengths / lengths[-1]).tolist()
            result.extend(zip(tokens, bounds[:-1], bounds[1:], strict=True))
    return result


def transcribe(work):
    from benchmark_policy_check_asr import WEIGHTS, recognizer
    from faster_whisper import WhisperModel
    from faster_whisper.utils import _MODELS

    from adaptive_s2s.asr import WhisperASR, cached_model_path

    src = work / "sources.json"
    if sha(src) != SPEC["sources"]:
        raise ValueError("Different clips")
    rows = [r for r in json.loads(src.read_text()) if r["split"] == "benchmark"]
    engine = WhisperASR("base.en")
    folder = Path(cached_model_path(_MODELS[engine.model_name]))
    engine._model = WhisperModel(str(folder), device="cpu", compute_type="int8", cpu_threads=1, local_files_only=True)
    session, vocab = recognizer()
    chars = {v: k for k, v in vocab.items()}
    cache = work / "whisper"
    cache.mkdir(exist_ok=True)
    source = dict(source=sha(src), whisper=sha(folder / "model.bin"), ctc=WEIGHTS, program=sha(Path(__file__)))
    records = {}
    for i, row in enumerate(rows):
        target = cache / (row["id"] + ".json")
        if target.exists() and (item := json.loads(target.read_text()))["source"] == source:
            records[row["id"]] = item
            continue
        wave = read_clip(work, row)
        transcript = engine.transcribe(wave)
        raw = segments([(w.text, float(w.start), float(w.end)) for w in transcript.words])
        normalized = (wave - wave.mean()) / np.sqrt(wave.var() + 1e-7)
        scores = session.run(None, {"input_values": normalized[None]})[0][0]
        tokens = [t[0] for t in raw]
        aligned = []
        if tokens:
            text = "|".join(tokens).upper()
            if len(text) + sum(a == b for a, b in zip(text, text[1:])) <= len(scores):
                timing, _ = spans(scores, chars, tokens)
                aligned = [(word, a, b) for word, (a, b) in zip(tokens, timing, strict=True)]
        records[row["id"]] = dict(source=source, whisper=raw, realigned=aligned)
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(records[row["id"]], allow_nan=False))
        tmp.replace(target)
        if not i % 25:
            print("processed", i + 1, flush=True)
    (work / "whisper.json").write_text(json.dumps(records, sort_keys=True))
    print("clips", len(records), "aligned", sum(bool(r["realigned"]) for r in records.values()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--work", type=Path, default=WORK)
    transcribe(cli.parse_args().work)
