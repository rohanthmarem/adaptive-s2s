import argparse
import json
from pathlib import Path

import numpy as np
from v6_focus_align import read_clip
from v6_focus_features import describe
from v6_focus_probe import (
    MODELS,
    comparisons,
    fit,
    judge,
    localization,
    predict,
    prepare,
)
from v6_focus_source import BASE, SPEC, WORK, sha, stress

from adaptive_s2s.word_focus import WordFocus, encoder_digest, quantize_focus

PROTOCOL = BASE / "experiments/encoder_v6/focus_transfer_protocol.json"
RECIPE = json.loads(PROTOCOL.read_text())


def coded(scores):
    quantized = {}
    for key, row in scores.items():
        codes = quantize_focus(list(row.values()))
        quantized[key] = dict(zip(row, (codes.astype(float) - 1) / 254., strict=True))
    return quantized


def differences(queries, view, margins, left, right):
    def decisions(source):
        x, y = np.array([[source[fold, view, key].get(word, np.nan) for key in (a, b)]
                         for a, b, word, fold, _ in queries]).T
        return judge(x, y, np.array([margins[fold]["margin"] for _, _, _, fold, _ in queries]))

    return int(np.count_nonzero(decisions(left) != decisions(right)))


def form_bank(samples):
    text, spans, n = {}, {}, 0
    blocks = {k: [] for k in next(iter(samples.values()))[1]}
    for key, (tokens, features) in samples.items():
        if features.keys() != blocks.keys() or any(len(x) != len(tokens) for x in features.values()):
            raise ValueError("Word feature count mismatch")
        text[key] = tokens
        spans[key] = slice(n, n + len(tokens))
        for k, v in features.items():
            blocks[k].append(v)
        n += len(tokens)
    return text, spans, {k: np.concatenate(values) for k, values in blocks.items()}


def word_spans(tokens):
    result = {}
    at = 0
    for key, values in tokens.items():
        result[key] = slice(at, at + len(values))
        at += len(values)
    return result, at


def write_views(path, inputs, header):
    arrays, words = {}, {}
    for name, (text, spans, values) in inputs.items():
        expected, count = word_spans(text)
        if expected != spans or any(len(x) != count or x.ndim != 2 for x in values.values()):
            raise ValueError("Missing feature rows")
        words[name] = text
        arrays.update({name + "/" + k: a for k, a in values.items()})
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, header=json.dumps(header), words=json.dumps(words), **arrays)
    tmp.replace(path)


def read_views(path, header):
    result = {}
    with np.load(path, allow_pickle=False) as data:
        if json.loads(str(data["header"])) != header:
            raise ValueError("Different ASR feature inputs")
        for name, text in json.loads(str(data["words"])).items():
            spans, count = word_spans(text)
            prefix = name + "/"
            arrays = {k[len(prefix):]: data[k] for k in data.files if k.startswith(prefix)}
            if not arrays or any(len(x) != count or x.ndim != 2 or not np.isfinite(x).all() for x in arrays.values()):
                raise ValueError("Missing feature rows")
            result[name] = text, spans, arrays
    return result


def views(work, clips, folder, arm):
    import torch

    from adaptive_s2s.affect_runtime import AffectRuntime
    from adaptive_s2s.causal_prosody import (
        DEFAULT_CAUSAL_MODEL,
        extract_causal_frames,
        load_causal_student,
    )
    from adaptive_s2s.note_codec import LABELS

    torch.set_num_threads(1)
    fields = json.loads((work / "features/features.json").read_text())
    if (fields["encoder"] != encoder_digest(folder) or fields["v5"] != sha(DEFAULT_CAUSAL_MODEL)
            or fields["readout"] != sha(folder / "readout.pt")):
        raise ValueError("Unexpected evaluation weights")
    records = json.loads((work / "whisper.json").read_text())
    engine = AffectRuntime.load(folder)
    old = load_causal_student(DEFAULT_CAUSAL_MODEL)[0].eval()
    lag = engine.units.lag
    sources = {k: {} for k in arm}
    if set(records) != {c["id"] for c in clips if c["split"] == "benchmark"}:
        raise ValueError("Missing or extra test recordings")
    asr_sha = sha(Path(__file__).with_name("v6_focus_asr.py"))
    with torch.inference_mode():
        for row in clips:
            k = row["id"]
            if k not in records:
                continue
            source = records[k]["source"]
            if source["source"] != SPEC["sources"] or source["program"] != asr_sha:
                raise ValueError("Unexpected transcript versions")
            frames = extract_causal_frames(read_clip(work, row))[0]
            x = torch.from_numpy(frames[:len(frames) // 4 * 4])[None]
            previous = old.encode_ticks(x)[0].numpy()
            current = engine.model.encode(x)[0][0]
            data = engine.units.timeline(current, [])["tokens"]
            ids = np.array([[t.get(label, -1) for label in LABELS] for t in data], dtype=np.int16)
            for mode in arm:
                tokens = [word for word, a, b in records[k][mode]]
                times = [(a, b) for word, a, b in records[k][mode]]
                h = current[lag:].numpy()
                blocks = describe(tokens, times, frames, previous, None, h, ids)
                sources[mode][k] = tokens, blocks
    return {name: form_bank(rows) for name, rows in sources.items()}


def fit_completed_head(bank, clips, folder, dest):
    _, spans, data = bank["aligned"]
    x = np.column_stack([data[k] for k in MODELS["alpha157"]])
    y = np.full(len(x), -1)
    for clip in clips:
        if clip["split"] == "probe":
            y[spans[clip["id"]]] = stress(clip["text"])
    train = np.flatnonzero(y >= 0)
    classifier = fit(x, y, train)
    width = data["alpha157"].shape[1] // 4
    head = WordFocus(width, classifier.beta, classifier.bias, 2)
    head.save(dest, folder)
    return {"words": len(train), "marked": int(y[train].sum()), "graph": encoder_digest(folder),
                "width": width, "bytes": dest.stat().st_size, "all_training_actors": True, "test_evaluated": False}


def run(work, encoder, destination, head, *, extract_only=False):
    clips, annotations, bank, queries = prepare(work, work / "features")
    truth = np.array([{"[[A]]": 1, "[[B]]": -1, "[[Tie]]": 0}[a["answer"]] for a in annotations])
    cache = work / "timed_features.npz"
    header = {"whisper": sha(work / "whisper.json"), "manifest": sha(work / "features/features.json"),
                  "graph": encoder_digest(encoder), "readout": sha(encoder / "readout.pt"), "method": sha(Path(__file__)),
                  "asr": sha(Path(__file__).with_name("v6_focus_asr.py"))}
    if extract_only or not cache.exists():
        inputs = views(work, clips, encoder, ["whisper", "realigned"])
        write_views(cache, inputs, header)
        if extract_only:
            return
    else:
        inputs = read_views(cache, header)
    report = {"protocol": sha(PROTOCOL), "asr": sha(work / "whisper.json"), "systems": {}}
    for model in RECIPE["models"]:
        scores_by_view = {}
        for variant, asr in inputs.items():
            margins, scores = predict(model, {"aligned": bank["aligned"], "asr": asr}, clips, queries)
            quantized = coded(scores)
            full = comparisons(queries, truth, margins, scores)
            reduced = comparisons(queries, truth, margins, quantized)
            locate = localization(clips, scores)
            low_precision = localization(clips, quantized)
            for view, key in [("aligned", "reference"), ("asr", variant)]:
                if key in scores_by_view:
                    continue
                metric = {k: full[view][k] for k in ["all", "covered", "same_words", "same_position"]}
                metric["localization"] = locate[view]
                if model == "alpha157":
                    metric["focus_byte"] = {"all": reduced[view]["all"], "covered": reduced[view]["covered"],
                                                "localization": low_precision[view],
                                                "changed": differences(queries, view, margins, scores, quantized)}
                scores_by_view[key] = metric
            print(model, variant, full["asr"]["all"]["covered"], round(full["asr"]["all"]["balanced"], 5), flush=True)
        report["systems"][model] = scores_by_view
    report["demo"] = fit_completed_head(bank, clips, encoder, head)
    destination.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--out", type=Path, default=WORK / "transfer.json")
    parser.add_argument("--head", type=Path, default=WORK / "focus.npz")
    parser.add_argument("--extract-only", action="store_true")
    options = parser.parse_args()
    run(options.work, WORK.parent / "alpha157", options.out, options.head, extract_only=options.extract_only)
