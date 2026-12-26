import argparse
import json
import math
from pathlib import Path

import numpy as np
from v6_focus_align import read_clip
from v6_focus_probe import comparisons, localization, predict, prepare
from v6_focus_source import BASE, WORK, sha
from v6_packet_audit import replay

from adaptive_s2s.note_codec import NoteCodec
from adaptive_s2s.types import Transcript, Word
from adaptive_s2s.word_focus import WordFocus, encoder_digest

ROOT = BASE / "experiments/encoder_v6"
PROTOCOL = ROOT / "focus_transfer_protocol.json"
SOURCES = ("whisper", "realigned")
CONTEXTS = ("turn", "note")


def fold_key(actors):
    if not 1 <= len(actors) <= 2 or not set(actors) <= {"ex01", "ex02", "ex03", "ex04"}:
        raise ValueError("Invalid actor holdout")
    return "+".join(sorted(actors))


def as_transcript(values):
    words = []
    for name, start, end in values:
        if not name or not 0 <= start < end < math.inf:
            raise ValueError("Invalid ASR span")
        words.append(Word(name, start / 50, end / 50))
    return Transcript(" ".join(w.text for w in words), words)


def byte_scores(words):
    result = {}
    for word in words:
        if "focus_id" in word:
            code = word["focus_id"]
            if type(code) is not int or not 1 <= code <= 255:
                raise ValueError("Expected a valid focus byte")
            name = word["text"]
            value = (code - 1) / 254
            result[name] = max(value, result.get(name, 0.))
    return result


def spoken_scores(words, *, split_numbers=True):
    from v6_note_alignment import lexical

    return byte_scores({**row, "text": name} for row in words
                       if split_numbers or not any(c.isdigit() for c in row["text"])
                       for name in lexical(row["text"]))


def build_heads(work, folder, encoder):
    clips, _, bank, queries = prepare(work, work / "features")
    folder.mkdir(parents=True, exist_ok=True)
    width = bank["aligned"][2]["alpha157"].shape[1] // 4
    hashes = {}

    def store(actors, classifier):
        key = fold_key(actors)
        path = folder / (key + ".npz")
        WordFocus(width, classifier.beta, classifier.bias, 2).save(path, encoder)
        hashes[key] = sha(path)

    margins, _ = predict("alpha157", {"aligned": bank["aligned"]}, clips, queries, save_probe=store)
    actual = {fold_key(k): v for k, v in margins.items()}
    reference = json.loads((ROOT / "focus.json").read_text())["systems"]["alpha157"]["calibration"]
    if actual != reference:
        raise ValueError("Fold margins moved")
    data = {"heads": hashes, "encoder": encoder_digest(encoder), "margins": actual,
            "training": sha(work / "features/features.json"), "probe": sha(Path(__file__).with_name("v6_focus_probe.py"))}
    (folder / "manifest.json").write_text(json.dumps(data, indent=2) + "\n")
    print("heads", len(hashes), "width", width, flush=True)


def recover_heads(work, encoder, folder, queries):
    fields = json.loads((folder / "manifest.json").read_text())
    keys = {q[3] for q in queries}
    expected = {fold_key(k) for k in keys}
    if (fields["training"] != sha(work / "features/features.json") or fields["encoder"] != encoder_digest(encoder)
            or fields["probe"] != sha(Path(__file__).with_name("v6_focus_probe.py"))
            or set(fields["heads"]) != expected or set(fields["margins"]) != expected):
        raise ValueError("Different fold or model")
    models, margins = {}, {}
    for actors in sorted(keys, key=fold_key):
        key = fold_key(actors)
        path = folder / (key + ".npz")
        if sha(path) != fields["heads"][key]:
            raise ValueError("Head changed")
        models[actors] = WordFocus.load(path, encoder)
        margins[actors] = fields["margins"][key]
    return models, margins


def evaluate(work, folder, encoder, out, *, pipeline=False):
    import torch
    from v6_note_alignment import PronouncedFocus
    from v6_tokens import note_states

    from adaptive_s2s.affect_runtime import AffectRuntime

    torch.set_num_threads(1)
    clips, annotations, _, queries = prepare(work, work / "features")
    truth = np.array([{"[[A]]": 1, "[[B]]": -1, "[[Tie]]": 0}[a["answer"]] for a in annotations])
    reference = json.loads((ROOT / "focus_transfer.json").read_text())
    if reference["asr"] != sha(work / "whisper.json") or reference["protocol"] != sha(PROTOCOL):
        raise ValueError("Changed words or protocol")
    sources = SOURCES
    records = json.loads((work / "whisper.json").read_text())
    if pipeline:
        from v6_stress_asr import clips as inputs
        from v6_stress_decode import method, timed

        sources = ("native", "spoken", "ctc")
        records = {}
        for row in inputs("expresso"):
            times = dict(timed("expresso", row))
            records[row["id"]] = {"native": times["raw"], "spoken": times["raw"], "ctc": times["realigned"]}
    heads, margins = recover_heads(work, encoder, folder, queries)
    runtime = AffectRuntime.load(encoder)
    codec = NoteCodec.load(NoteCodec.from_units(runtime.units).serialize())
    cases = [c for c in clips if c["split"] == "benchmark"]
    if set(records) != {r["id"] for r in cases}:
        raise ValueError("Incomplete test set")
    totals = {}
    scores, exact = {}, {}
    for context in CONTEXTS:
        for source in sources:
            scores[context, source] = {}
            exact[context, source] = {}
            totals[context, source] = {"utterances": 0, "packets": 0, "words": 0, "focus": 0, "max_error": 0.,
                                       "bytes": 0, "tokens": 0}
    for i, item in enumerate(cases):
        k = item["id"]
        speaker = item["speaker_id"]
        wave = read_clip(work, item)
        for context in CONTEXTS:
            for source in sources:
                counts = totals[context, source]
                data = records[k][source]
                text = data if pipeline else as_transcript(data)
                trace, hidden = note_states(wave, runtime, runtime.units, text, 1, context)
                for fold, head in heads.items():
                    if speaker not in fold:
                        continue
                    scorer = PronouncedFocus(head) if pipeline and source != "native" else head
                    scorer.attach(trace, hidden.numpy())
                    read, info = replay(codec, trace)
                    counts["packets"] += 1
                    counts["max_error"] = max(counts["max_error"], info["tone_error"])
                    if len(fold) == 1:
                        counts["utterances"] += 1
                        for name in ("tokens", "words", "focus"):
                            counts[name] += info[name]
                        counts["bytes"] += info["packet_bytes"]
                    if pipeline:
                        scores[context, source][fold, "asr", k] = spoken_scores(read["words"])
                        exact[context, source][fold, "asr", k] = spoken_scores(read["words"], split_numbers=False)
                    else:
                        scores[context, source][fold, "asr", k] = byte_scores(read["words"])
        if i % 40 == 0:
            print("clips", i + 1, flush=True)
    results = {}
    for context in CONTEXTS:
        results[context] = {}
        for source in sources:
            stats = totals[context, source]
            if stats["utterances"] != len(cases) or stats["max_error"] > 2e-6:
                raise ValueError("Incomplete or inaccurate decoding")
            bank = scores[context, source]
            summary = comparisons(queries, truth, margins, bank, views=("asr",))["asr"]
            locate = localization(clips, bank, views=("asr",))["asr"]
            results[context][source] = {"packet": stats, "localization": locate, **summary}
            if pipeline:
                fixed = comparisons(queries, truth, margins, exact[context, source], views=("asr",))
                results[context][source]["without_numbers"] = fixed["asr"]["all"]
            print(context, source, summary["all"]["covered"], summary["all"]["balanced"], stats["focus"])
    report = {"protocol": sha(PROTOCOL), "transfer": sha(ROOT / "focus_transfer.json"),
              "encoder": encoder_digest(encoder), "readout": sha(encoder / "readout.pt"),
              "folds": sha(folder / "manifest.json"), "chunk": 1, "results": results}
    if pipeline:
        report["pipeline"] = method()
        report["number_mapping"] = "one shared code per written word"
    out.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--heads", type=Path, default=WORK / "folds")
    parser.add_argument("--out", type=Path, default=WORK / "packets.json")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--fit", action="store_true")
    options.add_argument("--pipeline", action="store_true")
    args = parser.parse_args()
    if args.fit:
        build_heads(args.work, args.heads, WORK.parent / "alpha157")
    else:
        evaluate(args.work, args.heads, WORK.parent / "alpha157", args.out, pipeline=args.pipeline)
