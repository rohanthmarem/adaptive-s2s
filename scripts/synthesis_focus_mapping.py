from __future__ import annotations

import csv
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from synthesis_focus_study import RESULTS, corpus, digest, sha, write_json
from adaptive_s2s.tts import SENTENCE_GAP
from inkling_duplex.synthesis_focus_native import phone_words


def diagnose():
    from kokoro_onnx.tokenizer import Tokenizer

    t = Tokenizer()
    evidence = RESULTS / "focus_one.csv"
    with evidence.open() as stream:
        prior = [row for row in csv.DictReader(stream) if row["arm"] == "neutral"]
    old = {row["pair"]: row["mapped"] == "True" for row in prior}
    counts, losses = Counter(), []
    for row in corpus():
        sentences = SENTENCE_GAP.split(row["text"])
        groups = []
        words = []
        ipa = []
        for sentence in sentences:
            phones = " ".join(t.phonemize(sentence).split())
            ipa.append(phones)
            if len(t.tokenize(phones)) != len(phones):
                raise ValueError("Unknown phones")
            spans = phone_words(sentence, phones)
            words.extend(spans)
            for a, b in zip(spans, spans[1:]):
                if a.end == b.start:
                    groups.append(dict(
                        written=[a.text, b.text], group=phones[a.start:b.end],
                        split=[phones[a.start:a.end], phones[b.start:b.end]],
                    ))
        mapped = [w.text for w in words] == row["words"]
        before = [v for k, v in old.items() if k.startswith(row["id"] + "-")]
        if len(before) != 2 or len(set(before)) != 1:
            raise ValueError("Expected matched original voices for each sentence")
        counts["sentences"] += 1
        counts["prior_mapped"] += int(before[0])
        counts["native_text_mapped"] += int(mapped)
        counts["target_nuclei"] += sum(
            mapped and words[i].vowel_start < words[i].vowel_end for i in row["targets"].values()
        )
        if not before[0] or not mapped:
            losses.append(dict(
                id=row["id"], prior=before[0], native=mapped, joins=groups,
                phones_sha256=sha("\n".join(ipa).encode()),
            ))
    return dict(
        stage="prior_panel_text_mapping_only", neural_calls=0, counts=dict(counts), mismatches=losses,
        rows=digest(evidence), script=digest(Path(__file__)),
        versions={k: version(k) for k in ("kokoro-onnx", "espeakng-loader", "phonemizer")},
        dictionary="https://github.com/espeak-ng/espeak-ng/blob/master/dictsource/en_list#L5202-L5250",
    )


if __name__ == "__main__":
    report = diagnose()
    write_json(RESULTS / "focus_native_mapping.json", report)
    print(report["counts"])
