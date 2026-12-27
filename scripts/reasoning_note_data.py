import hashlib
import json
import sys
import zipfile
from pathlib import Path

from reasoning_note_archive import (
    ARCHIVE,
    OUT,
    ROOT,
    SPLITS,
    encode,
    entries,
    require,
    sha,
    write,
)
from reasoning_note_units import Utterance, segment_note

ARCHIVE_SHA = "7a457d4f4171a5b08e1f75456e406db66d962ad2a7f592fa722e064ae661b530"
DEMO = ROOT / "out/encoder_v6/note_demo/ES2003a_combo/words.json"
DEMO_SHA = "d1a7ad27c668238b383b8fded2d650e1dab301650fe11c6120c7a98fa08d076e"
DEMO_ID = "ES2003a"
SPLIT_NAMES = ("specific_query_list", "general_query_list")
BLIND = OUT / "blind"


def checksum(value):
    return hashlib.sha256(encode(value)).hexdigest()


def index_names():
    with zipfile.ZipFile(ARCHIVE) as archive:
        return {
            split: [Path(item).stem for item in entries(archive, split)]
            for split in SPLITS
        }


def identifier(split, name):
    return checksum([split, name])[:20]


def items(meeting):
    return [
        question
        for key in SPLIT_NAMES
        for question in meeting["explainable_qmsum"][key]
    ]


def source(meeting):
    seen = set()
    for turn in meeting["meeting_transcripts"]:
        for sentence in turn["sentence_level_content"]:
            key = (sentence["turn_index"], sentence["sent_index"])
            require(
                key not in seen and all(type(v) is int and v >= 0 for v in key),
                "Duplicate sentence index",
            )
            seen.add(key)
            text = sentence["dialogue_sentence"]
            require(isinstance(text, str), "Unexpected sentence format")
            if text.strip():
                yield key, Utterance(text, turn["speaker"] or None)


def expose(rows, questions):
    return {
        "units": [[row.text, row.speaker, row.start_ms, row.end_ms] for row in rows],
        "questions": list(questions),
    }


def redacted(meeting):
    return expose((u for _, u in source(meeting)), (q["query"] for q in items(meeting)))


def open_input(path):
    data = json.loads(path.read_bytes())
    require(data.keys() == {"units", "questions"}, "Unexpected fields in blind input")
    require(all(len(row) == 4 for row in data["units"]), "Unexpected unit fields")
    questions = data["questions"]
    require(
        all(isinstance(q, str) and q.strip() for q in questions), "Invalid question"
    )
    return tuple(Utterance(*u) for u in data["units"]), tuple(questions)


def input_path(split, name):
    return BLIND / split / (identifier(split, name) + ".json")


def prepare(splits):
    require(sha(ARCHIVE) == ARCHIVE_SHA, "Changed upstream data")
    with zipfile.ZipFile(ARCHIVE) as archive:
        stem_sets = {
            split: {Path(n).stem for n in entries(archive, split)} for split in SPLITS
        }
        require(
            len(set.union(*stem_sets.values())) == sum(SPLITS.values()),
            "Repeated meeting",
        )
        for split in splits:
            manifest = {}
            for path in entries(archive, split):
                name = Path(path).stem
                public = redacted(json.loads(archive.read(path)))
                target = input_path(split, name)
                write(target, encode(public))
                manifest[target.stem] = sha(target)
                if name == DEMO_ID:
                    require(
                        split == "train" and sha(DEMO) == DEMO_SHA, "Unexpected demo"
                    )
                    demo = expose(
                        segment_note(json.loads(DEMO.read_bytes())), public["questions"]
                    )
                    write(input_path("demo", DEMO_ID), encode(demo))
            write(OUT / (split + "_inputs.json"), encode(manifest))
            print(split, len(manifest), checksum(manifest), flush=True)


def main():
    splits = sys.argv[1:]
    require(
        splits and len(set(splits)) == len(splits) and set(splits) <= SPLITS.keys(),
        "Supply distinct official splits",
    )
    prepare(splits)


if __name__ == "__main__":
    main()
