import argparse
import json
import mmap
from collections import Counter
from pathlib import Path

from scripts import policy_confidence_panel as panel
from scripts import policy_selective_native_data as data
from scripts import policy_selective_native_score as score

OUTPUT = data.ROOT / "provenance.json"


def identifiers(source, chosen):
    rows = []
    for fields in data.spans(source):
        key = data.project_value(source, fields, "key")
        filename = data.project_value(source, fields, "file")
        uid = panel.digest(panel.packed([key, panel.digest(filename)]))
        a, b = fields[b'"file_path"']
        path = json.loads(source[a:b]).replace("\\", "/")
        question = None
        if uid in chosen:
            a, b = fields[b'"question"']
            question = panel.sha(source[a:b])
        rows.append((key, filename, path, question))
    return rows


def check(whisper, google):
    by_id = {r[0]: r for r in google}
    by_file = {r[1]: r for r in google}
    by_path = {r[2]: r for r in google}
    n = len(whisper)
    if (
        len(by_id) != n or len(by_file) != n or len(by_path) != n
        or len(google) != n or len({x[0] for x in whisper}) != n
    ):
        raise ValueError("Expected unique canonical IDs and Google paths")
    selected = [i for i, row in enumerate(whisper) if row[3] is not None]

    def compare(indices):
        counts = Counter()
        for i in indices:
            key, name, path, question = whisper[i]
            other = by_id.get(key)
            counts["same_id_and_file_name"] += bool(other and other[1] == name)
            counts["same_ordinal_id"] += google[i][0] == key
            counts["same_file_name_id"] += name in by_file and by_file[name][0] == key
            counts["same_literal_path_id"] += path in by_path and by_path[path][0] == key
            counts["different_literal_path_id"] += path in by_path and by_path[path][0] != key
            counts["unmatched_literal_path"] += path not in by_path
            base = path.rsplit("/", 1)[-1]
            counts["different_path_basename_id"] += base in by_file and by_file[base][0] != key
            counts["whisper_file_id_prefix"] += name.split("_", 1)[0] == key
            counts["google_file_id_prefix"] += bool(other and other[1].split("_", 1)[0] == key)
            if question is not None:
                counts["selected_equal_question_digest"] += bool(other and other[3] == question)
            for offset in (-1, 1):
                if 0 <= i + offset < n:
                    counts[f"shift_{offset}_overlap"] += 1
                    counts[f"shift_{offset}_different_id"] += google[i + offset][0] != key
        return {"n": len(indices), **counts}

    return {
        "all": compare(range(n)),
        "selected": compare(selected),
        "whisper_distinct_paths": len({r[2] for r in whisper}),
        "google_distinct_paths": len(by_path),
        "whisper_paths_point_to_final_filename": sum(
            r[2].rsplit("/", 1)[-1] == whisper[-1][1] for r in whisper
        ),
    }


def audit():
    data.locked(score.RESULT)
    chosen = data.cohort()
    inputs = []
    for name in ("whisper", "google"):
        with data.metadata(name).open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as raw:
            inputs.append(identifiers(raw, chosen))
    stats = check(*inputs)
    if stats["selected"]["n"] != len(chosen):
        raise ValueError("Selection not fully covered")
    return {
        "scope": "post_score_public_metadata_only_no_realignment_no_audio",
        "unit": "released_transcripts_same_question_key_recording_unverified",
        "results": panel.fingerprint(score.RESULT),
        "implementation": panel.fingerprint(Path(__file__)),
        **stats,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["audit", "verify"])
    args = parser.parse_args()
    data.local()
    outcome = audit()
    if args.stage == "audit":
        panel.freeze(OUTPUT, outcome)
    if panel.read(OUTPUT) != outcome:
        raise ValueError("Provenance diagnostic changed")
    print(panel.packed(outcome))
