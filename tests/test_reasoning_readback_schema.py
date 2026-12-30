import hashlib
import json
from collections import Counter, defaultdict
from zipfile import ZipFile

import pytest

from scripts import reasoning_readback_lock as lock
from scripts import reasoning_readback_schema as schema


def fixture(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    release = lock.ROOT / "release"
    release.mkdir(parents=True)
    speaker = {"spkr": "s7", "cond": "l", "utterance": "bbaf2n", "transcription": "None",
               "secret_annotation": "sensitive_value"}
    words = ["sil", "bin", "blue", "at", "F", "two", "now", "sil"]
    track = [{"word": w, "start": index * 0.2, "end": (index + 1) * 0.2}
             for index, w in enumerate(words)]
    inputs = {"json": {"meta/s7.json": [speaker, {**speaker, "cond": "p", "transcription": "bbaf2p"}]},
              "alignment": {"x/s7_l_bbaf2n.json": {"words": track},
                            "x/s7_p_bbaf2p.json": {"words": track}}}
    stamps = {}
    plan = {"sources": {"md5": {}}}
    for kind, files in inputs.items():
        path = release / lock.entry_name(kind)
        with ZipFile(path, "w") as zipped:
            for name, value in files.items():
                zipped.writestr(name, json.dumps(value))
        raw = path.read_bytes()
        md5 = hashlib.md5(raw, usedforsecurity=False).hexdigest()
        stamps[kind] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(), "md5": md5}
        plan["sources"]["md5"][path.name] = md5
    return plan, stamps


def test_only_aggregates_and_separate_filename_vs_actual_counts(tmp_path, monkeypatch):
    report = schema.evaluate(*fixture(tmp_path, monkeypatch))
    assert report["pass"] and not report["audio_accessed"] and not report["independent_listening"]
    assert report["join"] == {"matched": 1, "metadata_only": 1, "alignment_only": 1, "alignment_duplicates": 0,
                              "transcript_keys_in_alignment": 1, "transcript_keys_only_in_alignment": 1}
    assert report["lexical_coverage"]["$/words/[]/word"] == {"six_match": 1, "six_differ": 1}
    assert report["metadata"]["actual_kinds"] == {"marker_none": 1, "command": 1}
    assert report["metadata"]["events"]["explicit_different"] == 1
    assert report["alignment_fields"]["$/words/[]/word"]["quiet_sil"] == 4
    for secret in ("secret_annotation", "sensitive_value", "bbaf2n", "bbaf2p", "s7", "blue", "bin blue"):
        assert secret not in json.dumps(report)


def test_altered_second_archive_rejected(tmp_path, monkeypatch):
    plan, stamps = fixture(tmp_path, monkeypatch)
    stamps["alignment"]["sha256"] = "1" * 64
    with pytest.raises(lock.Stop, match="archive_digest"):
        schema.evaluate(plan, stamps)


def test_tuple_alignment_and_unknown_lexical_column():
    observed = defaultdict(Counter)
    profile = defaultdict(Counter)
    schema.walk({"hidden": [[0, 1, w] for w in "bin blue at F zero now".split()]},
                "bbafzn", profile, observed)
    assert observed["$/<unknown>/[]/2"] == {"six_match": 1}
    schema.assess_column(observed, "bad", "blue bin at F zero now".split(), "bbafzn")
    assert observed["bad"] == {"six_unrecognized": 1}
    assert "hidden" not in json.dumps(profile)


def test_only_predecessor_and_metadata_are_pinned():
    _, identity, stamps = schema.binding()
    assert identity["previous"] == schema.CENSUS
    assert set(stamps) == {"json", "alignment"}
    assert {k: row["sha256"] for k, row in stamps.items()} == schema.PINS
