import json
import os
from dataclasses import replace

import numpy as np
import pytest

from scripts import ears_focus as study
from scripts import ears_focus_data as data
from scripts.ears_focus_data import Prompt, digest, immutable
from scripts.ears_focus_decode import ROLES
from scripts.ears_focus_guard import Sample, limits


def questions():
    definitions = [
        ("emphasis_clip", 'Which part emphasizes "three" more?', ("Neither", "First", "Second")),
        ("focus_fit", "Which question fits?", ("When were three added?", "How many were added today?")),
        ("focus_fit_context", "Does the stress fit?", ("No.", "Yes.")),
        ("correction_slot", "What changed?", ("Number", "Day")),
        ("stressed_word", "Which is stressed?", ('"three"', '"today"')),
        ("list_finished", "Are there more digits still to come?", ("No.", "Yes.")),
        ("query_or_confirm", "Is this a question?", ("Yes.", "No.")),
    ]
    for group, (task, question, options) in enumerate(definitions):
        for side in range(2):
            context = "When were three added?" if task == "focus_fit_context" else ""
            yield Prompt("prosody" if group else "compare_delivery", 2 * group + side,
                         task, question, options, context)


class SyntheticGamma:
    head = "focus"
    timing = "time"

    def states(self, key):
        return int(key[0])

    def align(self, state, words, seconds):
        return [(0., .25), (.25, .5), (.5, .75)]

    def codes(self, head, state, words, spans):
        return [51, 32, 95] if head == self.timing else [101, 39, 227] if state else [230, 37, 70]


def synthetic_trace(key):
    t = np.arange(75) / 100
    change = t >= .50 if key[0] else t < .25
    return study.Trace(t, 83. + 6 * change, -25. + 6 * change)


def test_serial_stages_resume_and_seal_without_raw_audio(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "WORK", tmp_path)
    monkeypatch.setattr(study, "SEAL", tmp_path / "seal.json")
    monkeypatch.setattr(study, "recordings", lambda rows: ((q, None) for q in rows))
    monkeypatch.setattr(study, "prepare", lambda q, _: tuple(np.array([(q.row + i) % 2]) for i in range(q.count)))
    monkeypatch.setattr(study, "Recognizer", lambda: lambda key: (["three", "added", "today"],
                                                                   [(0., .25), (.25, .5), (.5, .75)]))
    monkeypatch.setattr(study, "Gamma", SyntheticGamma)
    monkeypatch.setattr(study, "SentenceEncoder", lambda: lambda text: np.array([.2, .5, .8]))
    monkeypatch.setattr(study.Trace, "measure", staticmethod(synthetic_trace))
    rows = list(questions())
    monkeypatch.delenv("EARS_FOCUS_GUARD", raising=False)
    with pytest.raises(SystemExit):
        study.execute("listen", rows, "lock")
    monkeypatch.setenv("EARS_FOCUS_GUARD", str(os.getppid()))
    study.execute("listen", rows[:4], "lock")
    first = digest(study.location("listen", rows[0]))
    for stage in study.STAGES:
        study.execute(stage, rows, "lock")
        study.execute(stage, rows, "lock")
    assert digest(study.location("listen", rows[0])) == first
    with pytest.raises(ValueError):
        study.execute("listen", rows, "other")
    study.summarize(rows, "lock")
    study.summarize(rows, "lock")
    seal = json.loads(study.SEAL.read_text())
    assert set(seal["sha256"]) == set(ROLES)
    for role, sha in seal["sha256"].items():
        path = tmp_path / f"{role}.jsonl"
        assert digest(path) == sha
        results = [json.loads(line) for line in path.read_text().splitlines()]
        for row, output in zip(rows, results, strict=True):
            assert row.record(output["choice"]) == output
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["counts"]["source_clips"] == 14
    assert summary["counts"]["parts"] == 16
    assert not summary["errors"]
    assert not summary["fallback"]["primary"]
    assert summary["ms"]["serial_sum_primary_terminal"]["wall"]["n"] == 4
    assert summary["ms"]["serial_sum_primary_pair"]["cpu"]["n"] == 2
    with pytest.raises(ValueError):
        immutable(tmp_path / "primary.jsonl", b"overwritten")
    path = study.location("listen", rows[0])
    row = json.loads(path.read_bytes())
    row["result"][0]["words"][0] = "tampered"
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError):
        study.summarize(rows, "lock")


def test_failed_signal_keeps_a_row_and_all_role_counts():
    query = next(questions())
    clock = study.Timings()
    assert not study.listen(query, (), None, clock)
    assert clock.errors == ["prepare.ValueError"]
    result = study.decode(query, [], [], None, clock)
    assert result.keys() == set(ROLES)
    assert all(item["fallback"] and 0 <= item["index"] < len(query.options) for item in result.values())


def test_live_guards_are_stricter_at_launch_and_include_system_swapouts():
    state = Sample(7.2, 1000., 100., 90, 2)
    assert limits(state, state, 100., launch=True) is None
    assert limits(replace(state, available_gib=7.19), state, 100., launch=True) == "headroom"
    assert limits(replace(state, used_swap_mib=100.5), state, 100., launch=True) == "swap_growth"
    interactive = Sample(6.70, 900., 116., 90, 2)
    assert limits(interactive, state, 100., peak=754.99) is None
    assert limits(interactive, state, 100., peak=755.) == "worker_memory"
    assert limits(interactive, state, 100., peak=1390., cap=1390) == "worker_memory"
    for change, reason in (
        ({"available_gib": 6.69}, "headroom"), ({"level": 4}, "pressure"), ({"free_swap_mib": 899.}, "free_swap"),
        ({"used_swap_mib": 116.5}, "swap_growth"), ({"swapouts": 91}, "swap_growth"),
    ):
        assert limits(replace(interactive, **change), state, 100.) == reason


def test_real_arrow_nested_projection_never_exposes_paths_or_extra_fields(tmp_path, monkeypatch):
    pa = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    row = {"context": [{"role": "user", "text": "not a transcript", "audio": "audio_1"}],
           "question": "Which part?", "task_type": "emphasis_clip", "options": ["First", "Second", "Neither"],
           "audio_1": {"bytes": b"placeholder", "path": "discard"}, "audio_2": {"bytes": None, "path": "discard"},
           "unrelated": "discard"}
    other = row | {"task_type": "other", "audio_1": {"bytes": b"outside the scope", "path": "discard"}}
    path = tmp_path / "compare_delivery.parquet"
    table = pa.Table.from_pylist([row] * 200 + [other] * 200)
    parquet.write_table(table, path, row_group_size=100)
    size, etag = path.stat().st_size, digest(path)
    path.with_suffix(".receipt").write_text(f'x-linked-size: {size}\nx-linked-etag: "{etag}"\n')
    monkeypatch.setattr(data, "ROOT", tmp_path)
    monkeypatch.setitem(data.SOURCES, "compare_delivery", (size, etag))
    rows = list(data.projected("compare_delivery"))
    assert len(rows) == 200
    for index, metadata in rows:
        assert set(metadata) == {"question", "options", "task_type", "context"}
        assert data.Prompt.from_row("compare_delivery", index, metadata).context == ""
    for _, raw in data.projected("compare_delivery", audio=True):
        assert raw == {"audio_1": {"bytes": b"placeholder"}, "audio_2": {"bytes": None}}
    path.write_bytes(b"changed")
    with pytest.raises(ValueError):
        list(data.projected("compare_delivery"))
