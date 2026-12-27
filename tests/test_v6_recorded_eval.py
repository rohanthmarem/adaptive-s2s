import json
from contextlib import contextmanager
from unittest.mock import Mock

import numpy as np
import pytest

from scripts import v6_recorded_eval as pipeline


def test_swap_uses_identical_recognized_text_and_another_packet():
    call = Mock(return_value={"text": "An answer", "generated_count": 4, "limited": False})
    processed = {
        "a": {"transcript": "누구", "packet": "01"},
        "b": {"transcript": "다른", "packet": "02"},
    }
    row = {"key": "a", "donor": "b"}
    results = pipeline.decide(call, ("MALE", row), processed)
    assert list(results) == pipeline.ARMS
    assert [x.args for x in call.call_args_list] == [
        ("FEMALE", "누구", b"\x01", "audio"),
        ("FEMALE", "누구", b"\x02", "audio"),
        ("FEMALE", "누구", b"\x01", "zero"),
        ("FEMALE", "누구", b"\x01", "text"),
    ]
    assert pipeline.unique_texts({"item": results}) == {pipeline.ps.sha("An answer"): "An answer"}
    with pytest.raises(ValueError):
        pipeline.decide(call, ("MALE", {"key": "a", "donor": "a"}), processed)


def test_modified_translations_are_rejected(tmp_path):
    path = tmp_path / "a.json"
    output = {"text": "Ready", "generated_count": 2, "limited": False}
    rows = dict.fromkeys(pipeline.ARMS, output)

    def load(current):
        path.write_text(json.dumps({"key": "a", "binding": "b", "data": current}))
        return pipeline.load_one(path, "b", "decisions")

    assert load(rows) == rows
    for changed in [
        {"limited": True},
        {"generated_count": 0},
        {"generated_count": 55},
        {"text": 4},
    ]:
        with pytest.raises(ValueError):
            load(rows | {"audio": output | changed})
    with pytest.raises(ValueError):
        load({"audio": output})
    with pytest.raises(ValueError):
        pipeline.load_one(path, "x", "decisions")


def test_end_to_end_resume_and_receipt_validation(tmp_path, monkeypatch):
    p = pipeline.panel
    speaker = Mock()
    speaker.synthesize.return_value = np.ones(24, dtype="f") / 2
    profiles = {"MALE": [{"key": "a", "donor": "b"}, {"key": "b", "donor": "a"}]}
    observed = []
    monkeypatch.setattr(p, "ROOT", tmp_path)
    monkeypatch.setattr(p, "roster", lambda part: profiles)
    monkeypatch.setattr(pipeline.ps, "committed", lambda path: str(path))
    monkeypatch.setattr(pipeline, "load_codecs", lambda: {"FEMALE": Mock()})

    @contextmanager
    def fake(part, stage, prior):
        def apply(path, value):
            observed.append((path.stem, stage))
            if stage == "source":
                return {"audio_s": 1.5, "transcript": "네", "packet": path.stem * 2}
            if stage == "decisions":
                return {
                    name: {"text": name, "limited": False, "generated_count": 2}
                    for name in pipeline.ARMS
                }
            if stage == "audio":
                return pipeline.sound(speaker, value, path)
            return {"text": "hello"}

        yield apply

    monkeypatch.setattr(pipeline, "process", fake)
    pipeline.run("dev", "source", 0)
    assert not observed
    for step in pipeline.STEPS:
        pipeline.run("dev", step, 60)
        work = len(observed)
        pipeline.run("dev", step, 60)
        assert len(observed) == work
    assert speaker.synthesize.call_count == 4
    assert len(observed) == 12
    source = pipeline.log_dir("dev", "source") / "b.json"
    entry = json.loads(source.read_bytes())
    entry["data"]["transcript"] = "아니"
    source.write_text(json.dumps(entry))
    with pytest.raises(ValueError, match="history"):
        pipeline.run("dev", "readback", 60)


def test_pcm_hash_is_verified_before_rereading(tmp_path):
    speaker = Mock()
    speaker.synthesize.return_value = np.ones(24, dtype="f") / 2
    path = tmp_path / "key.json"
    info = pipeline.sound(speaker, "ready", path)
    pipeline.ps.write_json(path, {"binding": "b", "key": "key", "data": info})
    assert pipeline.load_one(path, "b", "audio") == info
    path.with_suffix(".wav").write_bytes(b"other")
    with pytest.raises(ValueError, match="Spoken"):
        pipeline.load_one(path, "b", "audio")
