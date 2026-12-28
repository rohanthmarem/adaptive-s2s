from pathlib import Path

import numpy as np
import pytest

from scripts import v6_listener_mix_eval as engine
from scripts.v6_cache import digest


def test_locked_families():
    suite = engine.suite()
    assert set(suite) == set(engine.held.SPEC["proposed"] + engine.held.SPEC["baselines"])
    assert len(suite) == 10
    assert sum(map(len, suite.values())) == 26
    assert suite["listener_fixed"] == ["listener_fixed"]
    assert suite["wide.aligned.12"] == [f"wide.aligned.12.{seed}" for seed in engine.SEEDS]
    assert set(engine.assignments("previous_wide")) == {
        f"wide.shared.{seed}" for seed in engine.SEEDS
    }
    assert len(engine.assignments("continued")) == 6
    with pytest.raises(ValueError):
        engine.assignments("extra")


def test_followup_only_tests_new_arms_on_previous_corpora():
    blocks = [
        {"sha": str(i), "file": f"{lang}_000.npz", "language": lang, "n": 60}
        for i, lang in enumerate(engine.held.LANGUAGES)
    ]
    panels = {d: {"sha": d} for d in engine.MAINTENANCE}
    downstream = []
    transfer = []
    for group in engine.GROUPS:
        for _, model, k, _, path, key, block, small in engine.cases(group, blocks, panels, {}):
            assert model == path.parent.name == key["condition"]
            assert small == (group == "reference")
            if block is None:
                assert k in engine.MAINTENANCE and group in engine.NEW
                downstream.append(path)
            else:
                assert k in engine.held.LANGUAGES
                transfer.append(path)
    assert len(transfer) == len(set(transfer)) == 52
    assert len(downstream) == len(set(downstream)) == 36


@pytest.mark.parametrize(
    "language,width", [("albemo", 7), ("shemo", 7), ("italian", 8), ("cremad", 8)]
)
def test_incomplete_or_nonfinite_forecast(language, width):
    valid = {"actor": np.ones((4, width)), "listener": np.ones((4, width))}
    engine.validate(valid, 4, language)
    with pytest.raises(ValueError):
        engine.validate(valid, 5, language)
    with pytest.raises(ValueError):
        engine.validate(valid | {"text": np.ones((4, width))}, 4, language)
    valid["actor"][-1, -1] = np.inf
    with pytest.raises(ValueError):
        engine.validate(valid, 4, language)


def test_order_reassembly_with_tamper_detection(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "FOLDER", tmp_path)
    src = tmp_path / "record"
    src.mkdir()
    record = {"files": {}, "rows": {"record": {"shemo": 4}}}
    for i in (1, 0):
        path = src / f"shemo_{i:03}.npz"
        np.savez(path, actor=np.ones((2, 7)) * i, listener=np.zeros((2, 7)))
        record["files"][str(path.relative_to(tmp_path))] = digest(path)
    values = engine.outputs("record", "shemo", record)
    assert values["actor"][:, 0].tolist() == [0, 0, 1, 1]
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Unsealed"):
        engine.outputs("record", "shemo", record)


def test_capture_refuses_early_scoring_and_modified_models(monkeypatch, tmp_path):
    monkeypatch.setattr(engine.held, "PREDICTIONS", tmp_path / "test.json")
    monkeypatch.setattr(engine.held, "AUDIT", tmp_path / "audit.json")
    monkeypatch.setattr(engine.held, "RESULT", tmp_path / "result.json")
    for path in (engine.held.PREDICTIONS, engine.held.AUDIT, engine.held.RESULT):
        path.touch()
        with pytest.raises(ValueError, match="Closed"):
            engine.predict("wide", 60)
        path.unlink()
    for seconds in (0, -1, np.nan, np.inf):
        with pytest.raises(ValueError, match="Closed"):
            engine.predict("wide", seconds)
    monkeypatch.setattr(engine, "committed", lambda path: {"files": {}})
    monkeypatch.setattr(engine, "inventory", lambda: {"files": {"model": "changed"}})
    with pytest.raises(ValueError, match="changed"):
        engine.verified()


def test_real_calibration_receives_only_frames_and_lengths(monkeypatch):
    seen = []

    def load(root, name, run):
        assert run == {"id": "wide"}
        return "network", {4: "early", 8: "mid", 12: "final"}

    def forecast(net, calibration, raw):
        seen.append((net, calibration, set(raw)))
        return {k: np.ones((2, 8)) for k in ("actor", "listener")}

    monkeypatch.setattr(engine.train.report, "load", load)
    monkeypatch.setattr(engine.shared.PRIOR, "forecast", forecast)
    name = "wide.aligned.32677"
    f = engine.create("wide", name, (Path("."), {name: {"id": "wide"}}))
    prediction = f({"frames": np.ones((8, 42), np.float32), "ticks": np.ones(2, int)})
    assert seen == [("network", "final", {"frames", "ticks"})]
    combined = engine.shared.reduce(prediction, 2)
    assert np.isclose(combined["listener"][0, 4], 1 + np.log(2))
