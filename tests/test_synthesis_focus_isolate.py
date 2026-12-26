import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import synthesis_focus_isolate as isolation


@pytest.mark.parametrize("panel", ["development", "held"])
def test_fresh_process_per_registered_batch_preserves_every_call_and_resumes_once(monkeypatch, tmp_path, panel):
    monkeypatch.setattr(isolation, "STUDY", tmp_path)
    expected = list(isolation.batches(panel))
    completed = []
    restarts = []

    class Replaced(Exception):
        pass

    def restart():
        restarts.append(True)
        raise Replaced()

    for position in range(len(expected)):
        session = isolation.isolated_batches(panel, restart)
        batch = next(session)
        completed.append(batch)
        for row, arm in batch[-1]:
            file = isolation.experiment.path(tmp_path / panel, row, arm)
            file.parent.mkdir(exist_ok=True, parents=True)
            file.touch(exist_ok=False)
        with pytest.raises(StopIteration if position == len(expected) - 1 else Replaced):
            next(session)
    assert completed == expected
    assert len(restarts) == len(expected) - 1
    assert not list(isolation.isolated_batches(panel, restart))


def test_missing_trial_cannot_be_skipped(monkeypatch, tmp_path):
    monkeypatch.setattr(isolation, "STUDY", tmp_path)
    session = isolation.isolated_batches("development", pytest.fail)
    next(session)
    with pytest.raises(RuntimeError, match="Incomplete"):
        next(session)


def test_supervisor_tracks_same_pid_and_stage_across_image_replacement(monkeypatch, tmp_path):
    monkeypatch.setattr(isolation, "STUDY", tmp_path)
    script = str(Path(isolation.__file__).resolve())
    seen = []

    def replace(program, argv):
        seen.append((program, argv))
        raise SystemExit()

    def render(stage):
        assert stage == "render"
        pending = isolation.experiment.batches("held")
        for row, arm in next(pending)[-1]:
            file = isolation.experiment.path(tmp_path / "held", row, arm)
            file.parent.mkdir(exist_ok=True, parents=True)
            file.touch()
        next(pending)

    monkeypatch.setattr(isolation.os, "execv", replace)
    monkeypatch.setattr(isolation.experiment, "run", render)
    with pytest.raises(SystemExit):
        isolation.isolated("render")
    assert seen == [(sys.executable, [sys.executable, "-u", script, "render"])]
    assert isolation.experiment.batches is isolation.batches
