import numpy as np
import pytest

from scripts import v6_gated_morgan as transfer
from scripts.v6_cache import digest


def test_protocol_has_no_decision_loop_and_preserves_all_arms():
    plan = transfer.protocol()
    assert plan["reference"] == "mv_wide" and plan["primary"] == "gated"
    assert not plan["fit_on_target"]
    assert set(plan["arms"]) == set(transfer.fit.ARMS) and len(plan["prior_arms"]) == 8
    assert plan["clip"] == transfer.data.SPEC["clip"]
    assert plan["labels"] == transfer.data.SPEC["labels"]


def test_refuse_unsealed_models_and_second_capture(tmp_path, monkeypatch):
    path = tmp_path / "train.json"
    result = tmp_path / "pred.json"
    monkeypatch.setattr(transfer.pool, "FIT", path)
    monkeypatch.setattr(transfer, "PRED", result)
    monkeypatch.setattr(transfer, "committed", lambda path: {"models": {"only_one": {}}})
    with pytest.raises(ValueError):
        transfer.require(True)
    path.touch()
    with pytest.raises(ValueError):
        transfer.require(True)
    monkeypatch.setattr(transfer, "committed", lambda path: {"models": transfer.fit.ARMS})
    transfer.require(True)
    result.touch()
    with pytest.raises(ValueError):
        transfer.require(True)
    transfer.require(False)


@pytest.fixture()
def fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(transfer, "ROOT", tmp_path)
    monkeypatch.setattr(transfer, "require", lambda *_: None)
    monkeypatch.setattr(transfer, "identity", lambda *args: {"basis": "sealed"})
    rows = [{"n": 2, "sha": "a", "ticks": 3}, {"n": 1, "sha": "b", "ticks": 4}]
    table = {"d": "one", "a": "two", "f": "three"}
    meta = {"inputs": {"source": 123}, "blocks": rows}
    calls = []

    def block(positions, info, j, build):
        assert positions == list(table.values()) and not build and info == meta["inputs"]
        calls.append(j)
        return [None] * rows[j]["n"], np.array([1, 2] if j == 0 else [4]), rows[j]["sha"]

    monkeypatch.setattr(transfer.data, "block", block)
    monkeypatch.setattr(transfer.pool, "model_for", lambda branch: (branch, None))
    monkeypatch.setattr(
        transfer.pool.audio, "convolve", lambda x, ticks, frontend, device, batch: frontend
    )

    def encode(model, x, ticks, branch):
        assert branch == x
        return {
            branch + str(k): np.repeat(ticks[:, None], 2048, axis=1).astype("f") + k
            for k in transfer.pool.TAPS[branch]
        }

    monkeypatch.setattr(transfer.pool, "encode", encode)
    return table, meta, calls


@pytest.mark.parametrize("branch", ["raw", "wf"])
def test_schedules_and_hashes_replayed_without_rerunning(fixture, branch, monkeypatch):
    table, manifest, calls = fixture
    data, hashes = transfer.branch(branch, table, manifest, True, 1e40)
    assert calls == [0, 1] and len(hashes) == 2
    np.testing.assert_array_equal(data[branch + "4"][:, 0], [5, 6, 8])
    monkeypatch.setattr(transfer.pool, "model_for", lambda k: pytest.fail("unneeded model"))
    actual, verified = transfer.branch(branch, table, manifest, False, None)
    assert verified == hashes
    for k in data:
        np.testing.assert_array_equal(data[k], actual[k])
    assert calls == [0, 1]


def test_branch_does_not_cross_deadlines_or_regenerate_changed_file(fixture):
    table, manifest, calls = fixture
    assert transfer.branch("raw", table, manifest, True, 0) is None
    assert not calls
    transfer.branch("raw", table, manifest, True, 1e40)
    p = next(transfer.ROOT.rglob("*.npz"))
    p.write_bytes(b"invalid")
    with pytest.raises(ValueError):
        transfer.branch("raw", table, manifest, True, 1e40)
    assert calls == [0, 1]


def test_different_waveform_and_invalid_features_abort(fixture, monkeypatch):
    table, manifest, _ = fixture
    with pytest.raises(ValueError):
        transfer.branch("other", table, manifest, True, 1e40)
    manifest["blocks"][0]["ticks"] += 1
    with pytest.raises(ValueError):
        transfer.branch("wf", table, manifest, True, 1e40)
    manifest["blocks"][0]["ticks"] -= 1
    monkeypatch.setattr(transfer.pool, "encode", lambda *_: {})
    with pytest.raises(ValueError):
        transfer.branch("wf", table, manifest, True, 1e40)
    assert not list(transfer.ROOT.rglob("*.npz"))


def test_only_acoustic_axes_are_joined():
    p = transfer.pool
    x = {key: np.zeros((3, width), np.float32) for key, width in p.WIDTHS.items()}
    original = {k: v for k, v in x.items() if k in p.ORIGINAL}
    speech = {name: {k: v for k, v in x.items() if k.startswith(name)} for name in p.TAPS}
    assert set(transfer.join(original | {"final": np.ones(1)}, speech, 3)) == set(x)
    for change in (
        {"raw": {}},
        {"raw": speech["raw"] | {"wf12": x["wf12"]}},
        {"wf": speech["wf"] | {"wf16": x["wf16"][:1]}},
    ):
        with pytest.raises(ValueError):
            transfer.join(original, speech | change, 3)


def test_reader_rejects_array_and_schedule_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(transfer, "ROOT", tmp_path)
    monkeypatch.setattr(transfer.data, "N", 5)
    values = np.ones((3, 4, 8, 5, 8), np.float32)
    inputs = {"parts": "ordered"}
    hashcode = transfer.write("gated", inputs, values, True)
    assert hashcode == digest(transfer.path_for("gated"))
    np.testing.assert_array_equal(transfer.read("gated", inputs, hashcode), values)
    with pytest.raises(ValueError):
        transfer.read("gated", inputs, "a" * 64)
    with pytest.raises(ValueError):
        transfer.read("gated", {"parts": "swapped"}, hashcode)
    with pytest.raises(ValueError):
        transfer.write("gated", inputs, values + 1, True)
    for name, z in [
        ("missing", values),
        ("raw", values[:2]),
        ("raw", values.astype("d")),
        ("raw", values[:, :, :, :4]),
    ]:
        with pytest.raises(ValueError):
            transfer.write(name, inputs, z, True)
    assert not transfer.path_for("raw").exists()


def test_morgan_evidence_resolves_scripts_relative_to_the_git_root(monkeypatch):
    def committed_path(path):
        if path.is_absolute():
            raise ValueError("Absolute path cannot address a committed Git source")
        return path.as_posix()

    fake = {
        "fit": str(transfer.pool.job.FIT),
        "replay": "scripts/v6_gated_replay.py",
        "max_errors": {"future": [0.0], "reset": [0.0]},
    }
    monkeypatch.setattr(transfer, "committed", lambda path: fake)
    monkeypatch.setattr(transfer.pool, "sha", committed_path)
    monkeypatch.setattr(transfer.fit, "signature", lambda: {"test": 1})
    monkeypatch.setattr(transfer.torch, "get_num_threads", lambda: 1)
    assert transfer.evidence("raw")["branch"] == "raw"
    fake["replay"] = "other.py"
    with pytest.raises(ValueError):
        transfer.evidence("wf")
