import hashlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def validate(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from run_v6_colab import verify_download

    return verify_download


def test_colab_requires_completion_for_this_run(validate, tmp_path):
    with pytest.raises(RuntimeError, match="completion"):
        validate(tmp_path, "a")
    (tmp_path / "complete.json").write_text(json.dumps({"job": "b", "outputs": {"best.pt": "1"}}))
    with pytest.raises(RuntimeError, match="completion"):
        validate(tmp_path, "a")


def test_colab_verifies_all_artifacts(validate, tmp_path):
    receipt = {"job": "a", "outputs": {"best.pt": hashlib.sha256(b"weights").hexdigest()}}
    (tmp_path / "complete.json").write_text(json.dumps(receipt))
    model = tmp_path / "best.pt"
    with pytest.raises(RuntimeError, match="best.pt"):
        validate(tmp_path, "a")
    model.write_bytes(b"partial")
    with pytest.raises(RuntimeError, match="best.pt"):
        validate(tmp_path, "a")
    model.write_bytes(b"weights")
    validate(tmp_path, "a")


def test_ssl_only_never_includes_emotion_labels_or_conversation_labels(validate, tmp_path, capsys):
    from argparse import Namespace

    from run_v6_colab import launch

    ssl = tmp_path / "shards"
    ssl.mkdir()
    (ssl / "ssl.json").write_text(json.dumps({"shards": [{"path": "unit.npz"}]}))
    args = Namespace(out=tmp_path, run="isolated", training=["--", "--pretrain-only"], gpu="T4",
                     data=tmp_path / "absent.npz", init=None, ssl=ssl, spans=None, preview=True)
    launch(args, tmp_path)
    command = capsys.readouterr().out
    assert "development.npz" not in command and "spans.npz" not in command
    assert "unit.npz" in command and "--pretrain-only" in command


def test_rehearsal_samples_match_only_the_supplied_shards(validate, tmp_path):
    import numpy as np
    from run_v6_colab import rehearsal

    records = []
    for i in range(2):
        path = tmp_path / f"ssl_{i}.npz"
        x = np.full((8, 64, 4, 42), i, np.int8)
        np.savez(path, x=x, speech=np.ones(8))
        records.append({"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "examples": 8})
    manifest = tmp_path / "ssl.json"
    manifest.write_text(json.dumps({"shards": records}))
    with np.load(rehearsal(tmp_path, tmp_path, 12)) as subset:
        assert set(subset.files) == {"x", "split", "index_sha"}
        assert subset["x"].shape == (12, 64, 4, 42)
        assert set(np.unique(subset["x"])) == {0, 1}
        assert str(subset["index_sha"]) == hashlib.sha256(manifest.read_bytes()).hexdigest()
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        rehearsal(tmp_path, tmp_path, 12)


def test_no_labeled_timeline_in_ssl(validate, tmp_path):
    from argparse import Namespace

    from run_v6_colab import launch

    args = Namespace(out=tmp_path, run="forbidden", training=["--pretrain-only"], timeline=tmp_path / "windows.npz")
    with pytest.raises(ValueError, match="annotated"):
        launch(args, tmp_path)
