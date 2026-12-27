import json

import numpy as np
import pytest
import torch

from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect
from scripts import run_v6_paper_width as driver
from scripts import v6_paper_width_gpu as gpu
from scripts.v6_cache import digest


def test_width_snapshot_stream_preserves_tick_and_mask(tmp_path):
    torch.manual_seed(5)
    model = StreamingAffect(EncoderConfig(width=32, layers=1, heads=4)).eval()
    path = tmp_path / "continued.pt"
    torch.save({"config": vars(model.cfg), "weights": model.state_dict()}, path)
    data = {
        "x": np.random.default_rng(34).normal(size=(3, 12, 42)).astype(np.float16),
        "lengths": np.array([3, 1, 2]),
    }
    cfg = {"width": 32, "sha256": digest(path)}
    x, w = gpu.encode(path, data, cfg, "cpu", 2)
    with torch.no_grad():
        raw = model.encode(torch.tensor(data["x"]).float())[0].half().float()
    torch.testing.assert_close(x, raw, atol=0.001, rtol=0.001)
    assert x.dtype == torch.float32 and not x.requires_grad
    torch.testing.assert_close(w, torch.tensor([[1 / 3] * 3, [1.0, 0, 0], [0.5, 0.5, 0]]))
    for bad in [cfg | {"width": 64}, cfg | {"sha256": "a" * 64}]:
        with pytest.raises(ValueError):
            gpu.encode(path, data, bad, "cpu", 1)
    for lengths in [[2, 0, 3], [1, 1, 4], [1, 2], [1.5, 1.0, 3.0]]:
        with pytest.raises(ValueError):
            gpu.encode(path, data | {"lengths": np.asarray(lengths)}, cfg, "cpu", 1)


def test_cached_gpu_rows_cannot_replace_a_repeat_or_a_snapshot(tmp_path):
    job = "d" * 32
    spec = driver.SPEC
    expected = spec["conditions"]["continued"]
    row = {
        "job": job,
        "arm": "continued",
        "encoder": expected["sha256"],
        "width": 384,
        "steps": 72,
        "scores": [{}] * 10,
        "elapsed": 13.2,
    }
    path = tmp_path / "continued.json"

    def read(data):
        path.write_text(json.dumps(data))
        return driver.attest(path, "continued", job, digest(path), 72)

    assert read(row) == row
    for key, value in [
        ("job", "x" * 32),
        ("arm", "wide"),
        ("width", 768),
        ("scores", [{}] * 9),
        ("steps", 71),
        ("encoder", "c" * 64),
        ("elapsed", float("nan")),
    ]:
        with pytest.raises(ValueError):
            read(row | {key: value})
    with pytest.raises(ValueError):
        driver.attest(path, "continued", job, "d" * 64, 72)


def test_selected_job_and_archive_are_both_bound_to_protocol(tmp_path):
    with pytest.raises(ValueError):
        driver.folder("a" * 32 + "/other")
    assert driver.folder("0" * 32).name == "0" * 32
    assert driver.SPEC["reuse"]["programs"] == driver.ref.SPEC["shared"]
    assert driver.SPEC["threshold"] == {
        "gain": 0.03,
        "lower_ci_above": 0,
        "unit": "accuracy_fraction",
    }
    assert driver.passes({"delta_reference_wa": 0.03, "delta_reference_ci95": [0.001, 0.04]})
    assert not driver.passes({"delta_reference_wa": 0.025, "delta_reference_ci95": [0.01, 0.04]})
    assert not driver.passes({"delta_reference_wa": 0.06, "delta_reference_ci95": [0, 0.12]})


def test_fragments_have_to_be_complete(tmp_path):
    dest = tmp_path / "wide.pt"
    path = tmp_path / "v"
    path.write_bytes(b"1234")
    (tmp_path / "wide.pt.part000").write_bytes(b"12")
    last = tmp_path / "wide.pt.part002"
    last.write_bytes(b"34")
    with pytest.raises(ValueError):
        gpu.restore_file(dest, digest(path))
    last.rename(tmp_path / "wide.pt.part001")
    gpu.restore_file(dest, digest(path))
    assert dest.read_bytes() == b"1234"
    with pytest.raises(ValueError):
        gpu.restore_file(dest, "3" * 64)


def test_study_resolves_repository_relative_protocols_for_git_verification():
    assert driver.verified_protocol() == driver.SPEC["reuse"]["clips"]
    assert len(driver.ps.committed(driver.DESIGN)) == 64
