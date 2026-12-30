import json

import numpy as np
import pytest

from scripts import run_v6_polyglot_export as job


def packet(root, lo, ticks):
    p = root / f"b{lo}.npz"
    np.savez(
        p,
        mel=np.ones((sum(ticks) * 8, 80), np.float16),
        ticks=np.array(ticks, np.int64),
    )
    return {
        "lo": lo,
        "hi": lo + len(ticks),
        "ticks": sum(ticks),
        "path": p.name,
        "sha": job.sha(p),
    }


class Encoder:
    def __init__(self, drift=False):
        self.inputs = []
        self.drift = drift

    def encode(self, p):
        assert set(p) == {"mel", "ticks"}
        self.inputs.append(p["ticks"].tolist())
        x = np.repeat(p["ticks"].astype(np.float32)[:, None], 1536, axis=1)
        if self.drift and len(self.inputs) == 2:
            x[0, 0] += 1.0e-4
        return {k: x + i for i, k in enumerate(job.KEYS)}


def fixture(root):
    rows = [packet(root, 0, [4, 1]), packet(root, 2, [3, 5, 7])]
    out = root / "result"
    out.mkdir()
    return rows, out


def test_preserves_order_moments_and_partial_packets(tmp_path):
    rows, out = fixture(tmp_path)
    engine = Encoder()
    records = job.extract(engine, rows, tmp_path, out)
    assert engine.inputs == [[4, 1], [4, 1], [3, 5, 7]]
    result = job.blocks(rows, records, out)
    assert [(lo, hi) for lo, hi, _, _ in result] == [(0, 2), (2, 5)]
    for lo, hi, p, sha in result:
        assert sha == job.sha(p)
        with np.load(p, allow_pickle=False) as data:
            assert set(data) == set(job.KEYS)
            assert all(x.shape == (hi - lo, 1536) for x in data.values())
            assert data["raw4"][:, 0].tolist() == ([4, 1] if not lo else [3, 5, 7])


def test_packet_replay_rejects_small_drift(tmp_path):
    rows, out = fixture(tmp_path)
    with pytest.raises(ValueError, match="replay"):
        job.extract(Encoder(True), rows, tmp_path, out)


def test_forbids_data_leakage_and_tamper(tmp_path):
    rows, out = fixture(tmp_path)
    file = tmp_path / rows[0]["path"]
    with np.load(file, allow_pickle=False) as a:
        pkt = dict(a)
    np.savez(file, **pkt, ids=np.arange(2))
    engine = Encoder()
    for exact in (False, True):
        if exact:
            rows[0]["sha"] = job.sha(file)
        with pytest.raises(ValueError):
            job.extract(engine, rows, tmp_path, out)
    assert not engine.inputs


def test_requires_every_finite_tap(tmp_path):
    rows, out = fixture(tmp_path)
    reports = job.extract(Encoder(), rows, tmp_path, out)
    for wrong in ([], reports[:-1], reports[::-1]):
        with pytest.raises(ValueError):
            job.blocks(rows, wrong, out)
    file = job.blocks(rows, reports, out)[0][2]
    with np.load(file, allow_pickle=False) as a:
        data = dict(a)
    data["raw4"][0, 0] = np.nan
    np.savez(file, **data)
    reports[0]["sha"] = job.sha(file)
    with pytest.raises(ValueError):
        job.blocks(rows, reports, out)


def test_rejects_unknown_splits_and_untrusted_paths(tmp_path):
    for name in ("test", "all", "../cremad", ""):
        with pytest.raises(ValueError):
            job.receipt(name)
    for job_id in ("a", "A" * 32, "/" * 32):
        with pytest.raises(ValueError):
            job.folder(job_id)
    p = tmp_path / "l"
    p.write_text(json.dumps([1]))
    q = tmp_path / "q"
    q.symlink_to(p)
    with pytest.raises(ValueError):
        job.regular(q)


def test_all_calibration_limits_checked():
    def panel():
        def errors():
            return {
                k: [0.0] * 3
                for k in (
                    "prefix",
                    "merged",
                    "padding",
                    "online",
                    "split",
                    "future",
                    "reset",
                    "reload",
                )
            }

        return {
            k: {"internal": errors(), "interface": errors()} for k in ("raw", "adapted")
        } | {
            "frontend": dict.fromkeys(("reference", "online", "future", "reset"), 0.0),
            "teacher": [0.0] * 3,
            "teacher_padding": [0.0] * 3,
        }

    def taps(keys):
        return {
            k: dict.fromkeys(("internal", "interface", "pooled"), 0.0) for k in keys
        }

    cpu = {
        "torch": "sample",
        "transformers": job.VERSION,
        "cpu_threads": 1,
        "mkldnn": False,
        "dispatch": "float64_with_float32_taps",
        "signals": 2,
        "ticks": 16,
        "panels": {seed: panel() for seed in job.SEEDS},
    }
    proof = {
        "ticks": job.TICKS,
        "replay": True,
        "future": True,
        "reload": True,
        "cpu": cpu,
        "gpu": {seed: taps(job.KEYS) for seed in job.SEEDS},
        "digests": dict.fromkeys(job.SEEDS, "f" * 64),
    }
    smoke = {
        "device": "cuda:0",
        "future": 0,
        "reset": 0,
        "taps": taps([arm + str(i) for arm in ("raw", "poly") for i in (1, 2, 3)]),
    }
    meta = {"packets": [], "split": "calibration"}
    info = {
        "study": job.STUDY,
        "seconds": 10,
        "calibration_s": 9,
        "peak_bytes": 18,
        "first_block_repeated": False,
        "split": "calibration",
        "gpu": job.GPU,
        "device": job.GPU,
        "transformers": job.VERSION,
        "torch": "sample",
        "calibration": proof,
        "smoke": smoke,
    }
    job.audit(meta, info)
    for obj, key, bad in (
        (proof, "reload", False),
        (proof["gpu"]["296110"]["poly4"], "internal", 1.001e-7),
        (cpu["panels"]["296109"]["adapted"]["internal"], "future", [0.0, 1e-15, 0.0]),
        (smoke["taps"]["raw2"], "interface", float("nan")),
        (cpu["panels"]["296110"]["frontend"], "online", 0.000101),
        (cpu, "mkldnn", True),
        (info, "first_block_repeated", True),
    ):
        prev = obj[key]
        obj[key] = bad
        with pytest.raises(ValueError):
            job.audit(meta, info)
        obj[key] = prev


def test_preview_handles_a_symlinked_system_temporary_directory(tmp_path, monkeypatch):
    from contextlib import nullcontext

    from scripts import v6_frozen_job as remote

    target = tmp_path / "physical"
    target.mkdir()
    alias = tmp_path / "temp"
    alias.symlink_to(target, target_is_directory=True)

    def stage(work, folder, *a):
        assert folder.resolve() == folder.absolute()
        assert work.resolve() == work.absolute()
        raise RuntimeError("staged")

    monkeypatch.setattr(job, "inputs", lambda split: ({}, {}))
    monkeypatch.setattr(job.tempfile, "TemporaryDirectory", lambda: nullcontext(alias))
    monkeypatch.setattr(remote, "stage", stage)
    with pytest.raises(RuntimeError, match="staged"):
        job.launch(job.CALIBRATION, True)


def test_export_pins_single_replacement_accelerator():
    hardware = json.loads(job.HARDWARE.read_bytes())
    assert job.sha(job.PLAN) == hardware["protocol"] == job.PROTOCOL
    assert job.sha(job.HARDWARE) == job.DEVICE_PIN
    assert hardware["device"] == job.GPU == "L4"
    assert job.matches("NVIDIA L4")
    assert not job.matches("NVIDIA L40S")
    assert not job.matches("NVIDIA A100-SXM4-40GB")
    assert not job.matches("Tesla T4")
