import hashlib
import io
import json
import subprocess
from contextlib import nullcontext
from types import SimpleNamespace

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
    meta = {"packets": [], "split": "calibration", **job.hardware()}
    info = {
        "study": job.STUDY,
        "seconds": 10,
        "calibration_s": 9,
        "peak_bytes": 18,
        "first_block_repeated": False,
        "split": "calibration",
        **job.hardware(),
        "transformers": job.VERSION,
        "torch": "sample",
        "calibration": proof,
        "smoke": smoke,
    }
    job.audit(meta, info)
    job.audit(meta, info | {"seconds": 18000})
    for obj, key, bad in (
        (meta, "hardware", "0" * 64),
        (info, "gpu", "L4"),
        (info, "device", "T4"),
        (info, "compute_capability", [8, 9]),
        (info, "compute_capability", [7.0, 5]),
        (info, "deadline_s", 5400),
        (info, "seconds", 18000.001),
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
    from scripts import v6_frozen_job as remote

    target = tmp_path / "physical"
    target.mkdir()
    alias = tmp_path / "temp"
    alias.symlink_to(target, target_is_directory=True)

    def stage(work, folder, *a):
        assert a[-1] == 18000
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
    earlier = json.loads(job.PRIOR_HARDWARE.read_bytes())
    assert job.sha(job.PLAN) == hardware["protocol"] == job.PROTOCOL
    assert job.sha(job.HARDWARE) == job.DEVICE_PIN
    assert job.sha(job.PRIOR_HARDWARE) == hardware["previous_hardware"]
    assert hardware["device"] == job.GPU == "T4"
    assert hardware["device_name"] == job.DEVICE == "Tesla T4"
    assert hardware["compute_capability"] == list(job.CAPABILITY) == [7, 5]
    assert hardware["deadline_s"] == job.BUDGET == 18000
    assert hardware["applies_to"] == list(job.SPLITS)
    assert hardware["previous_deadline_s"] == 5400
    assert hardware["admissions"] == hardware["calibration_attempts"] == 0
    assert len(earlier["prior"]) == 4
    assert hardware["prior"] == earlier["prior"] | dict.fromkeys(
        [
            "db5ab495dc1f4068a2af5a2c811d98d1",
            "7738c59401204571b4fad9a14ed98736",
            "3e63d948e17549a08f1a52a71eac54ce",
            "df042fd7a6b246b7b63d9ef4586532a2",
            "147720f1a62b444ab7582770fad73c56",
            "f0962c65fa1b41d4b9671ceeb0430cce",
        ],
        "L4_assignment_service_unavailable",
    )
    assert job.matches("Tesla T4")
    for device in (
        "T4", "NVIDIA T4", "Tesla T4 ", "Tesla T40", "Tesla  T4",
        "NVIDIA L4", "NVIDIA L40S", "NVIDIA A100-SXM4-40GB",
    ):
        assert not job.matches(device)


def staged(tmp_path, monkeypatch, run):
    monkeypatch.setattr(job, "OUTPUT", tmp_path)
    monkeypatch.setattr(job, "PLAN", tmp_path / "plan.json")
    root = job.folder(run)
    root.mkdir()
    source = root / "source.json"
    source.write_bytes(job.dump(job.hardware()))
    cmd = [
        "colab-pool", "run", "--account", "auto", "--gpu", "T4",
        "--session", "polyexport-" + run[:8], "--timeout", "18000",
    ]
    return root, cmd, job.sha(source)


def fake_refusal(monkeypatch, *, code=1, suffix=b"", device=b"T4"):
    from scripts import v6_crosswave_assignment as remote

    monkeypatch.setattr(remote, "TRACE", hashlib.sha256(b"test trace\n").hexdigest())
    payload = (
        b"[colab-pool] Account: mac (test@example.org, 0.00 CU, 0 active)\n"
        b"[colab] Creating session 'polyexport-aaaaaaaa'...\n"
        b"test trace\nColabRequestError: Failed to issue request POST \n"
        b"https://colab.research.google.com/tun/m/assign?nbh="
        b"12345678_abcd_bcde_0000_12345\n7654321........&variant=GPU&accelerator="
        + device + b": Service Unavailable\n" + suffix
    )

    def fake(cmd, env, **kwargs):
        assert env["COLAB_CLI_ASSIGN_RETRIES"] == "0"
        return nullcontext(SimpleNamespace(stdout=io.BytesIO(payload), returncode=code))

    monkeypatch.setattr(subprocess, "Popen", fake)
    return payload


def test_only_exact_preassignment_releases_one_reservation(tmp_path, monkeypatch):
    from scripts import v6_crosswave_assignment as remote

    split = job.CALIBRATION
    run = "a" * 32
    root, cmd, source = staged(tmp_path, monkeypatch, run)
    payload = fake_refusal(monkeypatch)
    with pytest.raises(remote.NoCapacity):
        job.dispatch(cmd, run, split, source)
    assert not job.attempt(split).exists()
    assert (root / "preassignment.log").read_bytes() == payload
    assert (root / "preassignment.log").stat().st_mode & 0o077 == 0
    assert (root / "unassigned.json").read_bytes() == job.reservation(run, split, source)
    assert json.loads((root / "abort.json").read_bytes()) == {
        "error": "NoCapacity", "assignment": hashlib.sha256(payload).hexdigest(),
    }
    admitted = "b" * 32
    new, command, pin = staged(tmp_path, monkeypatch, admitted)
    calls = []

    def accepted(request):
        calls.append(request)
        (new / "complete.json").write_bytes(job.dump({
            "job": admitted, "source": pin, **job.hardware(),
        }))

    monkeypatch.setattr(job, "submit", accepted)
    job.dispatch(command, admitted, split, pin)
    with pytest.raises(FileExistsError):
        job.dispatch(command, admitted, split, pin)
    assert calls == [command]
    assert job.attempt(split).read_bytes() == job.reservation(admitted, split, pin)
    assert (root / "preassignment.log").read_bytes() == payload


@pytest.mark.parametrize("variation", [
    {"code": 2}, {"suffix": b"running\n"}, {"device": b"L4"}, {"suffix": b"x" * 17000},
])
def test_unrecognized_failure_blocks_relaunch(tmp_path, monkeypatch, variation):
    run = "a" * 32
    _, cmd, source = staged(tmp_path, monkeypatch, run)
    fake_refusal(monkeypatch, **variation)
    with pytest.raises(subprocess.CalledProcessError):
        job.dispatch(cmd, run, job.CALIBRATION, source)
    with pytest.raises(FileExistsError):
        job.dispatch(cmd, run, job.CALIBRATION, source)


def test_refusal_with_side_effects_stays_reserved(tmp_path, monkeypatch):
    run = "a" * 32
    root, cmd, source = staged(tmp_path, monkeypatch, run)
    payload = fake_refusal(monkeypatch)
    (root / "complete.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="retaining reservation"):
        job.dispatch(cmd, run, job.CALIBRATION, source)
    assert job.attempt(job.CALIBRATION).is_file()
    assert (root / "preassignment.log").read_bytes() == payload
