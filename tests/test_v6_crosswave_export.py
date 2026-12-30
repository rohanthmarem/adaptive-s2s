import hashlib
import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch

from adaptive_s2s import crosswave as wave
from scripts import v6_crosswave_export as export
from scripts import v6_crosswave_pool as pool

SHA = "b" * 64
RUNTIME = {
    "gpu": "Tesla T4",
    "capability": [7, 5],
    "torch": "toy",
    "cuda": "toy",
    "cudnn": 90001,
    "numpy": np.__version__,
}


@pytest.fixture(scope="module")
def models():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    shape = wave.Geometry(width=16, heads=4, groups=4, kernel=128, rank=2)
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.default_generator.manual_seed(296501)
        teacher = wave.Context(shape).requires_grad_(False).eval()
        raw = wave.raw(teacher)
        student = wave.convert(teacher)
        student.blocks[0].outer.up.weight.normal_(0, 0.02)
        adapted = wave.merge(student)
    yield {"xr": raw, "x": adapted}
    torch.set_num_threads(before)


def test_locked_source_precision_and_seed_schedule():
    root = Path(__file__).resolve().parents[1]
    path = root / "experiments/encoder_v6/crosswave_export_plan.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == export.PLAN_SHA
    plan = json.loads(path.read_bytes())
    for name, expected in export.PINS.items():
        assert plan["pins"][f"adaptive_s2s/{name}"] == expected
        assert hashlib.sha256((root / "src/adaptive_s2s" / name).read_bytes()).hexdigest() == expected
    assert plan["precision"]["environment"] == export.ENV
    assert plan["packet"]["outputs"] == list(pool.KEYS)
    assert plan["calibration"]["seeds"] == list(export.SEEDS)
    assert plan["calibration"]["ticks"] == list(export.TICKS)
    assert export.LIMITS == {"max_abs": 0.003, "max_clip_relative_l2": 0.0002}
    assert plan["calibration"]["rtol"] == 0
    assert plan["every_packet"]["passes_per_branch"] == 3


def test_probes_have_repeated_long_and_single_tick_silent_support():
    seen = set()
    for seed in (296501, 296502):
        data = export.packet(seed)
        lengths = pool.check_packet(data)
        assert lengths.tolist() == [260, 48, 260, 4, 8, 64, 36, 16, 252, 68]
        assert not data["frames"][:4].any()
        assert not data["frames"][568:572].any()
        assert data["frames"][572:].any()
        assert pool.fingerprint(data) == pool.fingerprint(export.packet(seed))
        seen.add(pool.fingerprint(data))
    assert len(seen) == 2
    with pytest.raises(ValueError, match="seed"):
        export.packet(296503)


@pytest.fixture(scope="module")
def calibration(models):
    calls = []

    def fake_subprocess(command, *, env, check, timeout, stdin):
        assert command[:5] == [sys.executable, "-B", "-m", "scripts.v6_crosswave_export", "--cpu-oracle"]
        assert command[5:8] == ["base", "adapter", SHA]
        assert env["CUDA_VISIBLE_DEVICES"] == ""
        assert env["HF_HUB_OFFLINE"] == env["TRANSFORMERS_OFFLINE"] == "1"
        assert check and timeout > 0 and stdin == subprocess.DEVNULL
        calls.append("cpu")
        with pytest.MonkeyPatch.context() as child:
            child.setenv("CUDA_VISIBLE_DEVICES", "")
            child.setattr(torch.cuda, "is_available", lambda: False)
            child.setattr(export, "_models", lambda *args: deepcopy(models))
            export._cpu_job(*command[5:])

    def rebuild(*args):
        calls.append("candidate")
        return pool.Engine(deepcopy(models))

    with pytest.MonkeyPatch.context() as mock:
        mock.setattr(export, "_configure", lambda: None)
        mock.setattr(export, "_runtime", lambda: RUNTIME.copy())
        mock.setattr(subprocess, "run", fake_subprocess)
        mock.setattr(export, "_gpu_engine", rebuild)
        record, engine = export.prepare("base", "adapter", SHA)
    assert calls == ["cpu", "candidate", "candidate"]
    assert engine.device.type == "cpu"
    return json.loads(json.dumps(record, allow_nan=False))


def test_cpu_toy_wrapped_preflight_and_two_seed_rebuild(calibration):
    export.verify(calibration, SHA, prior=calibration)
    assert set(calibration["probes"]) == {"296501", "296502"}
    for case in calibration["probes"].values():
        assert case["reload"] is True
        assert case["packet"]["padding_frames"] > 0
        assert case["packet"]["one_tick_rows"] == 1
        assert case["packet"]["future_rows"] == 9
        assert set(case["errors"]) == set(pool.KEYS)
        for metrics in case["errors"].values():
            assert set(metrics) == {"state", "mean", "std"}
            for evidence in metrics.values():
                assert 0 <= evidence["max_abs"] <= 0.003
                assert 0 <= evidence["max_clip_relative_l2"] <= 0.0002


def test_bad_calibration_never_reaches_export(calibration):
    for path, value in (
        (("plan",), "a" * 64),
        (("adapter",), "a" * 64),
        (("environment", "MKL_CBWR"), "AUTO"),
        (("precision", "tf32"), 0),
        (("runtime", "gpu"), "NVIDIA L4"),
        (("runtime", "capability"), [8, 9]),
        (("probes", "296501", "packet", "mask"), False),
        (("probes", "296501", "packet", "input_sha"), "c" * 64),
        (("probes", "296501", "packet", "padding_frames"), 0),
        (("probes", "296502", "reload"), False),
        (("probes", "296502", "cpu_states_sha"), ""),
        (("probes", "296502", "errors", "x12", "mean", "max_abs"), True),
        (("probes", "296501", "errors", "xr18", "state", "max_abs"), 0.0030001),
        (("probes", "296502", "errors", "x15", "std", "max_clip_relative_l2"), 0.0002001),
        (("probes", "296501", "errors", "xr8", "std", "max_abs"), float("nan")),
    ):
        altered = deepcopy(calibration)
        section = altered
        for key in path[:-1]:
            section = section[key]
        section[path[-1]] = value
        with pytest.raises(ValueError):
            export.verify(altered, SHA)
    for path in (("probes", "296501"), ("probes", "296502", "errors", "x12")):
        altered = deepcopy(calibration)
        section = altered
        for key in path[:-1]:
            section = section[key]
        section.pop(path[-1])
        with pytest.raises(ValueError):
            export.verify(altered, SHA)


def test_first_gpu_runtime_and_probe_outputs_remain_bound_but_cpu_digests_are_reported(calibration):
    for key in ("torch", "cuda", "numpy"):
        changed = deepcopy(calibration)
        changed["runtime"][key] += ".1"
        with pytest.raises(ValueError, match="across exports"):
            export.verify(changed, SHA, prior=calibration)
    for field in ("gpu_states_sha", "output_sha", "states_sha"):
        changed = deepcopy(calibration)
        case = changed["probes"]["296501"]
        (case if field == "gpu_states_sha" else case["packet"])[field] = "f" * 64
        with pytest.raises(ValueError, match="across exports"):
            export.verify(changed, SHA, prior=calibration)
    changed = deepcopy(calibration)
    changed["probes"]["296502"]["cpu_states_sha"] = "f" * 64
    export.verify(changed, SHA, prior=calibration)


def test_per_clip_relative_error_cannot_hide_behind_a_louder_neighbor():
    target = np.array([[1000], [1000], [0]], np.float32)
    lengths = np.array([2, 1])
    actual = target.copy()
    actual[2] = 0.00021
    with pytest.raises(ValueError, match="relative_l2"):
        export._distance(actual, target, lengths, "silent")
    actual[2] = 0
    actual[0] += 0.004
    with pytest.raises(ValueError, match="max_abs"):
        export._distance(actual, target, lengths, "large")
    actual[0] = 1000
    actual[2] = 0.00019
    assert export._distance(actual, target, lengths, "quiet")["max_clip_relative_l2"] == pytest.approx(0.00019)


def test_reference_precision_and_rebuild_identity(models):
    engine = pool.Engine(models)
    data = export.packet(296501)
    values, evidence, states = engine.probe(data)

    class Cached:
        shape = engine.shape

        def probe(self, packet):
            return values, evidence, states

    with pytest.raises(ValueError, match="float32"):
        export.compare(states | {"x18": states["x18"].astype(np.float64)}, Cached(), data)
    case = export.compare(states, Cached(), data)
    states["xr8"].view(np.uint32)[0, 0] ^= np.uint32(1)
    with pytest.raises(ValueError, match="rebuild"):
        export._reload(case, Cached(), data)


def test_precautions_precede_any_model_load(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    for key, value in export.ENV.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("NVIDIA_TF32_OVERRIDE", "1")
    with pytest.raises(ValueError, match="TF32"):
        export._environment()
    monkeypatch.delenv("NVIDIA_TF32_OVERRIDE")
    export._environment()
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG")
    with pytest.raises(ValueError, match="process environment"):
        export.prepare("absent", "absent", SHA)


def test_t4_synthetic_probe_against_singleton_cpu(models):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (7, 5):
        pytest.skip("CUDA T4 probe needs a T4 worker")
    data = export.packet(296501)
    ref = export.independent(models, data)
    with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True, allow_tf32=False):
        engine = pool.Engine({k: deepcopy(m).cuda(0) for k, m in models.items()})
        case = export.compare(ref, engine, data)
        second = pool.Engine({k: deepcopy(m).cuda(0) for k, m in models.items()})
        export._reload(case, second, data)
        assert case["reload"] is True
