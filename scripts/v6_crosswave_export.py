from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from scripts import v6_crosswave_pool as pool

PLAN_SHA = "6da360b1e879851c4a3bf87517ffb14429c0a10f4fa81f04c45ee80aae06b263"
NUMERIC_SHA = "12242cf034dff3838975b538c186d1dd33018564183ef20c86aacbe91ffbaaa2"
BASE_SHA = "5af5567729e2a4421e6ff5b488838faa6712b5933346d284dcfa9d9f36b52c65"
PINS = {
    "crosswave.py": "177e930e74aed39096e9addd6fb819b96aeb44a4bae4e2fd9eacd4d475bc8ac8",
    "crosswave_weights.py": "ae791cf9eeaf966331529bfe8b09d0331e31c1fb543271ee218ef5ab18073ef1",
    "chunk_teacher.py": "e3e49eb4ce886f42671164e97576b21b3e2c2aa18ab01e1ecc15f87add339701",
    "chunk_acoustics.py": "93790eeac3094a6e2d3a47e52075863b8a19032be94ec764ac8315fc24ac2651",
    "causal_frontend.py": "4af6fbad5e8d49a84e91eccdb2e561992a8fe5fbcc2730cb52df897f91514b5a",
    "gated_wave.py": "0e16eec33da41ba33559ec1c7656c43eb0ba90cfd30766503f153ea8be8dbc5a",
    "listener_reference.py": "9f2a26da2cca9ed1cd5d0763e29b5db17786620ed63005367216946082d85181",
}
ENV = {
    "ATEN_CPU_CAPABILITY": "default",
    "MKL_CBWR": "COMPATIBLE",
    "MKL_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
}
PRECISION = {
    "oracle": "fresh_linux_cpu_float64_unpadded_singleton",
    "merge": "cpu_float32",
    "attention": "math_float64",
    "projections": "int8_diagonals_5x128_int32_to_float64",
    "context": "float64",
    "taps": "float32",
    "pool": "listener_reference.float32",
    "threads": 1,
    "deterministic": True,
    "tf32": False,
    "autocast": False,
    "mkldnn": False,
}
SEEDS = (296501, 296502)
TICKS = (65, 12, 65, 1, 2, 16, 9, 4, 63, 17)
LIMITS = {"max_abs": 0.003, "max_clip_relative_l2": 0.0002}
PARTS = ("state", "mean", "std")


def packet(seed, stem=512):
    if type(seed) is not int or seed not in SEEDS:
        raise ValueError("Unregistered XLS-R probe seed")
    lengths = 4 * np.array(TICKS, np.int64)
    rng = np.random.Generator(np.random.PCG64(seed))
    integers = rng.integers(-2048, 2049, size=(int(lengths.sum()), stem), dtype=np.int16)
    frames = (integers.astype(np.float32) / 1024).astype(np.float16)
    frames[:4] = 0
    start = int(lengths[: TICKS.index(1)].sum())
    frames[start : start + 4] = 0
    return {"frames": frames, "lengths": lengths}


def independent(models, data):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    lengths = pool.check_packet(data, models["x"].shape.stem)
    parts = {k: [] for k in pool.KEYS}
    start = 0
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        for count in lengths:
            sample = torch.from_numpy(data["frames"][None, start : start + count]).float()
            start += int(count)
            for name, model in models.items():
                if model.training or not model.causal or model.shape.taps != pool.TAPS:
                    raise ValueError("Expected the frozen CPU XLS-R causal reference")
                for layer, state in zip(model.shape.taps, model(sample), strict=True):
                    key = f"{name}{layer}"
                    if key in parts:
                        value = state[0].numpy()
                        pool._array(value, np.float32, (int(count), model.shape.width))
                        parts[key].append(value)
    return {key: np.concatenate(rows) for key, rows in parts.items()}


def _audit(errors, name):
    pool._structure(errors, LIMITS)
    for key, bound in LIMITS.items():
        value = errors[key]
        if type(value) not in (int, float) or not 0 <= value <= bound:
            raise ValueError(f"XLS-R {name} failed {key} limit {bound}: {value}")


def _distance(actual, target, lengths, name):
    if actual.shape != target.shape or len(target) != int(lengths.sum()):
        raise ValueError("Mismatched per-clip XLS-R comparison")
    diff = np.subtract(actual, target, dtype=np.float64)
    starts = np.cumsum(lengths) - lengths

    def norms(x):
        squares = np.square(x, dtype=np.float64).sum(axis=1)
        return np.sqrt(np.add.reduceat(squares, starts))

    errors = {
        "max_abs": float(np.abs(diff).max()),
        "max_clip_relative_l2": float((norms(diff) / np.maximum(1, norms(target))).max()),
    }
    _audit(errors, name)
    return errors


def compare(reference, engine, data):
    from adaptive_s2s.listener_reference import pool as moments

    values, evidence, states = engine.probe(data)
    lengths = data["lengths"]
    width = engine.shape.width
    count = int(lengths.sum())
    pool._structure(reference, pool.KEYS)
    pool._structure(states, pool.KEYS)
    pool._validate(values, len(lengths), width)
    pool.verify(evidence, len(lengths), count)
    if (
        pool.fingerprint(data) != evidence["input_sha"]
        or pool.fingerprint(values) != evidence["output_sha"]
    ):
        raise ValueError("Unbound XLS-R calibration data")
    errors = {}
    cpu_pool = {}
    units = np.ones_like(lengths)
    for key in pool.KEYS:
        target, actual = reference[key], states[key]
        for array in (target, actual):
            pool._array(array, np.float32, (count, width))
        if values[key].tobytes() != moments(actual, lengths).tobytes():
            raise ValueError("XLS-R pool disagrees with valid frames in original order")
        cpu_pool[key] = moments(target, lengths)
        errors[key] = {
            "state": _distance(actual, target, lengths, f"{key} state"),
            "mean": _distance(
                values[key][:, :width], cpu_pool[key][:, :width], units, f"{key} mean"
            ),
            "std": _distance(
                values[key][:, width:], cpu_pool[key][:, width:], units, f"{key} std"
            ),
        }
    return {
        "packet": evidence,
        "cpu_states_sha": pool.fingerprint(reference),
        "cpu_pool_sha": pool.fingerprint(cpu_pool),
        "gpu_states_sha": pool.fingerprint(states),
        "errors": errors,
    }


def _reload(case, engine, data):
    values, evidence, states = engine.probe(data)
    if (
        evidence != case["packet"]
        or pool.fingerprint(values) != case["packet"]["output_sha"]
        or pool.fingerprint(states) != case["gpu_states_sha"]
    ):
        raise ValueError("Fresh XLS-R rebuild changed the same-device replay")
    case["reload"] = True


def _kernels():
    paths = (Path(__file__), Path(pool.__file__), Path(__file__).with_name("v6_crosswave_precision.py"))
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def _identity(adapter_sha):
    if not pool.identifier(adapter_sha):
        raise ValueError("Expected the final adapter SHA256")
    return {
        "plan": PLAN_SHA,
        "numeric_plan": NUMERIC_SHA,
        "base": BASE_SHA,
        "adapter": adapter_sha,
        "kernels": _kernels(),
        "precision": PRECISION.copy(),
        "environment": ENV.copy(),
    }


def _device(info):
    pool._structure(info, ("gpu", "capability", "torch", "cuda", "cudnn", "numpy"))
    if (
        info["gpu"] not in ("Tesla T4", "NVIDIA T4", "NVIDIA Tesla T4", "T4")
        or info["capability"] != [7, 5]
        or any(type(x) is not int for x in info["capability"])
        or any(type(info[k]) is not str or not info[k] for k in ("torch", "cuda", "numpy"))
        or type(info["cudnn"]) is not int
        or info["cudnn"] <= 0
    ):
        raise ValueError("Expected a registered CUDA T4 runtime")


def _verified(calibration, adapter_sha):
    identity = _identity(adapter_sha)
    pool._structure(calibration, (*identity, "runtime", "probes"))
    observed = {k: calibration[k] for k in identity}
    actual = json.dumps(observed, sort_keys=True, allow_nan=False)
    if actual != json.dumps(identity, sort_keys=True):
        raise ValueError("XLS-R export source, precision or weight identity changed")
    _device(calibration["runtime"])
    probes = calibration["probes"]
    pool._structure(probes, tuple(map(str, SEEDS)))
    signatures = {}
    for seed in SEEDS:
        case = probes[str(seed)]
        hashes = ("cpu_states_sha", "cpu_pool_sha", "gpu_states_sha")
        pool._structure(case, ("packet", "errors", "reload", *hashes))
        if case["reload"] is not True or not all(pool.identifier(case[k]) for k in hashes):
            raise ValueError("Missing XLS-R build or oracle evidence")
        data = packet(seed)
        pool.verify(case["packet"], len(TICKS), int(data["lengths"].sum()), packet=data)
        pool._structure(case["errors"], pool.KEYS)
        for key, metrics in case["errors"].items():
            pool._structure(metrics, PARTS)
            for part, errors in metrics.items():
                _audit(errors, f"{seed} {key} {part}")
        signatures[str(seed)] = (case["packet"], case["gpu_states_sha"])
    return calibration["runtime"], signatures


def verify(calibration, adapter_sha, prior=None):
    signature = _verified(calibration, adapter_sha)
    if prior is not None and signature != _verified(prior, adapter_sha):
        raise ValueError("XLS-R device, runtime or GPU calibration changed across exports")


def _environment():
    if sys.platform != "linux" or any(os.environ.get(k) != v for k, v in ENV.items()):
        raise ValueError("Expected Linux and the registered P65 process environment before import")
    if os.environ.get("NVIDIA_TF32_OVERRIDE") == "1":
        raise ValueError("TF32 override is forbidden during XLS-R export")


def _guard():
    import torch

    _environment()
    if (
        torch.get_num_threads() != 1
        or torch.get_default_dtype() != torch.float32
        or torch.get_default_device().type != "cpu"
        or torch.is_autocast_enabled("cpu")
        or torch.is_autocast_enabled("cuda")
        or not torch.are_deterministic_algorithms_enabled()
        or torch.is_deterministic_algorithms_warn_only_enabled()
        or torch.get_float32_matmul_precision() != "highest"
        or torch.backends.cuda.matmul.allow_tf32
        or (os.environ.get("CUDA_VISIBLE_DEVICES") != "" and not torch.backends.cudnn.enabled)
        or torch.backends.cudnn.allow_tf32
        or torch.backends.cudnn.benchmark
        or not torch.backends.cudnn.deterministic
        or torch.backends.mkldnn.enabled
    ):
        raise ValueError("Unregistered XLS-R precision or execution policy")


def _configure():
    _environment()
    import torch

    from adaptive_s2s import crosswave as wave

    root = Path(wave.__file__).resolve().parent
    for name, expected in PINS.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Changed XLS-R source {name}")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.mkldnn.enabled = False
    torch.use_deterministic_algorithms(True)
    _guard()


def _runtime():
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("Expected exactly one visible T4 with cuDNN")
    result = {
        "gpu": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "numpy": np.__version__,
    }
    _device(result)
    return result


def _models(base_dir, adapter_path, adapter_sha):
    import torch

    from adaptive_s2s import crosswave as wave

    _guard()
    path = Path(adapter_path)
    size = 4 * 13385984
    if (
        not pool.identifier(adapter_sha)
        or path.is_symlink()
        or not path.is_file()
        or not size <= path.stat().st_size <= size + 2**20
    ):
        raise ValueError("Invalid XLS-R adapter identity or size")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != adapter_sha:
            raise ValueError("XLS-R adapter hash mismatch")
        stream.seek(0)
        values = torch.load(stream, map_location="cpu", weights_only=True)
    if (
        not isinstance(values, dict)
        or len(values) != 292
        or not all(isinstance(name, str) for name in values)
        or list(values) != sorted(values)
        or any(
            not isinstance(t, torch.Tensor)
            or t.dtype != torch.float32
            or t.device.type != "cpu"
            or t.layout != torch.strided
            or not t.is_contiguous()
            or (name.endswith(".up.weight") and not t.count_nonzero())
            for name, t in values.items()
        )
        or sum(t.numel() for t in values.values()) != 13385984
    ):
        raise ValueError("Invalid XLS-R final adapter payload")
    with torch.no_grad():
        _, teacher = wave.load_checkpoint(base_dir)
        if teacher.shape != wave.Geometry():
            raise ValueError("Unregistered XLS-R geometry")
        raw = wave.raw(teacher)
        student = wave.convert(teacher)
        wave.load_adaptation(student, values)
        models = {"xr": raw, "x": wave.merge(student)}
    for model in models.values():
        if (
            sum(p.numel() for p in model.parameters()) != 361508864
            or model.training
            or any(
                p.requires_grad or p.device.type != "cpu" or p.dtype != torch.float32
                for p in model.parameters()
            )
        ):
            raise ValueError("Expected a frozen CPU FP32 XLS-R context")
    return models


def _cpu_job(base_dir, adapter_path, adapter_sha, destination):
    _configure()
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or torch.cuda.is_available():
        raise ValueError("Fresh XLS-R oracle must be CPU-only")
    from scripts.v6_crosswave_precision import Interface

    originals = _models(base_dir, adapter_path, adapter_sha)
    models = {k: Interface(core.double()).eval() for k, core in originals.items()}
    arrays = {}
    for seed in SEEDS:
        reference = independent(models, packet(seed))
        arrays.update({f"{seed}_{k}": v for k, v in reference.items()})
    with Path(destination).open("xb") as stream:
        np.savez(stream, **arrays)


def _fresh_oracle(base_dir, adapter_path, adapter_sha):
    from adaptive_s2s import crosswave as wave

    roots = [str(Path(p).resolve().parents[1]) for p in (__file__, wave.__file__)]
    env = os.environ | {
        "CUDA_VISIBLE_DEVICES": "",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTHONPATH": os.pathsep.join(roots),
    }
    with tempfile.TemporaryDirectory(prefix="p66-oracle-") as tmp:
        path = Path(tmp, "states.npz")
        subprocess.run(
            [
                sys.executable, "-B", "-m", "scripts.v6_crosswave_export", "--cpu-oracle",
                str(base_dir), str(adapter_path), adapter_sha, str(path),
            ],
            env=env,
            stdin=subprocess.DEVNULL,
            check=True,
            timeout=1200,
        )
        with np.load(path, allow_pickle=False) as data:
            expected = {f"{s}_{k}" for s in SEEDS for k in pool.KEYS}
            if len(data.files) != len(expected) or set(data.files) != expected:
                raise ValueError("Missing or duplicate fresh CPU probe outputs")
            return {s: {k: data[f"{s}_{k}"] for k in pool.KEYS} for s in SEEDS}


def _gpu_engine(base_dir, adapter_path, adapter_sha):
    import torch

    from scripts.v6_crosswave_precision import Engine, packed_context

    models = _models(base_dir, adapter_path, adapter_sha)
    with torch.no_grad():
        packed = {k: packed_context(core.to("cuda:0", dtype=torch.float64)) for k, core in models.items()}
    return Engine(packed, guard=_guard)


def prepare(base_dir, adapter_path, adapter_sha):
    calibration = _identity(adapter_sha)
    _configure()
    calibration["runtime"] = _runtime()
    args = (base_dir, adapter_path, adapter_sha)
    refs = _fresh_oracle(*args)
    first = _gpu_engine(*args)
    probes = {str(seed): compare(refs[seed], first, packet(seed)) for seed in SEEDS}
    del first, refs
    engine = _gpu_engine(*args)
    for seed in SEEDS:
        _reload(probes[str(seed)], engine, packet(seed))
    calibration["probes"] = probes
    verify(calibration, adapter_sha)
    return calibration, engine


if __name__ == "__main__":
    if len(sys.argv) != 6 or sys.argv[1] != "--cpu-oracle":
        raise SystemExit("Expected an isolated P66 CPU oracle invocation")
    _cpu_job(*sys.argv[2:])
