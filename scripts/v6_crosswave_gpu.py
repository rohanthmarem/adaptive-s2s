from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path

PROGRAM = "v6_crosswave_gpu.py"
PLAN_SHA = "b6a16e0b38c16f75475304283c78ef79543a5ca768fb5d4db34bef5fcb90e090"
BASE_SHA = "5af5567729e2a4421e6ff5b488838faa6712b5933346d284dcfa9d9f36b52c65"
CONFIG_SHA = "36668778db09d5c64090b62d6afb66ba63057304fe456a45388066ff7dabb997"
REVISION = "35eaea9a0ed0f97592277d79208e40ab8917d1e3"
REPO = "facebook/wav2vec2-xls-r-1b"
PINS = {
    "adaptive_s2s/crosswave.py": "177e930e74aed39096e9addd6fb819b96aeb44a4bae4e2fd9eacd4d475bc8ac8",
    "adaptive_s2s/crosswave_weights.py": "ae791cf9eeaf966331529bfe8b09d0331e31c1fb543271ee218ef5ab18073ef1",
    "adaptive_s2s/chunk_acoustics.py": "93790eeac3094a6e2d3a47e52075863b8a19032be94ec764ac8315fc24ac2651",
    "adaptive_s2s/chunk_teacher.py": "e3e49eb4ce886f42671164e97576b21b3e2c2aa18ab01e1ecc15f87add339701",
    "adaptive_s2s/causal_frontend.py": "4af6fbad5e8d49a84e91eccdb2e561992a8fe5fbcc2730cb52df897f91514b5a",
    "adaptive_s2s/gated_wave.py": "0e16eec33da41ba33559ec1c7656c43eb0ba90cfd30766503f153ea8be8dbc5a",
    "scripts/v6_chunk_gpu.py": "31232780afcbf3b004af290d2d394485d3477e19ce98cbf0aa37ce9683341546",
    "scripts/v6_gated_gpu.py": "85a7eeccf7c7bda49592f11ff68120025e02d769a4b90a7e918e46dce7694569",
}
SHARDS = tuple(f"features_{i:03}.npz" for i in range(48))
N = 5778
FRAMES = 779792
TIMEOUT = 8400
PART_BYTES = 16 * 2**20
PARTS = tuple(f"adapter_{i:03}.part" for i in range(4))
COUNTS = {"stem": 4210176, "causal_context": 361508864, "trainable": 13385984}
SETTINGS = {
    "position_epochs": 1,
    "epochs": 8,
    "seed": 296503,
    "batch": 16,
    "lr": 0.00018,
    "position_lr": 0.00035,
    "weight_decay": 0.01,
    "warmup_fraction": 0.05,
    "min_fraction": 0.1,
    "grad_clip": 1,
    "mask": 0.1,
    "amp_scale": 32,
    "weights": [0.1, 0.15, 0.2, 0.25],
    "pool_weights": [0.03, 0.06, 0.09, 0.12],
    "expected_parameters": COUNTS["trainable"],
}
DEVICES = {
    "T4": r"(?:Tesla |NVIDIA )?T4",
    "L4": r"(?:NVIDIA )?L4",
    "A100": r"(?:NVIDIA )?A100(?:[- ](?:SXM4|PCIe))?(?:[- ](?:40|80)GB)?",
    "G4": r"(?:NVIDIA )?(?:G4|RTX PRO 6000 Blackwell Server Edition)",
}
CHECKS = {
    "stem": (1, 0.0002),
    "teacher": (4, 0.003),
    "teacher_padded": (4, 0.003),
    "teacher_single": (4, 0.003),
    "reloaded": (4, 0),
    "merged": (4, 0.003),
    "single": (4, 0.003),
    "future": (4, 0),
    "prefix": (4, 0.003),
    "cached": (4, 0.003),
    "reset": (4, 0),
    "waveform": (3, 0.003),
    "waveform_reset": (3, 0),
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def encoded(data):
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))


def load(path):
    def unique(pairs):
        record = dict(pairs)
        if len(record) != len(pairs):
            raise ValueError("Duplicate evidence key")
        return record

    value = json.loads(path.read_bytes(), object_pairs_hook=unique)
    encoded(value)
    return value


def require_keys(obj, names):
    if not isinstance(obj, dict) or set(obj) != set(names):
        raise ValueError("Unexpected or missing evidence fields")


def identifier(key, size=64):
    return isinstance(key, str) and re.fullmatch(f"[a-f0-9]{{{size}}}", key) is not None


def bounded(x, low, high):
    return type(x) in (int, float) and low <= x <= high and math.isfinite(x)


def version(value):
    pattern = r"[0-9]+\.[0-9]+\.[0-9]+[a-zA-Z0-9.+_-]{0,45}"
    return isinstance(value, str) and re.fullmatch(pattern, value) is not None


def validate_parity(report, adapter=None):
    fixed = {
        "plan": PLAN_SHA,
        "base": BASE_SHA,
        "config": CONFIG_SHA,
        "adapter": adapter,
        "precision": "cpu_float32_binary16_stem_boundary_for_student",
        "parameters": COUNTS,
    }
    require_keys(report, {*fixed, "torch", "transformers", "checks"})
    if (
        (adapter is not None and not identifier(adapter))
        or encoded({k: report[k] for k in fixed}) != encoded(fixed)
        or not all(version(report[k]) for k in ("torch", "transformers"))
    ):
        raise ValueError("Incorrect XLS-R parity identity")
    require_keys(report["checks"], ("48", "260"))
    for section in report["checks"].values():
        require_keys(section, CHECKS)
        for key, (count, limit) in CHECKS.items():
            values = section[key]
            if (
                not isinstance(values, list)
                or len(values) != count
                or not all(bounded(v, 0, limit) for v in values)
            ):
                raise ValueError(f"Failed XLS-R parity check {key}")


def validate_request(spec, job):
    require_keys(
        spec,
        ("job", "gpu", "n", "frames", "plan", "inputs", "parity", "training", "shards", "files"),
    )
    files = spec["files"]
    require_keys(files, {PROGRAM, *PINS, *SHARDS})
    if (
        not identifier(job, 32)
        or spec["job"] != job
        or spec["gpu"] not in DEVICES
        or type(spec["n"]) is not int
        or spec["n"] != N
        or type(spec["frames"]) is not int
        or spec["frames"] != FRAMES
        or spec["plan"] != PLAN_SHA
        or not identifier(spec["inputs"])
        or encoded(spec["training"]) != encoded(SETTINGS)
        or spec["shards"] != list(SHARDS)
        or any(not identifier(v) for v in files.values())
        or files[PROGRAM] != digest(Path(__file__))
        or any(files[k] != v for k, v in PINS.items())
    ):
        raise ValueError("Invalid XLS-R training request")
    validate_parity(spec["parity"])


def read(root, job):
    spec = load(root / "request.json")
    validate_request(spec, job)
    for name, sha in spec["files"].items():
        path = root / name
        if path.is_symlink() or not path.is_file() or digest(path) != sha:
            raise ValueError("Training bundle changed in transit")
    from scripts.v6_chunk_gpu import read_pack

    samples = [row for name in SHARDS for row in read_pack(root / name)]
    if len(samples) != N or sum(len(row) for row in samples) != FRAMES:
        raise ValueError("Partial XLS-R training data")
    return spec, samples


def check_phase(stats, count, epochs, batch, position):
    require_keys(stats, ("updates", "examples", "backoffs", "loss"))
    updates = math.ceil(count / batch) * epochs
    if (
        any(type(stats[k]) is not int for k in ("updates", "examples", "backoffs"))
        or stats["updates"] != updates
        or stats["examples"] != count * epochs
        or not 0 <= stats["backoffs"] <= 4 * updates
        or not isinstance(stats["loss"], list)
        or len(stats["loss"]) != epochs
        or not all(
            bounded(x, 0 if position else -1e-5, math.inf if position else 2.00001)
            for x in stats["loss"]
        )
    ):
        raise ValueError("Incomplete XLS-R phase or invalid loss")


def validate_device(gpu, name, capacity):
    if (
        gpu not in DEVICES
        or not isinstance(name, str)
        or not re.fullmatch(DEVICES[gpu], name)
        or type(capacity) is not int
        or not 14 * 2**30 <= capacity <= 100 * 2**30
    ):
        raise ValueError("Unexpected XLS-R GPU or memory capacity")


def shapes(width=1280, stem=512, rank=16, groups=16, depth=18, kernel=128):
    dims = {
        "norm.weight": (stem,),
        "norm.bias": (stem,),
        "position.weight": (width, width // groups, kernel // 2 + 1),
        "position.bias": (width,),
    }
    layers = {op: (width, width) for op in ("q", "k", "v", "out")}
    layers.update(inner=(width, 4 * width), outer=(4 * width, width))
    for layer in range(depth):
        prefix = f"blocks.{layer}."
        for norm in ("norm", "ff_norm"):
            for kind in ("weight", "bias"):
                dims[f"{prefix}{norm}.{kind}"] = (width,)
        for op, (inputs, outputs) in layers.items():
            dims[f"{prefix}{op}.down.weight"] = (rank, inputs)
            dims[f"{prefix}{op}.up.weight"] = (outputs, rank)
    return dict(sorted(dims.items()))


def pretrained(directory):
    from huggingface_hub import hf_hub_download

    from adaptive_s2s import crosswave as wave
    from adaptive_s2s import crosswave_weights as weights

    if (
        weights.REVISION != REVISION
        or weights.FILES[weights.CHECKPOINT] != (3862391172, BASE_SHA)
        or weights.FILES[weights.CONFIG] != (1570, CONFIG_SHA)
    ):
        raise ValueError("Changed XLS-R checkpoint pins")
    directory.mkdir(exist_ok=False)
    for name in (weights.CONFIG, weights.CHECKPOINT):
        downloaded = hf_hub_download(
            repo_id=REPO,
            filename=name,
            revision=REVISION,
            token=False,
            local_dir=str(directory),
        )
        if Path(downloaded).resolve() != (directory / name).resolve():
            raise ValueError("Wrong XLS-R checkpoint location")
        if name == weights.CONFIG:
            weights.verify_file(directory / name, *weights.FILES[name])
            weights.validate_config(load(directory / name))
    stem, teacher = wave.load_checkpoint(directory)
    if (
        teacher.shape != wave.Geometry()
        or teacher.shape.taps != (8, 12, 15, 18)
        or teacher.causal
        or teacher.training
        or any(p.requires_grad for p in teacher.parameters())
        or sum(p.numel() for p in teacher.parameters()) != 367960064
        or sum(p.numel() for p in stem.parameters()) != COUNTS["stem"]
    ):
        raise ValueError("Unexpected XLS-R teacher")
    return teacher


def fit(teacher, samples, settings):
    import torch

    from adaptive_s2s import crosswave as wave
    from scripts.v6_gated_gpu import train_phase

    torch.manual_seed(settings["seed"])
    model = wave.convert(teacher)
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if count != settings["expected_parameters"]:
        raise ValueError("Unregistered trainable parameter count")
    metrics = {"parameters": count}
    for stage, key in (("position", "position_epochs"), ("full", "epochs")):
        position = stage == "position"
        info = train_phase(model, teacher, samples, settings, position)
        check_phase(info, len(samples), settings[key], settings["batch"], position)
        metrics[stage] = info
    return model.eval(), metrics


def check_values(values, expected):
    import torch

    require_keys(values, expected)
    if list(values) != list(expected) or any(
        not isinstance(t, torch.Tensor)
        or t.dtype != torch.float32
        or t.device.type != "cpu"
        or t.shape != expected[name]
        or not t.is_contiguous()
        or not t.isfinite().all()
        or (name.endswith(".up.weight") and not t.count_nonzero())
        for name, t in values.items()
    ):
        raise ValueError("Invalid XLS-R adapter payload")


def save(path, model, expected):
    import torch

    values = dict(sorted(model.adaptation().items()))
    check_values(values, expected)
    with path.open("xb") as stream:
        torch.save(values, stream, pickle_protocol=2)


def replay(path, teacher, model, samples, expected):
    import torch

    from adaptive_s2s import crosswave as wave
    from scripts.v6_chunk_gpu import batch

    saved = torch.load(path, map_location="cpu", weights_only=True)
    check_values(saved, expected)
    if any(not torch.equal(saved[k], value) for k, value in model.adaptation().items()):
        raise ValueError("Replayed XLS-R tensor changed")
    restored = wave.convert(teacher)
    wave.load_adaptation(restored, saved)
    device = next(model.parameters()).device
    x, lengths = batch(samples, [0, len(samples) // 2, len(samples) - 1], device)
    with torch.inference_mode():
        before = model(x, lengths)
        after = restored.eval()(x, lengths)
        if len(before) != 4 or any(
            not a.isfinite().all() or not torch.equal(a, b)
            for a, b in zip(before, after, strict=True)
        ):
            raise ValueError("XLS-R adapter replay changed hidden states")


def store(path, payload):
    with path.open("x") as stream:
        stream.write(encoded(payload) + "\n")


def split(path, results):
    hashes = {}
    with path.open("rb") as stream:
        for name in PARTS:
            block = stream.read(PART_BYTES)
            if not block or (name != PARTS[-1] and len(block) != PART_BYTES):
                raise ValueError("Truncated XLS-R transfer")
            with (results / name).open("xb") as part:
                part.write(block)
            hashes[name] = hashlib.sha256(block).hexdigest()
        if stream.read(1):
            raise ValueError("Oversize XLS-R transfer")
    return hashes


def run(root, job):
    started = time.monotonic()
    results = root / "results"
    results.mkdir(exist_ok=True)
    if any(results.iterdir()) or (root / "adapter.pt").exists():
        raise ValueError("Expected a fresh XLS-R output directory")
    os.environ.update(
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
    )
    stage = "inputs"
    try:
        spec, samples = read(root, job)
        import torch

        stage = "device"
        device = torch.cuda.get_device_name()
        capacity = torch.cuda.get_device_properties(0).total_memory
        validate_device(spec["gpu"], device, capacity)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        print("verified", job, device, len(samples), flush=True)
        stage = "teacher"
        teacher = pretrained(root / "base").cuda()
        print("ready", BASE_SHA, flush=True)
        stage = "training"
        model, info = fit(teacher, samples, SETTINGS)
        stage = "adapter"
        path = root / "adapter.pt"
        expected = shapes()
        save(path, model, expected)
        stage = "replay"
        replay(path, teacher, model, samples, expected)
        stage = "receipt"
        receipt = {
            "job": job,
            "request": digest(root / "request.json"),
            "adapter": digest(path),
            "parts": split(path, results),
            "base": BASE_SHA,
            "config": CONFIG_SHA,
            "device": device,
            "capacity": capacity,
            "peak": torch.cuda.max_memory_allocated(),
            "torch": str(torch.__version__),
            "replay": "all_taps_equal",
            "training": info,
            "seconds": time.monotonic() - started,
        }
        store(results / "receipt.json", receipt)
        print("sealed", job, round(receipt["seconds"], 1), receipt["peak"], flush=True)
    except Exception as error:
        if not (results / "receipt.json").exists():
            store(results / "receipt.json", {"stage": stage, "error": type(error).__name__})
        raise


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--job", required=True)
    run(Path.cwd(), cli.parse_args().job)
