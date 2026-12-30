import copy
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

import scripts
from scripts import run_v6_crosswave as cli
from scripts import v6_crosswave_gpu as gpu


def parity(adapter=None):
    return {
        "plan": gpu.PLAN_SHA,
        "base": gpu.BASE_SHA,
        "config": gpu.CONFIG_SHA,
        "adapter": adapter,
        "precision": "cpu_float32_binary16_stem_boundary_for_student",
        "parameters": dict(gpu.COUNTS),
        "torch": "2.9.0+cu128",
        "transformers": "5.5.0",
        "checks": {
            key: {name: [limit] * count for name, (count, limit) in gpu.CHECKS.items()}
            for key in ("48", "260")
        },
    }


def proof():
    return {
        "n": gpu.N,
        "frames": gpu.FRAMES,
        "width": 512,
        "dtype": "float16",
        "packs": {name: hashlib.sha256(name.encode()).hexdigest() for name in gpu.SHARDS},
        "split": "f" * 64,
        "pins": {"never_uploaded/inputs.json": "c" * 64},
    }


def sources():
    return {**gpu.PINS, gpu.PROGRAM: gpu.digest(Path(gpu.__file__))}


def spec():
    return cli.request(proof(), sources(), "a" * 32, "T4", "b" * 64, parity())


def test_launcher_import_does_not_load_ml_and_plan_matches_sources():
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            ("import sys; from scripts import run_v6_crosswave; "
            "assert not {'torch','transformers'} & sys.modules.keys()"),
        ],
        check=True,
        timeout=10,
    )
    plan = cli.design()
    assert plan["context"]["primary_taps"] == [8, 15, 18]
    assert plan["training"]["seed"] == 296503
    assert {name: gpu.digest(path) for name, path in cli.ASSETS.items()} == sources()
    assert gpu.N == 5778 and gpu.FRAMES == 779792 and len(gpu.SHARDS) == 48


def test_sanitized_request_has_no_corpus_or_local_paths():
    request = spec()
    packed = gpu.encoded(request)
    assert set(request["files"]) == {gpu.PROGRAM, *gpu.PINS, *gpu.SHARDS}
    assert request["training"] == gpu.SETTINGS
    for private in (
        "never_uploaded", "/Users", "wav_path", "speaker", "ratings", "labels",
        "corpus", "cremad", "ravdess", "italian", "crosswave_plan.json", "wf_inputs.json",
    ):
        assert private not in packed
    gpu.validate_request(request, request["job"])


def test_only_sealed_complete_features_and_exact_protocol_allowed():
    for bad in (
        {"n": 5777},
        {"frames": 779788},
        {"dtype": "float32"},
        {"width": 768},
        {"packs": {"../features_000.npz": "d" * 64}},
        {"packs": dict(reversed(proof()["packs"].items()))},
        {"packs": dict.fromkeys(gpu.SHARDS, "e" * 64)},
        {"label": "not allowed"},
    ):
        with pytest.raises(ValueError):
            cli.request(proof() | bad, sources(), "a" * 32, "T4", "b" * 64, parity())
    request = spec()
    for bad in (
        {"job": "../bad"},
        {"gpu": "cpu"},
        {"inputs": "bad"},
        {"n": 5778.0},
        {"frames": 12},
        {"plan": "b" * 64},
        {"shards": request["shards"][:-1]},
        {"files": request["files"] | {"extra.npz": "f" * 64}},
        {"files": request["files"] | {gpu.PROGRAM: "a" * 64}},
        {"files": request["files"] | {"scripts/v6_gated_gpu.py": "0" * 64}},
        {"metadata": "unexpected"},
        {"training": {**gpu.SETTINGS, "seed": 296504}},
        {"training": {**gpu.SETTINGS, "epochs": 7}},
        {"training": {**gpu.SETTINGS, "grad_clip": True}},
        {"parity": parity("a" * 64)},
    ):
        with pytest.raises(ValueError):
            gpu.validate_request(request | bad, request["job"])


def test_all_registered_parity_checks_are_required_before_both_stages():
    for adapter in (None, "d" * 64):
        correct = parity(adapter)
        gpu.validate_parity(correct, adapter)
        for frames in ("48", "260"):
            for name in gpu.CHECKS:
                for change in ([], [True], None, math.nan, math.inf, -0.1, 0.00001):
                    bad = copy.deepcopy(correct)
                    section = bad["checks"][frames]
                    if change is None:
                        section.pop(name)
                    elif isinstance(change, list):
                        section[name] = change
                    else:
                        section[name][0] = gpu.CHECKS[name][1] + change
                    with pytest.raises(ValueError):
                        gpu.validate_parity(bad, adapter)
        for bad in (
            {"base": "0" * 64},
            {"config": "0" * 64},
            {"adapter": "a" * 64},
            {"parameters": gpu.COUNTS | {"trainable": 1}},
            {"precision": "gpu"},
            {"torch": "unverified version"},
            {"checks": {"48": correct["checks"]["48"]}},
            {"notes": "extra"},
        ):
            with pytest.raises(ValueError):
                gpu.validate_parity(correct | bad, adapter)


@pytest.mark.parametrize(
    "gpu_name,device",
    [("T4", "Tesla T4"), ("L4", "NVIDIA L4"), ("A100", "NVIDIA A100-SXM4-40GB"),
     ("G4", "NVIDIA RTX PRO 6000 Blackwell Server Edition")],
)
def test_device_matches_reservation(gpu_name, device):
    gpu.validate_device(gpu_name, device, 16 * 2**30)
    with pytest.raises(ValueError):
        gpu.validate_device(gpu_name, device, 4 * 2**30)
    with pytest.raises(ValueError):
        gpu.validate_device(gpu_name, device + " other", 16 * 2**30)


def test_typed_archive_boundary(tmp_path):
    data = {"lengths": np.array([4, 8], np.int64), "frames": np.zeros((12, 512), np.float16)}
    path = tmp_path / "features_000.npz"
    np.savez(path, **data)
    assert cli.anonymous(path) == (2, 12)
    for bad in (
        {"label": np.ones(2)},
        {"lengths": np.array([4, 8], np.int32)},
        {"lengths": np.array([0, 12])},
        {"lengths": np.array([5, 7])},
        {"frames": np.zeros((12, 512), np.float32)},
        {"frames": np.zeros((12, 511), np.float16)},
        {"frames": np.zeros((11, 512), np.float16)},
        {"frames": np.full((12, 512), np.nan, np.float16)},
        {"frames": np.array(["name"])},
    ):
        np.savez(path, **(data | bad))
        with pytest.raises(ValueError):
            cli.anonymous(path)
    np.savez(path, **data)
    with ZipFile(path, "a") as archive:
        archive.comment = b"extra"
    with pytest.raises(ValueError):
        cli.anonymous(path)


def test_parts_validate_every_byte_and_reassembly_is_exclusive(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu, "PART_BYTES", 9)
    path = tmp_path / "source.pt"
    path.write_bytes(bytes(range(31)))
    hashes = gpu.split(path, tmp_path)
    proof = {"adapter": gpu.digest(path), "parts": hashes}
    cli.reassemble(tmp_path, proof)
    assert (tmp_path / "adapter.pt").read_bytes() == path.read_bytes()
    with pytest.raises(FileExistsError):
        cli.reassemble(tmp_path, proof)
    (tmp_path / gpu.PARTS[0]).write_bytes(bytes(9))
    with pytest.raises(ValueError, match="part"):
        cli.reassemble(tmp_path, proof)
    with pytest.raises(ValueError):
        list(cli.parts(tmp_path, {**hashes, "unregistered": "0" * 64}))


def stage(epochs):
    return {
        "examples": gpu.N * epochs,
        "updates": math.ceil(gpu.N / gpu.SETTINGS["batch"]) * epochs,
        "loss": [0.01] * epochs,
        "backoffs": 0,
    }


def fake_results(folder):
    original = folder.parent / "source.pt"
    original.write_bytes(bytes(range(31)))
    result = {
        "job": folder.name,
        "request": gpu.digest(folder / "request.json"),
        "adapter": gpu.digest(original),
        "parts": gpu.split(original, folder),
        "base": gpu.BASE_SHA,
        "config": gpu.CONFIG_SHA,
        "device": "Tesla T4",
        "capacity": 15 * 2**30,
        "peak": 8 * 2**30,
        "torch": "2.9.0+cu128",
        "replay": "all_taps_equal",
        "training": {
            "parameters": 13385984,
            "position": stage(1),
            "full": stage(8),
        },
        "seconds": 1900,
    }
    gpu.store(folder / "receipt.json", result)
    return result


def digest_only(path, sha, shapes):
    assert gpu.digest(path) == sha
    assert sum(math.prod(size) for size in shapes.values()) == 13385984


def test_exact_example_and_update_counts_required_for_both_phases(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu, "PART_BYTES", 9)
    monkeypatch.setattr(cli, "check_adapter", digest_only)
    request = spec()
    folder = tmp_path / request["job"]
    folder.mkdir()
    gpu.store(folder / "request.json", request)
    result = fake_results(folder)
    cli.reassemble(folder, result)
    cli.validate(result, request, folder)
    assert result["training"]["full"]["updates"] == 2896
    assert result["training"]["full"]["examples"] == 46224
    for bad in (
        {"device": "NVIDIA L4"},
        {"job": "f" * 32},
        {"request": "d" * 64},
        {"seconds": gpu.TIMEOUT},
        {"peak": 100},
        {"replay": "unverified"},
        {"training": result["training"] | {"parameters": 0}},
        {"parts": {}},
    ):
        with pytest.raises(ValueError):
            cli.validate(result | bad, request, folder)
    for name in ("position", "full"):
        for bad in (
            {"updates": 0}, {"backoffs": -1}, {"examples": 1}, {"loss": []},
            {"loss": [math.nan] * len(result["training"][name]["loss"])},
        ):
            changed = copy.deepcopy(result)
            changed["training"][name].update(bad)
            with pytest.raises(ValueError):
                cli.validate(changed, request, folder)


@pytest.fixture
def simulation(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu, "PART_BYTES", 9)
    monkeypatch.setattr(gpu, "N", 2)
    monkeypatch.setattr(gpu, "FRAMES", 12)
    monkeypatch.setattr(gpu, "SHARDS", gpu.SHARDS[:2])
    for field in ("CHECK", "INPUTS", "WF", "FIT", "ADAPTED", "ROOT"):
        monkeypatch.setattr(cli, field, tmp_path / getattr(cli, field).name)
    monkeypatch.setattr(cli, "PINS", (cli.PLAN, cli.CHECK, cli.INPUTS, cli.WF))
    monkeypatch.setattr(cli, "committed", gpu.digest)
    monkeypatch.setattr(cli, "design", dict)
    monkeypatch.setattr(cli, "check_adapter", digest_only)
    gpu.store(cli.CHECK, parity())
    gpu.store(cli.WF, {"split": "f" * 64})
    for i, name in enumerate(gpu.SHARDS):
        n = 4 * (i + 1)
        np.savez(
            tmp_path / name,
            frames=np.zeros((n, 512), np.float16),
            lengths=np.array([n], np.int64),
        )
    manifest = proof()
    manifest["packs"] = {name: gpu.digest(tmp_path / name) for name in gpu.SHARDS}
    manifest["pins"] = {str(p): gpu.digest(p) for p in (cli.PLAN, cli.CHECK)}
    gpu.store(cli.INPUTS, manifest)
    bank = SimpleNamespace(
        PLAN=cli.PLAN, ROOT=cli.ROOT, INPUTS=cli.INPUTS, CHECK=cli.CHECK,
        frozen=lambda: manifest, packet=lambda name: tmp_path / name,
    )
    monkeypatch.setattr(scripts, "v6_crosswave_features", bank, raising=False)
    checks = SimpleNamespace(ADAPTED=cli.ADAPTED, verify=lambda path: cli.trained())
    monkeypatch.setattr(scripts, "v6_crosswave_check", checks, raising=False)
    monkeypatch.setattr(
        cli.remote, "execute", lambda cmd: pytest.fail("unexpected external execution")
    )
    return bank


def test_preview_is_ephemeral_and_only_uploads_named_public_assets(simulation, tmp_path):
    cli.launch(True)
    assert not cli.ROOT.exists()
    req, files, _ = cli.bundle("a" * 32, "L4")
    assert set(files) == {gpu.PROGRAM, *gpu.PINS, *gpu.SHARDS}
    assert not set(files.values()) & {cli.PLAN, cli.INPUTS, cli.WF, cli.CHECK}
    staging = tmp_path / "stage"
    staging.mkdir()
    target = staging / "preview"
    cmd = cli.command(staging, target, req, files)
    assert cmd[:6] == ["colab-pool", "run", "--account", "auto", "--gpu", "L4"]
    assert "--keep" not in cmd and "--download-on-fail" in cmd
    assert cmd.count("--download") == 5
    dests = {cmd[i + 1].split(":")[-1] for i, item in enumerate(cmd) if item == "--upload"}
    assert dests == {
        "/content/adaptive_s2s", "/content/scripts", "/content/request.json",
        "/content/v6_crosswave_gpu.py", *(f"/content/{k}" for k in gpu.SHARDS),
    }
    assert gpu.load(target / "request.json") == req
    np.savez(simulation.packet(gpu.SHARDS[0]), tag=np.array(["forbidden"]))
    with pytest.raises(ValueError, match="packet"):
        cli.bundle("a" * 32, "T4")


def test_early_interruption_preserves_first_attempt_and_stops(simulation, monkeypatch):
    def failed(cmd):
        raise RuntimeError("synthetic transfer interruption")

    monkeypatch.setattr(cli.remote, "execute", failed)
    with pytest.raises(RuntimeError, match="interruption"):
        cli.launch(False)
    marker = cli.ROOT / "training_attempt.json"
    saved = marker.read_bytes()
    job = gpu.load(marker)["job"]
    assert gpu.load(cli.ROOT / job / "abort.json")["error"] == "RuntimeError"
    with pytest.raises(ValueError, match="attempted"):
        cli.launch(False)
    with pytest.raises(ValueError, match="incomplete"):
        cli.record(job)
    assert saved == marker.read_bytes()
    assert not cli.FIT.exists()


def test_training_seal_precedes_exact_adapter_parity(simulation, monkeypatch):
    def complete(cmd):
        marker = gpu.load(cli.ROOT / "training_attempt.json")
        fake_results(cli.ROOT / marker["job"])

    monkeypatch.setattr(cli.remote, "execute", complete)
    cli.launch(False)
    marker = gpu.load(cli.ROOT / "training_attempt.json")
    key = marker["job"]
    evidence = cli.record(key)
    gpu.store(cli.FIT, evidence)
    adapter = cli.trained()
    assert adapter == cli.ROOT / key / "adapter.pt"
    with pytest.raises(FileNotFoundError):
        cli.frozen()
    cli.ADAPTED.write_text(json.dumps(parity()))
    with pytest.raises(ValueError, match="identity"):
        cli.frozen()
    cli.ADAPTED.write_text(json.dumps(parity(gpu.digest(adapter))))
    assert cli.frozen() == adapter
    lineage = cli.ROOT / key / "lineage.json"
    lineage.write_text("{}")
    with pytest.raises(ValueError):
        cli.frozen()


def test_only_first_assignment_refusal_can_free_the_unstarted_request(
    simulation, monkeypatch
):
    def full(cmd):
        raise cli.remote.NoCapacity("a" * 64)

    monkeypatch.setattr(cli.remote, "execute", full)
    with pytest.raises(cli.remote.NoCapacity):
        cli.launch(False)
    assert not (cli.ROOT / "training_attempt.json").exists()
    (saved,) = cli.ROOT.glob("*/unassigned.json")
    job = saved.parent.name
    assert gpu.load(saved) == cli.reservation(saved.parent)
    assert gpu.load(saved.parent / "abort.json") == {
        "error": "NoCapacity",
        "assignment": "a" * 64,
    }
    assert {x.name for x in saved.parent.iterdir()} == {
        "request.json",
        "lineage.json",
        "abort.json",
        "unassigned.json",
    }
    with pytest.raises(ValueError):
        cli.record(job)

    def unexpected(cmd):
        marker = gpu.load(cli.ROOT / "training_attempt.json")
        (cli.ROOT / marker["job"] / "unknown").write_bytes(b"x")
        full(cmd)

    monkeypatch.setattr(cli.remote, "execute", unexpected)
    with pytest.raises(cli.remote.NoCapacity):
        cli.launch(False)
    assert (cli.ROOT / "training_attempt.json").exists()
    with pytest.raises(ValueError, match="attempted"):
        cli.launch(False)


def test_capacity_negative_controls(monkeypatch):
    import hashlib

    from scripts import v6_crosswave_assignment as check

    trace = ("Traceback\n" * 51).encode()
    monkeypatch.setattr(check, "TRACE", hashlib.sha256(trace).hexdigest())
    prefix = b"[colab-pool] Account: mac (m@example.test, 100.50 CU, 0 active)\n[colab] Creating session 'crosswave-12345678'...\n"
    suffix = b"ColabRequestError: Failed to issue request POST \nhttps://colab.research.google.com/tun/m/assign?nbh=502603ec_39e0_4b2c_80bb_d3060\n2123603........&variant=GPU&accelerator=T4: Service Unavailable\n"
    raw = prefix + trace + suffix
    assert check.refused(raw, "crosswave-12345678", "T4")
    for change in (
        raw + b"uploaded",
        b"started\n" + raw,
        raw[:-9],
        raw.replace(b"Traceback", b"Started"),
        raw.replace(b"POST", b"GET"),
        raw.replace(b"assign?", b"upload?"),
        raw.replace(b"0 active", b"1 active"),
        raw.replace(b"Service Unavailable", b"timeout"),
        raw.replace(b"Creating", b"Running"),
        raw.replace(b"12345678", b"12345679"),
        raw.replace(b"T4", b"L4"),
        raw + raw,
    ):
        assert not check.refused(change, "crosswave-12345678", "T4")
