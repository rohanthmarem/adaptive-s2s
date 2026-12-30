import hashlib
import json
import runpy
from copy import deepcopy
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from scripts import run_v6_crosswave_export as job
from scripts import v6_crosswave_assignment as remote
from scripts import v6_crosswave_export as export
from scripts import v6_crosswave_pool as pool

RUN = "0" * 32
SHA = "c" * 64
ADAPTER = "a" * 64


def evidence(packet, values=None):
    return {
        **pool._counts(packet["lengths"]),
        **dict.fromkeys(pool.CHECKS, True),
        "input_sha": pool.fingerprint(packet),
        "output_sha": SHA if values is None else pool.fingerprint(values),
        "states_sha": SHA,
    }


def calibration():
    return export._identity(ADAPTER) | {
        "runtime": {
            "gpu": "Tesla T4", "capability": [7, 5], "torch": "2.14.1+cu130",
            "cuda": "13.0", "cudnn": 92000, "numpy": "2.4.0",
        },
        "probes": {
            str(seed): {
                "packet": evidence(export.packet(seed)),
                "cpu_pool_sha": SHA, "cpu_states_sha": SHA, "gpu_states_sha": SHA,
                "reload": True,
                "errors": {
                    key: {k: dict.fromkeys(export.LIMITS, 0.0) for k in export.PARTS}
                    for key in job.KEYS
                },
            }
            for seed in export.SEEDS
        },
    }


class Encoder:
    def __init__(self):
        self.inputs = []

    def encode(self, packet):
        self.inputs.append(packet["lengths"].tolist())
        x = np.repeat(packet["lengths"].astype(np.float32)[:, None], 2560, axis=1)
        values = {key: x + i for i, key in enumerate(job.KEYS)}
        return values, evidence(packet, values)


def segment(directory, lo, ticks):
    lengths = np.asarray(ticks, np.int64) * 4
    path = directory / f"{lo:05d}.npz"
    frames = np.ones((int(lengths.sum()), 512), np.float16)
    np.savez(path, frames=frames, lengths=lengths)
    return path, {
        "lo": lo, "hi": lo + len(ticks), "ticks": sum(ticks), "sha": job.sha(path),
        "local": SHA, "group": 0,
    }


def staged(tmp_path):
    sources, rows = job.packets([
        segment(tmp_path, 0, [7, 1, 3]), segment(tmp_path, 3, [2, 1])
    ])
    for dest, path in sources.items():
        file = tmp_path / dest
        file.parent.mkdir(exist_ok=True)
        file.write_bytes(path.read_bytes())
    out = tmp_path / "results"
    out.mkdir()
    return rows, out


def test_one_seven_tap_packet_per_native_block_in_original_order(tmp_path):
    rows, out = staged(tmp_path)
    assert job.KEYS == pool.KEYS == ("xr8", "xr15", "xr18", "x8", "x12", "x15", "x18")
    encoder = Encoder()
    result = job.extract(encoder, rows, tmp_path, out)
    assert encoder.inputs == [[28, 4, 12], [8, 4]]
    files = {r["path"]: tmp_path / r["path"] for r in rows}
    blocks = job.blocks(rows, result, files, out)
    assert [(a, b) for a, b, _, _ in blocks] == [(0, 3), (3, 5)]
    for i, (lo, hi, path, digest) in enumerate(blocks):
        assert digest == job.sha(path)
        assert path == out / job.target(i, lo)
        with np.load(path, allow_pickle=False) as actual:
            assert tuple(actual.files) == job.KEYS
            for j, key in enumerate(job.KEYS):
                assert actual[key].shape == (hi - lo, 2560)
                assert actual[key].dtype == np.float32
                assert actual[key][:, 0].tolist() == [n + j for n in encoder.inputs[i]]


@pytest.mark.parametrize("change", ["extra", "float32", "nan", "length", "comment", "suffix"])
def test_rejects_nonanonymous_or_malformed_packet_even_if_redigested(tmp_path, change):
    from zipfile import ZipFile

    path, part = segment(tmp_path, 0, [2, 4])
    with np.load(path, allow_pickle=False) as file:
        payload = dict(file)
    if change == "extra":
        payload["speakers"] = np.array([1, 2])
    elif change == "length":
        payload["lengths"] += [1, -1]
    elif change == "nan":
        payload["frames"][0, 7] = np.nan
    elif change == "float32":
        payload["frames"] = payload["frames"].astype(np.float32)
    np.savez(path, **payload)
    if change == "comment":
        with ZipFile(path, mode="a") as data:
            data.comment = b"metadata"
    if change == "suffix":
        with path.open("ab") as data:
            data.write(b"metadata")
    with pytest.raises(ValueError):
        job.packets([(path, part | {"sha": job.sha(path)})])


def test_output_and_replay_proof_are_bound_to_source_and_each_other(tmp_path):
    rows, out = staged(tmp_path)
    result = job.extract(Encoder(), rows, tmp_path, out)
    files = {r["path"]: tmp_path / r["path"] for r in rows}
    for reports in (result[::-1], result[1:], result * 2):
        with pytest.raises(ValueError):
            job.blocks(rows, reports, files, out)
    for name, new in (
        ("mask", False), ("padding", 1), ("replay", False), ("pool_replay", False),
        ("future", False), ("input_sha", "0" * 64), ("output_sha", "0" * 64),
        ("states_sha", None), ("one_tick_rows", 0), ("frames", 16),
    ):
        bad = deepcopy(result)
        bad[-1]["evidence"][name] = new
        with pytest.raises(ValueError):
            job.blocks(rows, bad, files, out)
    path = out / job.target(0, 0)
    with np.load(path, allow_pickle=False) as file:
        values = dict(file)
    values["x12"][1, 9] += 1
    np.savez(path, **values)
    result[0]["sha"] = job.sha(path)
    with pytest.raises(ValueError, match="pooled bytes"):
        job.blocks(rows, result, files, out)


def test_redigested_packet_with_permuted_rows_changes_evidence(tmp_path):
    rows, out = staged(tmp_path)
    result = job.extract(Encoder(), rows, tmp_path, out)
    files = {r["path"]: tmp_path / r["path"] for r in rows}
    packet = files[rows[0]["path"]]
    with np.load(packet, allow_pickle=False) as f:
        np.savez(tmp_path / "changed.npz", frames=f["frames"], lengths=f["lengths"][::-1].copy())
    packet.write_bytes((tmp_path / "changed.npz").read_bytes())
    rows[0]["sha"] = job.sha(packet)
    with pytest.raises(ValueError):
        job.blocks(rows, result, files, out)


def test_registered_development_geometry_resets_stride_at_group_boundary():
    layout = list(job.layout("development"))
    assert len(layout) == 199
    assert layout[111:113] == [(7104, 7106), (7106, 7170)]
    assert layout[-1][1] == 12674
    assert [len(list(job.layout(k))) for k in job.SPLITS[2:]] == [24, 5, 21]
    assert job.target(7, 448).parent != job.target(8, 512).parent
    assert 8 * (7 * 2560 * 4 * 64 + 4096) < 44_000_000
    for name in ("test", "", "../development", "all"):
        with pytest.raises(ValueError):
            job.receipt(name)
    for run in ("../", "", "G" * 32, "a" * 31):
        with pytest.raises(ValueError):
            job.folder(run)


def test_reassembles_original_chunks_only_and_checks_whole_digest(tmp_path, monkeypatch):
    monkeypatch.setattr(job, "PART_BYTES", 12)
    monkeypatch.setattr(job, "ADAPTER_BYTES", 41)
    raw = bytes(range(41))
    for i, name in enumerate(job.PARTS):
        (tmp_path / name).write_bytes(raw[i * 12 : i * 12 + 12])
    digest = hashlib.sha256(raw).hexdigest()
    path = tmp_path / "restored.pt"
    job.reassemble(tmp_path, path, digest)
    assert path.read_bytes() == raw
    with pytest.raises(FileExistsError):
        job.reassemble(tmp_path, path, digest)
    (tmp_path / job.PARTS[0]).write_bytes(raw[12:24])
    with pytest.raises(ValueError, match="digest"):
        job.reassemble(tmp_path, tmp_path / "changed.pt", digest)
    (tmp_path / job.PARTS[0]).write_bytes(raw[:3])
    with pytest.raises(ValueError):
        job.reassemble(tmp_path, tmp_path / "short.pt", digest)


def empty_request():
    files = job.PINS | {job.HERE.name: SHA} | dict.fromkeys(job.PARTS, SHA)
    return job.header("calibration", files, ADAPTER, dict.fromkeys(job.SOURCE_KEYS, SHA), [])


def evidence_record(request, source):
    return {
        "job": RUN, "study": job.STUDY, "source": source, "split": request["split"],
        "calibration": calibration(), "blocks": [], "seconds": 138, "calibration_s": 137,
        "peak_bytes": 4 * 2**30, "capacity": 15 * 2**30, "transformers": job.VERSION,
    }


def test_calibration_has_no_data_and_checks_dependencies():
    meta = empty_request()
    job.structure(meta)
    assert job.PROTOCOL == job.sha(job.PLAN) == export.NUMERIC_SHA
    assert job.sha(job.PLAN.with_name("crosswave_export_plan.json")) == export.PLAN_SHA
    numeric = job.read(job.PLAN)
    assert job.STUDY=="crosswave_numeric"
    assert str(job.OUTPUT)==numeric["flight"]["root"]
    assert list(job.LIMITS.values())==numeric["flight"]["deadlines_seconds"]
    assert export.PRECISION["context"]=="float64"
    assert export.PRECISION["attention"]=="math_float64"
    assert export.PRECISION["taps"]=="float32"
    assert export.PRECISION["projections"]=="int8_diagonals_5x128_int32_to_float64"
    assert export._identity(SHA)["numeric_plan"]==export.NUMERIC_SHA
    assert job.sha(job.PLAN.with_name("crosswave_export_stop.json")) == numeric["history"]["frozen_FP32_stop"]
    assert set(job.PINS) == {
        *(f"adaptive_s2s/{k}" for k in export.PINS),
        "scripts/v6_crosswave_export.py", "scripts/v6_crosswave_pool.py","scripts/v6_crosswave_precision.py",
    }
    for k, expected in job.PINS.items():
        assert job.sha(Path(k) if k.startswith("scripts/") else Path("src") / k) == expected
    for k, expected in job.LOCAL.items():
        assert job.sha(Path(k)) == expected
    for key in ("frames_000/00000.npz", "labels.json", "adapter.pt", "scripts/other.py"):
        with pytest.raises(ValueError):
            job.structure(meta | {"files": meta["files"] | {key: SHA}})
    for override in (
        {"gpu": "L4"}, {"split": "cremad"}, {"reference": calibration()},
        {"packets": [{"lo": 0}]}, {"trainer": "a" * 64},
        {"lineage": dict(meta["lineage"], speakers=SHA)},
        {"files": meta["files"] | {"scripts/v6_crosswave_pool.py": "0" * 64}},
    ):
        with pytest.raises(ValueError):
            job.structure(meta | override)


def test_committed_calibration_binds_complete_receipt_without_portable_recursion(tmp_path, monkeypatch):
    monkeypatch.setattr(job, "OUTPUT", tmp_path / "exports")
    monkeypatch.setattr(job, "PLAN", tmp_path / "plan.json")
    root = job.folder(RUN)
    root.mkdir(parents=True)
    meta = empty_request()
    job.write(root / "source.json", meta)
    source = job.sha(root / "source.json")
    record = evidence_record(meta, source)
    job.write(root / "complete.json", record)
    job.write(job.attempt("calibration"), job.reservation(RUN, "calibration", source))
    calls = []

    def checked_inputs(split):
        calls.append(split)
        assert split == "calibration"
        return {}, meta

    monkeypatch.setattr(job, "inputs", checked_inputs)
    monkeypatch.setattr(job, "committed", job.sha)
    job.freeze(RUN)
    receipt = job.receipt("calibration")
    assert job.verify_calibration() == {"receipt": job.sha(receipt), "blocks": []}
    assert calls == ["calibration", "calibration"]
    with pytest.raises(FileExistsError):
        job.freeze(RUN)
    record["calibration"]["probes"]["296502"]["reload"] = False
    (root / "complete.json").write_text(json.dumps(record))
    with pytest.raises(ValueError):
        job.verify_calibration()


def test_wrong_job_in_calibration_lock_cannot_enter_portable(tmp_path, monkeypatch):
    monkeypatch.setattr(job, "OUTPUT", tmp_path / "exports")
    monkeypatch.setattr(job, "PLAN", tmp_path / "plan.json")
    monkeypatch.setattr(job, "committed", job.sha)
    monkeypatch.setattr(job, "inputs", lambda *_: pytest.fail("entered split preparation"))
    root = job.folder(RUN)
    root.mkdir(parents=True)
    job.write(root / "source.json", empty_request() | {"split": "development"})
    job.write(root / "complete.json", {})
    job.write(job.receipt("calibration"), {"job": RUN, "split": "calibration"})
    job.write(job.attempt("development"), job.reservation(RUN, "development", job.sha(root / "source.json")))
    with pytest.raises(ValueError, match="split"):
        job.verify_calibration()


def test_preview_stages_only_worker_model_code_and_verified_parts(tmp_path):
    sources = {k: Path(k) if k.startswith("scripts/") else Path("src") / k for k in job.PINS}
    sources[job.HERE.name] = job.HERE
    for i, name in enumerate(job.PARTS):
        path = tmp_path / name
        path.write_bytes(bytes([i]) * 32)
        sources[name] = path
    files = {k: job.sha(p) for k, p in sources.items()}
    meta = job.header("calibration", files, ADAPTER, dict.fromkeys(job.SOURCE_KEYS, SHA), [])
    work = tmp_path / "work"
    work.mkdir()
    target = tmp_path / "preview"
    cmd, pin = job.command(work, target, RUN, sources, meta)
    assert cmd[:6] == ["colab-pool", "run", "--account", "auto", "--gpu", "T4"]
    assert "--keep" not in cmd and "--download-on-fail" in cmd
    assert cmd[-6:] == ["--job", RUN, "--study", job.STUDY, "--source", pin]
    assert cmd[cmd.index("--download") + 1] == f"/content/results/complete.json:{target / 'complete.json'}"
    uploads = [Path(cmd[i+1].split(":")[0]) for i,k in enumerate(cmd) if k=="--upload"]
    assert {p.name for p in uploads} == {*job.PARTS, "code.zip"}
    assert all(p.is_file() for p in uploads)
    with ZipFile(work / "code.zip") as bundle:
        assert set(bundle.namelist()) == {*job.PINS, job.HERE.name, "source.json"}
        assert bundle.read("source.json") == (target/"source.json").read_bytes()
    assert job.sha(work/"code.zip") in (work/"colab_entry.py").read_text()
    assert not list(work.rglob("*.npz"))
    assert job.verify_inputs(work, pin) == meta
    (work / job.PARTS[0]).write_bytes(b"modified")
    with pytest.raises(ValueError, match="Changed staged"):
        job.verify_inputs(work, pin)


def test_portable_to_frozen_reader_rechecks_fit_and_packet_files(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import scripts

    monkeypatch.setattr(job, "OUTPUT", tmp_path / "exports")
    monkeypatch.setattr(job, "PLAN", tmp_path / "plan.json")
    monkeypatch.setattr(job, "committed", job.sha)
    monkeypatch.setitem(job.GROUPS, "cremad", (3, 2))
    segments = [segment(tmp_path, 0, [3, 1, 5]), segment(tmp_path, 3, [1, 7])]
    portable = SimpleNamespace(
        FIT=tmp_path / "fit.json", receipt=lambda name: tmp_path / f"portable_{name}.json",
        segments=lambda name: segments if name == "cremad" else pytest.fail("Unexpected split"),
    )
    monkeypatch.setattr(scripts, "v6_crosswave_portable", portable, raising=False)
    job.write(portable.FIT, {"model": SHA})
    job.write(portable.receipt("cremad"), {"opaque": SHA})
    modules = {k: Path(k) if k.startswith("scripts/") else Path("src") / k for k in job.PINS}
    modules[job.HERE.name] = job.HERE
    for i, name in enumerate(job.PARTS):
        path = tmp_path / name
        path.write_bytes(bytes([i]))
        modules[name] = path
    lineage = dict.fromkeys(job.SOURCE_KEYS, SHA)
    monkeypatch.setattr(job, "controls", lambda: (modules.copy(), ADAPTER, lineage.copy()))
    cal = job.receipt("calibration")
    job.write(cal, {
        "split": "calibration", "protocol": job.PROTOCOL, "lineage": lineage,
        "record": {"calibration": calibration()},
    })
    job.write(job.receipt("development"), {
        "split": "development", "protocol": job.PROTOCOL, "lineage": {"calibration": job.sha(cal)},
    })
    sources, meta = job.inputs("cremad")
    assert all(set(r) == {"lo", "hi", "path", "sha", "ticks"} for r in meta["packets"])
    assert not any(k.endswith(".json") for k in sources)
    root = job.folder(RUN)
    work = tmp_path / "files"
    work.mkdir()
    cmd, pin = job.command(work, root, RUN, sources, meta)
    assert cmd.count("--download") == 2
    assert any("features_000" in v for v in cmd)
    assert len(list(work.rglob("*.npz"))) == 2
    records = job.extract(Encoder(), meta["packets"], work, root)
    job.write(root / "complete.json", evidence_record(meta, pin) | {"blocks": records})
    job.write(job.attempt("cremad"), job.reservation(RUN, "cremad", pin))
    job.freeze(RUN)
    frozen = job.frozen("cremad")
    assert frozen["receipt"] == job.sha(job.receipt("cremad"))
    assert [b[:2] for b in frozen["blocks"]] == [(0, 3), (3, 5)]
    portable.FIT.write_text("{}")
    with pytest.raises(ValueError, match="source"):
        job.frozen("cremad")
    job.write(tmp_path / "restored.json", {"model": SHA})
    (tmp_path / "restored.json").replace(portable.FIT)
    segments[0][0].write_bytes(b"changed")
    with pytest.raises(ValueError, match="portable"):
        job.frozen("cremad")


def test_wrong_runtime_and_gate_failure_abort_before_real_encoding():
    prior = calibration()
    for change in ("capability", "cuda", "gpu_states", "future", "maximum"):
        current = deepcopy(prior)
        case = current["probes"]["296501"]
        if change == "capability":
            current["runtime"]["capability"] = [8, 9]
        if change == "cuda":
            current["runtime"]["cuda"] = "13.1"
        if change == "gpu_states":
            case["gpu_states_sha"] = "9" * 64
        if change == "future":
            case["packet"]["future"] = False
        if change == "maximum":
            case["errors"]["x15"]["mean"]["max_abs"] = 0.00301
        with pytest.raises(ValueError):
            job.calibrated({"adapter": ADAPTER, "reference": prior}, current)
    current = deepcopy(prior)
    current["probes"]["296502"]["cpu_pool_sha"] = "b" * 64
    job.calibrated({"adapter": ADAPTER, "reference": prior}, current)


def test_worker_has_fresh_precision_environment_before_import(monkeypatch):
    calls = []

    def capture(command, **kwargs):
        calls.append((command, kwargs))
        return job.subprocess.CompletedProcess(command,0,stdout="ready")

    monkeypatch.setattr(job.subprocess, "run", capture)
    monkeypatch.setenv("MKL_CBWR", "AUTO")
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", "wrong")
    job.isolated(RUN, job.STUDY, SHA)
    assert len(calls) == 1
    command, options = calls[0]
    assert options["cwd"] == Path("/content") and options["stdout"] is job.subprocess.PIPE
    assert options["stdin"] == job.subprocess.DEVNULL
    env = options["env"]
    assert all(env[k] == v for k, v in export.ENV.items())
    assert env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == env["HF_HUB_DISABLE_TELEMETRY"] == "1"
    assert command[-7:] == ["--worker", "--job", RUN, "--study", job.STUDY, "--source", SHA]


def test_ledger_validates_job_environment_and_elapsed_time():
    request = empty_request()
    result = evidence_record(request, SHA)
    job.audit(request, result, RUN, SHA)
    for changed in (
        {"job": "d" * 32}, {"source": "c" * 63}, {"split": "ravdess"},
        {"peak_bytes": 0}, {"capacity": 10}, {"calibration_s": 141}, {"seconds": np.nan},
        {"transformers": "wrong"}, {"seconds": 1e6}, {"blocks": [{}]}, {"labels": []},
    ):
        with pytest.raises(ValueError):
            job.audit(request, result | changed, RUN, SHA)


@pytest.mark.parametrize("capacity,partial", [(True, False), (True, True), (False, False)])
def test_only_precise_preassignment_refusal_releases_attempt(tmp_path, monkeypatch, capacity, partial):
    monkeypatch.setattr(job, "OUTPUT", tmp_path)
    root = job.folder(RUN)
    root.mkdir()
    job.write(root / "source.json", empty_request())
    calls = []

    def execute(cmd):
        calls.append(cmd)
        if partial:
            job.write(root / "complete.json", {})
        if capacity:
            raise remote.NoCapacity(SHA)
        raise ValueError("gate failure")

    monkeypatch.setattr(remote, "execute", execute)
    with pytest.raises(remote.NoCapacity if capacity else ValueError):
        job.dispatch(["colab-pool"], RUN, "calibration", job.sha(root / "source.json"))
    assert len(calls) == 1 and (root / "abort.json").exists()
    released = capacity and not partial
    assert (root / "unassigned.json").exists() is released
    assert job.attempt("calibration").exists() is not released
    if not released:
        with pytest.raises(FileExistsError):
            job.dispatch(["colab-pool"], RUN, "calibration", job.sha(root / "source.json"))
        assert len(calls) == 1


def test_worker_logs_reason_and_propagates_failure(monkeypatch, capsys):
    def fail(command, **kwargs):
        return job.subprocess.CompletedProcess(
            command,
            1,
            stdout="https://example.invalid/payload\nBearer test_string\nNumerical mismatch at xr8",
        )

    monkeypatch.setattr(job.subprocess, "run", fail)
    with pytest.raises(job.subprocess.CalledProcessError):
        job.isolated(RUN, job.STUDY, SHA)
    message = capsys.readouterr().out
    assert "Numerical mismatch at xr8" in message
    assert "example.invalid" not in message and "test_string" not in message


def test_frame_archives_are_grouped_and_sealed(tmp_path, monkeypatch):
    root = tmp_path / "up"
    root.mkdir()
    monkeypatch.setattr(job, "PINS", {})
    (root / job.HERE.name).write_text("")
    (root / "source.json").write_text("{}")
    (root / "colab_entry.py").write_text("")
    rows = []
    for i in range(3):
        name = f"frames_{i // 2:03}/{64 * i:05}.npz"
        rows.append({"path": name})
        (root / name).parent.mkdir(exist_ok=True)
        (root / name).write_bytes(bytes([i]))
    cmd = ["--upload", "x", "--download"]
    job.transfer(root, cmd, {"packets": rows})
    archives = [p for p in root.glob("*.zip")]
    assert {p.name for p in archives} == {
        "code.zip",
        "frames_000.zip",
        "frames_001.zip",
    }
    assert cmd.count("--upload") == len(job.PARTS) + len(archives)
    received = tmp_path / "received"
    received.mkdir()
    for path in archives:
        (received / path.name).write_bytes(path.read_bytes())
    entry = root / "colab_entry.py"
    monkeypatch.chdir(received)
    runpy.run_path(str(entry))
    for row in rows:
        assert Path(row["path"]).read_bytes() == (root / row["path"]).read_bytes()
    Path("frames_000.zip").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="Changed P66"):
        runpy.run_path(str(entry))
