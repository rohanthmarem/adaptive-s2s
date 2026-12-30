import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import reasoning_replay as replay
from scripts import reasoning_replay_common as proof
from scripts import reasoning_replay_gpu as worker
from scripts import reasoning_replay_lock as lock
from scripts import reasoning_softprefix as p97
from scripts import reasoning_softprefix_lock as old
from scripts import reasoning_softprefix_score as score


USAGE = {"peak_cpu_bytes": 1024, "peak_reserved_bytes": 4096, "peak_allocated_bytes": 2048}


def public(name):
    return json.loads((Path("experiments/reasoning") / name).read_bytes())


def evidence(root, monkeypatch):
    plan = public("replay_plan.json")
    cfg = public("softprefix_plan.json")
    stop = public("softprefix_stop.json")
    start = plan["original"]["release"]["issued"]
    root.mkdir()
    first = root / "p97"
    first.mkdir()
    for name in proof.CLIPS | (proof.CODE - {"plan.json"}) | {proof.COMMON, proof.WORKER}:
        path = root / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(name.encode())
    proof.write(root / "plan.json", cfg)
    pins = plan["original"]["pins"]
    pins["plan"] = proof.digest(root / "plan.json")
    files = {name: proof.digest(root / name) for name in proof.CLIPS | proof.CODE}
    preview = {
        "files": files, "trainer": files["reasoning_softprefix_gpu.py"], "study": "softprefix",
        "workload": plan["replay"]["workload"], "inputs": pins["inputs"], "sources": pins["sources"],
    }
    proof.write(root / "softprefix_preview.json", {"result": preview})
    pins["preview"] = proof.digest(root / "softprefix_preview.json")
    prior_request = preview | {"job": stop["job"], "allocated": start, "stop": start + 6960, "preview": pins["preview"]}
    proof.write(first / "source.json", prior_request)
    stop["attempt_sha256"] = proof.digest(first / "source.json")
    stamp = {
        "job": stop["job"], "source": stop["attempt_sha256"], "plan": pins["plan"], "body": cfg["model"]["body"],
        "device": "Tesla T4", "torch": "synthetic", "transformers": cfg["model"]["transformers"],
        "setup_seconds": 15.0, "deterministic": True, "threads": 1, "workspace": ":4096:8",
    }
    probe = USAGE | {
        "padding_and_words_equal": True, "greedy_replay_equal": True, "final_loss": 1, "initial_loss": 2,
        "active_logp_max_abs": 0.3, "forecast_remaining": 30, "available_remaining": 99, "decode_steps": 20,
        "seconds": 3.0, "rank_seconds": 0.01, "decode_seconds": 0.1, "update_seconds": 0.4,
    }
    setup = stamp | {"probe": probe}
    proof.write(first / "preflight.json", setup)
    arms = {}
    for name in proof.FITS:
        path = first / f"{name}.pt"
        path.write_bytes(name.encode())
        arms[name] = USAGE | {"checkpoint": proof.digest(path), "steps": 34, "swaps": 202 if name == "shuffled" else 0,
                              "mean_step_loss": 0.5, "seconds": 2.25, "order": "same", "initial": "same"}
    fits = stamp | {"arms": arms}
    proof.write(first / "fits.json", fits)
    for name in proof.ARMS:
        rows = 142 if name == "fixed_swap" else 110
        arrays = {
            "scores": np.full((rows, 5), -2.0, np.float32), "tokens": np.full((rows, 40), 248044, np.int64),
            "lengths": np.ones(rows, np.int64),
        }
        if name in (*proof.FITS, "text"):
            arrays.update(rule_tokens=np.full((rows, 2, 8), 248044, np.int64),
                          rule_lengths=np.ones((rows, 2), np.int64))
        np.savez(first / f"{name}_prediction.npz", **arrays)
    stop["inventory"] = proof.outputs(first, proof.COPIES | {"source.json"})
    proof.write(root / "softprefix_stop.json", stop)
    pins["stop"] = proof.digest(root / "softprefix_stop.json")
    proof.write(root / "replay_plan.json", plan)
    plan_sha = proof.digest(root / "replay_plan.json")
    monkeypatch.setattr(proof, "PLAN_SHA", plan_sha)
    sources = {"study": "P111", "plan": plan_sha, "files": {k: "4" * 64 for k in plan["sources"]}}
    for key in (proof.COMMON, proof.WORKER):
        sources["files"]["scripts/" + key] = proof.digest(root / key)
    proof.write(root / "replay_sources.json", sources)
    anchor = proof.digest(root / "replay_sources.json")
    uploads = proof.expected_files(plan, sources, preview, stop, anchor)
    request = {
        "study": "replay", "plan": plan_sha, "sources": anchor, "origin": stop["job"], "workload": preview["workload"],
        "job": "7" * 32, "trainer": uploads[proof.WORKER], "allocated": start + 2000, "stop": start + 2300,
        "files": uploads, "preview": "5" * 64, "payload_bytes": sum((root / k).stat().st_size for k in uploads),
        "forecast_seconds": proof.forecast(preview["workload"], setup, True),
    }
    proof.write(root / "source.json", request)
    return request, cfg, setup, fits


def test_strict_private_replay_packet_and_rebinding(tmp_path, monkeypatch):
    root = tmp_path.resolve() / "packet"
    request, cfg, setup, fits = evidence(root, monkeypatch)
    assert proof.bundle(root, request) == (cfg, setup, fits)
    assert set(request["files"]) == proof.UPLOAD
    assert not any(k.startswith("train") or k in ("owner.json", "log") for k in proof.UPLOAD)
    for override in (
        {"job": request["origin"]}, {"study": "softprefix"}, {"stop": request["allocated"] + 5312},
        {"stop": request["allocated"] + 5}, {"forecast_seconds": 0},
        {"files": request["files"] | {"train_features.npz": "5" * 64}}, {"gate": "open"},
    ):
        with pytest.raises(ValueError):
            proof.bundle(root, request | override)
    for name in ("p97/preflight.json", "p97/g960.pt", "p97/g8_prediction.npz", "test_language.npz",
                 "p97/source.json", "softprefix_stop.json", "reasoning_softprefix_gpu.py", "replay_sources.json"):
        target = root / name
        original = target.read_bytes()
        target.write_bytes(original + b" ")
        with pytest.raises(ValueError):
            proof.bundle(root, request)
        target.write_bytes(original)
    bad = root / "duplicate.json"
    bad.write_text('{"body":"old","body":"new"}')
    with pytest.raises(ValueError, match="Duplicate"):
        proof.read(bad)
    (root / "train_language.npz").write_bytes(b"excluded")
    with pytest.raises(ValueError, match="Unexpected"):
        proof.bundle(root, request)


def test_no_legacy_success_or_changed_fit_accepted(tmp_path, monkeypatch):
    root = tmp_path.resolve() / "packet"
    request, cfg, setup, fits = evidence(root, monkeypatch)
    plan = proof.read(root / "replay_plan.json")
    stop = proof.read(root / "softprefix_stop.json")
    preview = proof.read(root / "softprefix_preview.json")["result"]
    first = proof.read(root / "p97/source.json")
    for mutation in ({"protocol_completed": True}, {"repeat_fits": True}, {"grades_read": True},
                     {"inventory": stop["inventory"] | {"complete.json": "1" * 64}}):
        with pytest.raises(ValueError):
            proof.origin(plan, cfg, preview, stop | mutation, first)
    for key, value in (("initial", "other"), ("order", "other"), ("steps", 35), ("swaps", 201),
                       ("checkpoint", "7" * 64), ("peak_cpu_bytes", proof.CPU + 1),
                       ("peak_reserved_bytes", proof.GPU + 1), ("mean_step_loss", float("nan"))):
        changed = copy.deepcopy(fits)
        changed["arms"]["shuffled"][key] = value
        with pytest.raises(ValueError):
            proof.validate_fits(plan, cfg, stop, setup, changed)
    out = root / "results"
    out.mkdir()
    proof.copy_evidence(root, out, request)
    with pytest.raises(ValueError, match="Occupied"):
        proof.copy_evidence(root, root / "results", request)


def test_transport_stages_only_the_allowlist_and_exact_t4_command(tmp_path, monkeypatch):
    root = tmp_path.resolve() / "packet"
    request, cfg, _, _ = evidence(root, monkeypatch)
    monkeypatch.setattr(old, "plan", lambda: cfg)
    monkeypatch.setattr(replay, "TRAINER", root / proof.WORKER)
    folder, target = root.parent / "copy", root.parent / "return"
    folder.mkdir()
    files = {k: root / k for k in proof.UPLOAD}
    command = replay.stage(folder, target, files, request)
    assert command[:8] == ["colab-pool", "run", "--account", "auto", "--gpu", "T4", "--session", "replay-77777777"]
    assert command[command.index("--timeout") + 1] == "300"
    assert "--download-on-fail" in command and not {"--keep", "--env"}.intersection(command)
    assert proof.digest(target / "source.json") == proof.digest(root / "source.json")
    assert {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()} == (
        proof.UPLOAD | {"source.json", "colab_entry.py"}
    )


def reverse_stub(request, setup, calls):
    def frozen(path, model):
        calls.append("frozen")
        return object()

    def load(root, split, cfg):
        calls.append(split)
        return split

    def evaluate(lm, test, fixed, trained, out, reverse):
        assert (test, fixed, reverse) == ("test", "fixed", True) and set(trained) == set(proof.FITS)
        calls.append("reverse")
        reports = {}
        for arm in reversed(proof.ARMS):
            with np.load(out / f"{arm}_prediction.npz", allow_pickle=False) as archive:
                packet = dict(archive)
            initial = dict(packet)
            packet["scores"] = np.nextafter(initial["scores"], np.float32(0))
            np.savez(out / f"{arm}_replay.npz", **packet)
            reports[arm] = USAGE | {"seconds": 0.1, "score_max_abs": score.compare_outputs(initial, packet)}
        return reports

    return SimpleNamespace(
        frozen=frozen, load_data=load, schedule=lambda a, b: request["workload"], usage=lambda: USAGE,
        evaluate=evaluate, audit=SimpleNamespace(model_hash=lambda lm: setup["body"]),
        np=np, parity=score.compare_outputs,
    )


def test_reverse_schedule_once_from_clean_inputs_and_supervisor_proof(tmp_path, monkeypatch):
    root = tmp_path.resolve() / "packet"
    request, cfg, setup, fits = evidence(root, monkeypatch)
    source = proof.digest(root / "source.json")
    calls = []
    gpu = reverse_stub(request, setup, calls)
    clock = [request["allocated"] + 5]
    monkeypatch.setattr(worker, "time", SimpleNamespace(time=lambda: clock[0], perf_counter=worker.time.perf_counter))

    def fake_child(command):
        assert command[-2:] == ["--parent", str(os.getpid())] and command[1:3] == ["-B", "-u"]
        out = root / "results"
        proof.copy_evidence(root, out, request)
        replay = worker.reverse(gpu, proof, root, root, cfg, request, setup, fits)
        clock[0] += 10
        detail = {k: setup[k] for k in ("torch", "transformers", "device", "threads", "workspace", "deterministic")}
        proof.write(out / "worker.json", detail | replay | USAGE | {
            "job": request["job"], "study": "P111", "source": source, "plan": proof.PLAN_SHA,
            "origin": request["origin"], "fresh_process": True, "wall_seconds": 14.0,
            "outputs": proof.outputs(out, proof.RESULTS),
        })
        return 1024

    monkeypatch.setattr(worker, "isolated", fake_child)
    monkeypatch.setattr(worker, "peak", lambda: 65536)
    worker.supervise(root, proof, request, source, lambda: None)
    assert calls == ["frozen", "test", "fixed", "reverse"]
    out = root / "results"
    report = proof.read(out / "worker.json")
    complete = proof.read(out / "complete.json")
    assert complete["original_protocol_completed"] is complete["original_peak_verified"] is False
    assert set(complete["outputs"]) == proof.WORKER_OUTPUTS
    assert report["replay"]["fixed_swap"]["score_bits_changed_values"] == 142 * 5
    assert not report["replay"]["g960"]["score_bitwise"]
    assert proof.digest(root / "p97/g960_prediction.npz") == complete["outputs"]["g960_prediction.npz"]
    for changed in ({"original_protocol_completed": True}, {"child_exit": 1}, {"original_peak_verified": True},
                    {"controller_peak_cpu_bytes": proof.CPU + 1}, {"child_peak_cpu_bytes": proof.CPU + 1},
                    {"source": "b" * 64}, {"wall_seconds": 301}, {"outputs": {}}):
        with pytest.raises(ValueError):
            proof.validate_completion(complete | changed, report, request, source, setup)
    for changed in ({"fit_calls": 1}, {"forward_calls": 1}, {"fresh_process": False}, {"body_after": "different"},
                    {"order": list(proof.ARMS)}, {"replay": {}}, {"torch": "changed"}, {"device": "A100"}):
        with pytest.raises(ValueError):
            proof.validate_completion(complete, report | changed, request, source, setup)
    with pytest.raises(ValueError, match="Occupied"):
        worker.supervise(root, proof, request, source, lambda: None)
    verify_host(root, request, cfg, setup, fits, monkeypatch)


def synthetic_grade(folder, predictions):
    if lock.read("verified")["owner_verified"] != lock.committed(lock.record("predictions")):
        raise AssertionError("Missing owner verification")
    if lock.read("predictions") != predictions or not lock.read("inputs")["files"]:
        raise AssertionError("Changed grade inputs")
    return {
        "scope": lock.plan()["scope"], "results": {key: {} for key in predictions["conditions"]},
        "gate": {"promotion": False, "all_pass": False, "conditions": {"test": False}},
    }


def verify_host(root, request, cfg, setup, fits, monkeypatch):
    from scripts.run_v6_colab import verify_download

    monkeypatch.chdir(root)
    monkeypatch.setattr(lock, "JOB", Path("results"))
    monkeypatch.setattr(lock, "LEASE", Path("source.json"))
    monkeypatch.setattr(lock, "EXIT", Path("release.json"))
    monkeypatch.setattr(lock, "WEIGHT", Path("p97/g960.pt"))
    monkeypatch.setattr(lock, "PLAN_SHA", proof.PLAN_SHA)
    monkeypatch.setattr(lock, "plan", lambda: proof.read(Path("replay_plan.json")))
    monkeypatch.setattr(p97, "JOB", Path("p97"))
    monkeypatch.setattr(p97, "LEASE", Path("p97/source.json"))
    monkeypatch.setattr(old, "ROOT", Path("host"))
    monkeypatch.setattr(old, "plan", lambda: cfg)
    test_path = old.ROOT / "packs/test_language.npz"
    test_path.parent.mkdir(parents=True)
    np.savez(test_path, text=np.arange(110)[:, None] % 3)
    files = {test_path.name: {"sha": proof.digest(test_path)}}
    monkeypatch.setattr(old, "read", lambda stage: {"inputs": {"files": files}}[stage])
    old.write(lock.JOB / "source.json", request)
    old.write(lock.EXIT, {
        "job": request["job"], "source": old.fingerprint(request), "issued": request["allocated"],
        "ended": request["allocated"] + 30, "released": True, "exit": 0, "pool_seconds": 29.25,
    })
    verify_download(lock.JOB, request["job"])
    meta = {k: v for k, v in request.items() if k not in ("job", "allocated", "stop", "preview")}
    monkeypatch.setattr(lock, "validated", lambda: ({}, meta, setup, fits))
    stages = {"sources": {}, "preview": meta}

    def committed(path):
        name = path.stem.removeprefix("replay_")
        return request["preview"] if name == "preview" else old.fingerprint(stages[name])

    monkeypatch.setattr(old, "committed", committed)
    monkeypatch.setattr(lock, "read", stages.__getitem__)
    monkeypatch.setattr(score, "grade", synthetic_grade)
    stages["predictions"] = replay.returned()
    assert stages["predictions"]["original"]["cpu_guard_failed"]
    assert stages["predictions"]["original"]["peak_cpu_bytes"] is None
    assert stages["predictions"]["combined_seconds"] == 1679
    with pytest.raises(KeyError):
        replay.grade()
    stages["independent"] = replay.independent()
    assert stages["independent"]["independent_checks"]["fixed_swap"]["decisions"] == 1420
    assert stages["independent"]["independent_checks"]["text"]["generations"] == 330
    with pytest.raises(ValueError):
        replay.operator_check("9" * 64)
    seal = stages["independent"]["seal"]
    stages["verified"] = replay.operator_check(seal)
    stages["result"] = replay.grade()
    assert score.lock is old
    with pytest.raises(KeyError):
        replay.identity()
    stages["reverified"] = replay.reverify()
    assert replay.identity()["scientific_gate"] is False
    stages["result"]["results"]["text"] = {"altered": True}
    with pytest.raises(ValueError):
        replay.reverify()
    with pytest.raises(ValueError):
        replay.identity()
    (lock.JOB / "text_replay.npz").write_bytes(b"bad")
    with pytest.raises(ValueError):
        replay.grade()


def test_replay_tolerance_does_not_relax_decisions_or_discrete_fields():
    first = {"scores": np.full((1, 5), -1, np.float32), "tokens": np.array([[248044]], np.int64),
             "lengths": np.array([1]), "rule_lengths": np.array([[1, 1]]), "rule_tokens": np.zeros((1, 2, 8), int)}
    assert proof.exact_outputs(first, first)["score_bitwise"]
    next_value = first | {"scores": np.nextafter(first["scores"], np.float32(0))}
    assert not proof.exact_outputs(first, next_value)["score_bitwise"]
    assert score.compare_outputs(first, next_value) < 1e-6
    for name in ("tokens", "lengths", "rule_lengths", "rule_tokens"):
        with pytest.raises(ValueError):
            proof.exact_outputs(first, first | {name: first[name] + 1})
    for delta in (np.full((1, 5), 2e-5, np.float32), np.array([[2e-6, 0, 0, 0, 0]], np.float32)):
        with pytest.raises(ValueError):
            score.compare_outputs(first, first | {"scores": first["scores"] + delta})


def test_process_exit_and_peak_are_required(monkeypatch):
    child = SimpleNamespace(pid=21, returncode=None)
    monkeypatch.setattr(worker.subprocess, "Popen", lambda *a, **k: child)
    monkeypatch.setattr(worker.os, "wait4", lambda pid, options: (pid, 0, SimpleNamespace(ru_maxrss=98)))
    assert worker.isolated(["stub"]) == 98 * 1024
    monkeypatch.setattr(worker.os, "wait4", lambda pid, options: (pid, 256, SimpleNamespace(ru_maxrss=104)))
    with pytest.raises(RuntimeError):
        worker.isolated(["stub"])
