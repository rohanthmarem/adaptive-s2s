import json
import subprocess
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import reasoning_replay as replay
from scripts import reasoning_replay_common as proof
from scripts import reasoning_replay_lock as lock
from scripts import reasoning_softprefix as p97
from scripts import reasoning_softprefix_lock as old


def registered():
    return proof.read(lock.record("plan"), proof.PLAN_SHA)


def test_charge_includes_both_releases_without_claiming_old_completion():
    plan = registered()
    original, runtime = plan["original"], plan["runtime"]
    stop = proof.read(lock.parent_record("stop"), original["pins"]["stop"])
    start = original["release"]["issued"]
    first = {"allocated": start, "stop": start + 6960}
    prior = original["release"] | {"job": stop["job"], "source": stop["attempt_sha256"], "released": True}
    assert prior["exit"] == 0 and stop["protocol_completed"] is False
    lock.prior_release(plan, stop, first, prior)
    for override in ({"exit": 1}, {"source": "f" * 64}, {"released": False}, {"pool_seconds": 0}):
        with pytest.raises(ValueError):
            lock.prior_release(plan, stop, first, prior | override)
    assert runtime["max_session_seconds"] + runtime["cleanup_seconds"] + runtime["original_charge_seconds"] == 7200
    new = {"job": "8" * 32, "allocated": start + 1800, "stop": start + 1800 + 5311}
    source = "a" * 64
    release = {"job": new["job"], "source": source, "issued": new["allocated"], "exit": 0, "released": True,
               "ended": new["stop"] + 240, "pool_seconds": 5550.9}
    assert replay.release_check(release, new, source, runtime) == 5551
    for invalid in ({"exit": None}, {"released": False}, {"issued": start}, {"source": prior["source"]},
                    {"ended": release["ended"] + 0.01}, {"pool_seconds": 5551.001}, {"job": stop["job"]}):
        with pytest.raises(ValueError):
            replay.release_check(release | invalid, new, source, runtime)


def test_chain_requires_committed_source_and_every_intermediate_lock(tmp_path, monkeypatch):
    plan = registered()
    original = lock.record("plan").read_bytes()
    monkeypatch.chdir(tmp_path.resolve())
    lock.RECORDS.mkdir(parents=True)
    lock.record("plan").write_bytes(original)
    sealed = {lock.record("plan"): proof.PLAN_SHA}
    for name in plan["sources"]:
        file = Path(name)
        file.parent.mkdir(exist_ok=True)
        file.write_bytes(name.encode())
        sealed[file] = proof.digest(file)
    anchor = lock.record("sources")
    old.write(anchor, {"study": "P111", "plan": lock.PLAN_SHA,
                       "files": {name: sealed[Path(name)] for name in plan["sources"]}})
    sealed[anchor] = proof.digest(anchor)

    def committed(path, expected=None):
        if sealed.get(path) != proof.digest(path) or expected is not None and expected != sealed[path]:
            raise ValueError("Uncommitted receipt")
        return sealed[path]

    monkeypatch.setattr(old, "committed", committed)
    for stage in lock.CHAIN[1:]:
        row = {"at": stage}
        lock.publish(stage, row)
        with pytest.raises(ValueError, match="Uncommitted"):
            lock.read(stage)
        path = lock.record(stage)
        sealed[path] = proof.digest(path)
        assert lock.read(stage) == row
        with pytest.raises(FileExistsError):
            lock.publish(stage, row)
    independent = lock.record("independent")
    current = proof.read(independent)
    independent.write_text(json.dumps(current | {"prior": sealed[anchor]}))
    sealed[independent] = proof.digest(independent)
    with pytest.raises(ValueError, match="Broken"):
        lock.read("reverified")
    file = Path(plan["sources"][-1])
    file.write_bytes(b"changed")
    with pytest.raises(ValueError):
        lock.sources()


def test_host_disallows_unsafe_paths_reuse_and_unattested_grade(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path.resolve())
    replay.vacant()
    old.write(lock.LEASE, {"reserved": True})
    with pytest.raises(ValueError, match="one P111"):
        replay.vacant()
    innocent = Path("receipt")
    proof.write(innocent, {"x": 4})
    redirected = Path("alias")
    redirected.symlink_to(innocent)
    with pytest.raises(ValueError):
        proof.read(redirected)
    with pytest.raises(ValueError):
        proof.read(innocent, "d" * 64)
    monkeypatch.setattr(lock, "read", lambda stage: {"verified": {"owner_verified": "old"}}[stage])
    monkeypatch.setattr(old, "committed", lambda path: "new")
    with pytest.raises(ValueError, match="owner-inspected"):
        replay.grade()
    with pytest.raises(ValueError):
        replay.GradeReceipts.read("owner")
    with pytest.raises(ValueError):
        replay.GradeReceipts.record("result")


@pytest.mark.parametrize(("outcome", "release"), [(0, True), (0, False), (3, True), (None, True)])
def test_one_attempt_no_capacity_retry_and_cleanup_on_error(tmp_path, monkeypatch, outcome, release):
    plan = registered()
    monkeypatch.chdir(tmp_path.resolve())
    signature = {"job": "4" * 32, "allocated": 100, "stop": 900, "forecast_seconds": 25.0}
    command = ["colab-pool", "run", "--account", "auto", "--gpu", "T4", "--session", "replay-44444444"]
    times = iter([1.0, 2.0])
    monkeypatch.setattr(replay, "time", SimpleNamespace(time=lambda: 101, monotonic=lambda: next(times)))
    monkeypatch.setattr(old, "host_guard", lambda until: nullcontext())
    calls = []

    def wait(timeout):
        assert timeout == 844
        if outcome is None:
            raise subprocess.TimeoutExpired(command, timeout)
        return outcome

    def spawn(actual, env, start_new_session, stdin):
        assert actual == command and start_new_session and stdin == subprocess.DEVNULL
        assert env["COLAB_CLI_ASSIGN_RETRIES"] == "0" and env["COLAB_CLI_REQUEST_TIMEOUT"] == "120"
        calls.append("run")
        return SimpleNamespace(wait=wait)

    monkeypatch.setattr(replay, "subprocess", SimpleNamespace(Popen=spawn, DEVNULL=subprocess.DEVNULL))
    monkeypatch.setattr(p97, "terminate", lambda obj: calls.append("terminate"))
    monkeypatch.setattr(p97, "cleanup", lambda session: calls.append(session) or release)
    if outcome == 0 and release:
        replay.execute(command, signature, plan["runtime"])
    else:
        with pytest.raises(subprocess.TimeoutExpired if outcome is None else ValueError):
            replay.execute(command, signature, plan["runtime"])
    assert calls == ["run", "terminate", "replay-44444444"]
    stamp = proof.read(lock.EXIT)
    assert stamp["released"] == release and stamp["exit"] == outcome
    assert stamp["source"] == old.fingerprint(signature)
    with pytest.raises(ValueError):
        replay.vacant()


def test_admission_is_checked_before_any_claim_and_owner_blocks_apply(tmp_path, monkeypatch):
    plan = registered()
    monkeypatch.chdir(tmp_path.resolve())
    monkeypatch.setattr(lock, "validated", lambda: ({}, {}, {}, {}))
    monkeypatch.setattr(lock, "plan", lambda: plan)
    monkeypatch.setattr(old, "host_guard", lambda until: nullcontext())
    monkeypatch.setattr(p97, "pool_status", lambda: 0)
    with pytest.raises(ValueError, match="No ready"):
        replay.launch(6000)
    assert not lock.LEASE.exists()
    monkeypatch.setattr(p97, "pool_status", lambda: 1)
    monkeypatch.setattr(replay.uuid, "uuid4", lambda: SimpleNamespace(hex="a" * 32))
    monkeypatch.setattr(p97, "sessions", lambda: "replay-aaaaaaaa")
    with pytest.raises(ValueError, match="collision"):
        replay.launch(6000)
    assert not lock.LEASE.exists()
    start, end = "2026-12-30T20:00:00Z", "2026-12-30T21:00:00Z"
    with pytest.raises(ValueError, match="Conflicting"):
        p97.window(start, end, [f"{start}/{end}"], p97.instant(start))


def test_publication_only_after_reproducing_exact_prior_result(monkeypatch):
    result = {"scope": "audit", "gate": {"all_pass": True, "conditions": {"one": True}, "promotion": False},
              "results": {arm: {"count": 1} for arm in proof.ARMS}}
    monkeypatch.setattr(old, "plan", lambda: {"scope": "audit"})
    monkeypatch.setattr(lock, "read", lambda stage: {"result": result}[stage])
    monkeypatch.setattr(old, "committed", lambda path: path.name)
    monkeypatch.setattr(replay, "grade", lambda: result)
    checked = replay.reverify()
    assert checked["scientific_gate"] and not checked["promotion"] and not checked["original_protocol_completed"]
    monkeypatch.setattr(replay, "grade", lambda: result | {"other": "unexpected"})
    with pytest.raises(ValueError, match="reproduced"):
        replay.reverify()
    with pytest.raises(ValueError):
        replay.grade_proof(result | {"gate": result["gate"] | {"promotion": True}})
