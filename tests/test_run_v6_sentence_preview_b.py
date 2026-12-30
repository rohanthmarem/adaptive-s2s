import hashlib
import json
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import run_v6_sentence_preview_b as job


def fingerprint(raw):
    return hashlib.sha256(raw).hexdigest()


def trace(identifier):
    return (
        b"[colab-pool] Account: mac (test@example.invalid, 0.00 CU, 0 active)\n"
        + f"[colab] Creating session 'sentencepreview-{identifier[:8]}'...\n".encode()
        + b"synthetic stack\nColabRequestError: Failed to issue request POST \n"
        b"https://colab.research.google.com/tun/m/assign?nbh="
        b"12345678_bcde_4567_89af_98765\n1234567........&variant=GPU&accelerator=T4: Service Unavailable\n"
    )


@pytest.fixture
def trial(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    monkeypatch.setattr(job, "ROOT", root / "sibling")
    monkeypatch.setattr(job.original, "ROOT", root / "original")
    monkeypatch.setattr(job, "LOG", root / "local.log")
    monkeypatch.setattr(job.assignment, "TRACE", fingerprint(b"synthetic stack\n"))
    monkeypatch.setattr(job.original, "pool_status", Mock(return_value={"test": True}))
    ids = iter(ch * 32 for ch in "abc")
    monkeypatch.setattr(job.uuid, "uuid4", lambda: SimpleNamespace(hex=next(ids)))
    plan = {"uploads": {}, "t4": {"packages": []}}
    context = job.Context(plan, "f" * 32, "1" * 64, "2" * 64)

    def signature(spec, device, identifier, status):
        assert spec is plan and device == "t4"
        return {"job": identifier, "device": device, "pool": status}

    def command(temp, target, spec, header):
        assert spec is plan and temp.is_dir() and target.is_relative_to(job.ROOT)
        target.mkdir()
        job.write(target / "source.json", header)
        return ["fake", header["job"], target]

    monkeypatch.setattr(job.original, "signature", signature)
    monkeypatch.setattr(job.original, "remote_command", command)
    monkeypatch.setattr(job, "registered", lambda: context)
    monkeypatch.setattr(job.assignment, "execute", Mock(side_effect=AssertionError("Unexpected dispatch")))
    return context


def reject(cmd):
    raw = trace(cmd[1])
    sys.stdout.buffer.write(raw)
    raise job.assignment.NoCapacity(fingerprint(raw))


def test_original_failure_requires_exact_controller_exit_and_empty_worker(trial):
    original = job.original.ROOT / "t4"
    original.mkdir(parents=True)
    header = job.original.signature(trial.plan, "t4", trial.original_job, {})
    job.write(original / "source.json", header)
    source = job.sha(original / "source.json")
    job.write(original / "exit.json", {"source": source, "success": False, "controller_ns": 10})
    raw = trace(trial.original_job)
    job.LOG.write_bytes(raw + b"controller returned non-zero exit status 1.\n")
    proof = {
        "exit": job.sha(original / "exit.json"), "source": source, "controller": job.sha(job.LOG),
        "assignment": fingerprint(raw), "assignment_lines": len(raw.splitlines()),
    }
    assert job.previous_failure(trial.plan, proof) == trial.original_job
    with pytest.raises(ValueError):
        job.previous_failure(trial.plan, proof | {"assignment": "1" * 64})
    (original / "requests.jsonl").touch()
    with pytest.raises(ValueError):
        job.previous_failure(trial.plan, proof)


def test_preview_is_local_and_m5_is_unavailable(trial, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["run", "--preview"])
    job.main()
    preview = json.loads(capsys.readouterr().out)
    assert preview["study"] == "D39B" and preview["original_failed"] and not preview["spent"]
    monkeypatch.setattr(sys, "argv", ["run", "--launch", "--device", "m5"])
    with pytest.raises(SystemExit):
        job.main()
    assert not job.ROOT.exists()
    job.original.pool_status.assert_not_called()
    job.assignment.execute.assert_not_called()


def test_each_manual_launch_once_then_exact_original_verifier(trial, monkeypatch):
    def execute(cmd):
        if cmd[1][0] != "c":
            reject(cmd)
        sys.stdout.buffer.write(b"success\n")

    dispatcher = Mock(side_effect=execute)
    monkeypatch.setattr(job.assignment, "execute", dispatcher)
    for index, letter in enumerate("ab"):
        with pytest.raises(job.assignment.NoCapacity):
            job.launch(trial)
        slot = job.ROOT / f"{index:06d}"
        assert (slot / "transport.log").read_bytes() == trace(letter * 32)
        assert all(p.stat().st_mode & 0o777 == 0o400 for p in job.refusal_files(slot))
        assert dispatcher.call_count == index + 1
    assert job.launch(trial) == "c" * 32
    with pytest.raises(ValueError, match="already attempted"):
        job.launch(trial)
    assert dispatcher.call_count == job.original.pool_status.call_count == 3
    assert not job.original.ROOT.exists()
    evaluation = {"worker": {"result": {"summary": {
        "trials": 36, "triples": 12, "matched_accepted": 7, "status": {}, "failures": [],
    }}}}
    verify = Mock(return_value=evaluation)
    monkeypatch.setattr(job.original, "verify", verify)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "argv", ["run", "--freeze", "--device", "t4"])
    job.main()
    verify.assert_called_once_with("t4", trial.plan, job.ROOT / "000002/t4")
    saved = job.read(job.ROOT / "t4.json")
    assert saved["evaluation"] == evaluation and len(saved["refusals"]) == 2
    assert job.read(job.ROOT / "000002/reservation.json")["previous"] == saved["refusals"][1]["proof"]
    with pytest.raises(FileExistsError):
        job.main()
    monkeypatch.setattr(sys, "argv", ["run", "--verify"])
    job.main()
    assert dispatcher.call_count == 3


@pytest.mark.parametrize("change", ["extra", "wrong_job", "wrong_digest", "partial", "unclassified"])
def test_ambiguous_assignment_or_worker_failure_is_terminal(trial, monkeypatch, change):
    def uncertain(cmd):
        raw = trace(("e" * 32) if change == "wrong_job" else cmd[1])
        if change == "extra":
            raw += b"started\n"
        if change == "partial":
            (cmd[2] / "requests.jsonl").touch()
        sys.stdout.buffer.write(raw)
        if change == "unclassified":
            raise subprocess.CalledProcessError(1, cmd)
        raise job.assignment.NoCapacity("0" * 64 if change == "wrong_digest" else fingerprint(raw))

    dispatcher = Mock(side_effect=uncertain)
    monkeypatch.setattr(job.assignment, "execute", dispatcher)
    with pytest.raises((ValueError, RuntimeError)) as error:
        job.launch(trial)
    assert not isinstance(error.value, job.assignment.NoCapacity)
    with pytest.raises(ValueError):
        job.launch(trial)
    assert dispatcher.call_count == 1
    assert not job.read(job.ROOT / "000000/t4/exit.json")["success"]


def test_changed_refusal_blocks_the_next_request(trial, monkeypatch):
    dispatcher = Mock(side_effect=reject)
    monkeypatch.setattr(job.assignment, "execute", dispatcher)
    with pytest.raises(job.assignment.NoCapacity):
        job.launch(trial)
    log = job.ROOT / "000000/transport.log"
    log.chmod(0o600)
    log.write_bytes(trace("a" * 32) + b"changed")
    log.chmod(0o400)
    with pytest.raises(ValueError, match="Modified"):
        job.launch(trial)
    assert dispatcher.call_count == 1
