import argparse
import base64
import json
import os
import secrets
import shlex
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

from scripts.reasoning_requests import ARMS, PROTOCOL, REGISTRY, ROOT, canonical, key, package, require, sha
from scripts.reasoning_requests_score import blind, score


LOCK = REGISTRY / "lock.json"
HOME = ROOT / "out/reasoning/requests"
TRAINER = ROOT / "scripts/reasoning_requests_train.py"
SOURCES = (
    "scripts/reasoning_requests.py",
    "scripts/reasoning_requests_guard.py",
    "scripts/reasoning_requests_mock.py",
    "scripts/reasoning_requests_score.py",
    "scripts/reasoning_requests_job.py",
    "scripts/reasoning_requests_train.py",
    "tests/test_reasoning_requests.py",
)


def now():
    return datetime.now(UTC).isoformat(timespec="seconds")


def save(path, data):
    with path.open("xb") as stream:
        stream.write(json.dumps(data, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n")


def registration():
    data, labels = package()
    return {
        "protocol_sha256": sha(PROTOCOL.read_bytes()),
        "source_sha256": {name: sha((ROOT / name).read_bytes()) for name in SOURCES},
        "training_sha256": key(data["train"]),
        "stress_sha256": key(data["prompts"]),
        "binding_sha256": key([(i, arm, trial.index, trial.world, trial.move) for i, (arm, trial) in labels.items()]),
        "per_arm": {arm: sum(a == arm for a, _ in labels.values()) for arm in ARMS},
    }


def verified(pin):
    raw = LOCK.read_bytes()
    require(pin == sha(raw), "Incorrect registration pin")
    record = json.loads(raw)
    require(record["design"] == registration(), "Design changed after registration")
    return json.loads(PROTOCOL.read_bytes())


def packet(plan, pin, recipient, job, stress_pin="0" * 64, train_pin="0" * 64):
    spec = {k: plan[k] for k in ("model", "revision", "transformers", "tokenizer", "weights", "train", "runtime")}
    spec["stress"] = {k: plan["stress"][k] for k in ("input_cap", "output_cap_including_stop", "batch")}
    data, _ = package()
    return canonical({"lock": pin, "job": job, "spec": spec, "recipient": recipient, "data": data,
                      "stress_token_pin": stress_pin, "train_token_pin": train_pin})


def command(folder, job, packet_hash, deadline):
    return [
        "colab-pool", "run", "--account", "auto", "--gpu", "T4",
        "--session", "requests-" + job[:10], "--pip", "transformers==5.27.1",
        "--upload", f"{folder / 'public.json'}:/content/public.json",
        "--upload", f"{folder / 'recipient.pem'}:/content/recipient.pem",
        "--upload", f"{TRAINER}:/content/requests_train.py",
        "--download", f"/content/return.json:{folder / 'return.json'}",
        "--download-on-fail", "--timeout", "1500", str(folder / "entry.py"),
        "--", packet_hash, str(deadline),
    ]


def entry(expected):
    return f"""import hashlib, json, subprocess, sys, time
from pathlib import Path
source = Path('/content/requests_train.py')
dest = Path('/content/return.json')
try:
    if hashlib.sha256(source.read_bytes()).hexdigest() != {expected!r} or dest.exists():
        raise RuntimeError('Unverified runner or reused session')
    limit = int(sys.argv[2]) - time.time() - 5
    if not 0 < limit <= 1500:
        raise RuntimeError('Expired slot')
    subprocess.run([sys.executable, '-I', '-u', str(source), *sys.argv[1:]], cwd='/content',
                   check=True, stdin=subprocess.DEVNULL, timeout=limit)
finally:
    if not dest.exists():
        dest.write_text(json.dumps(dict(ok=False, packet=sys.argv[1], error='runner_aborted')))
"""


def preview(pin):
    plan = verified(pin)
    blob = packet(plan, pin, "0" * 64, "0" * 32)
    return {
        "lock": pin, "packet_bytes": len(blob), "stress": key(json.loads(blob)["data"]["prompts"]),
        "command_preview": shlex.join(command(HOME / pin, "JOB", "PACKET_SHA256", "UTC_DEADLINE")),
        "train_token_cap": 24576, "generations": 480, "output_token_cap": 23040,
        "assignment_retries": 0, "assigns_account": False,
    }


def recipient(folder):
    cert, private = folder / "recipient.pem", folder / "private.pem"
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:3072", "-sha256", "-nodes", "-days", "1",
         "-subj", "/CN=synthetic-replies", "-keyout", str(private), "-out", str(cert)],
        stdin=subprocess.DEVNULL, capture_output=True, check=True, timeout=12,
    )
    private.chmod(0o600)
    return sha(cert.read_bytes())


def decrypt(folder, encrypted):
    return subprocess.run(
        ["openssl", "smime", "-decrypt", "-binary", "-inform", "DER", "-recip", str(folder / "recipient.pem"),
         "-inkey", str(folder / "private.pem")],
        input=encrypted, capture_output=True, check=True, timeout=12,
    ).stdout


def eligible(status):
    free = [a for a in status["accounts"] if a.get("status") == "ready" and a.get("free")
            and a.get("active_assignments") == 0]
    return bool(free) and max(free, key=lambda account: account.get("balance_cu") or 0).get("transport") == "local"


def validation(stage, pin):
    record = json.loads((REGISTRY / (stage + ".json")).read_bytes())
    require(record["ok"] is True and record["pin"] == pin and record["stage"] == stage
            and record["growth_mib"] == record["new_swapouts"] == 0 and record["max_pressure"] == 1
            and record["samples"] >= 5 and record["min_gib"] >= 7
            and record["peak_mib"] <= {"register": 140, "mock": 600, "tokenizer": 950}[stage],
            "Invalid check receipt")
    return record["result"]


def launch(pin):
    plan = verified(pin)
    folder = HOME / pin
    require(not folder.exists() and folder.resolve() == folder, "Existing or redirected attempt")
    mock = validation("mock", pin)
    tokens = validation("tokenizer", pin)
    require(mock["seal"] and mock["bare"] and tokens["within_budget"], "Preflight failure")
    status = subprocess.run(["colab-pool", "status", "--json"], stdin=subprocess.DEVNULL,
                            capture_output=True, check=True, timeout=20)
    require(eligible(json.loads(status.stdout)), "No free account with local retry controls")
    folder.mkdir(parents=True, exist_ok=False, mode=0o700)
    job = secrets.token_hex(16)
    blob = packet(plan, pin, recipient(folder), job, tokens["stress_token_pin"], tokens["train_token_pin"])
    (folder / "public.json").write_bytes(blob)
    registered = json.loads(LOCK.read_bytes())["design"]["source_sha256"]
    (folder / "entry.py").write_text(entry(registered[str(TRAINER.relative_to(ROOT))]))
    deadline = int(time.time()) + plan["runtime"]["seconds"]
    args = command(folder, job, sha(blob), deadline)
    save(folder / "attempt.json", dict(job=job, lock=pin, packet=sha(blob), argv=args, utc=now(), deadline=deadline))
    env = os.environ | {"PYTHONUNBUFFERED": "1", "COLAB_CLI_ASSIGN_RETRIES": "0", "COLAB_CLI_REQUEST_TIMEOUT": "120"}
    result = subprocess.run(args, stdin=subprocess.DEVNULL, env=env)
    require(result.returncode == 0, "Attempt failed. No retry.")
    raw = (folder / "return.json").read_bytes()
    receipt = json.loads(raw)
    require(receipt.get("ok") is True and receipt["job"] == job and receipt["lock"] == pin
            and receipt["train_token_pin"] == tokens["train_token_pin"]
            and receipt["stress_token_pin"] == tokens["stress_token_pin"]
            and receipt["groups"] == tokens["groups"] and receipt["train_tokens"] == tokens["training_tokens"]
            and receipt["parameters"] == 8192 and receipt["revision"] == plan["revision"] and "T4" in receipt["device"]
            and receipt["packet"] == sha(blob) and receipt["generations"] == 480 and receipt["steps"] == 48
            and receipt["peak_bytes"] <= 8 * 2**30 and receipt["finish_epoch"] <= deadline, "Invalid receipt")
    require(sha(base64.b64decode(receipt["ciphertext"], validate=True)) == receipt["ciphertext_sha256"],
            "Invalid ciphertext")
    prediction_lock = dict(job=job, lock=pin, receipt=sha(raw), utc=now())
    save(folder / "predictions.json", prediction_lock)
    return prediction_lock | {"prediction_pin": sha((folder / "predictions.json").read_bytes())}


def evaluate(pin, prediction_pin):
    plan = verified(pin)
    folder = HOME / pin
    record = (folder / "predictions.json").read_bytes()
    require(sha(record) == prediction_pin, "Unverified prediction lock")
    locked = json.loads(record)
    raw = (folder / "return.json").read_bytes()
    require(locked["lock"] == pin and sha(raw) == locked["receipt"], "Prediction lock mismatch")
    receipt = json.loads(raw)
    clear = decrypt(folder, base64.b64decode(receipt["ciphertext"], validate=True))
    require(sha(clear) == receipt["plaintext_sha256"], "Damaged reply payload")
    data = json.loads(clear)
    codes = base64.b64decode(data["codes"], validate=True)
    require(data["job"] == locked["job"] and len(codes) == 32768 and sha(codes) == receipt["prefix_sha256"],
            "Result binding")
    _, labels = package()
    result = score(labels, data["outputs"], plan["analysis"]["quality_screen"])
    require(sum(arm["generated_tokens"] for arm in result["totals"].values()) == receipt["new_tokens"],
            "Generated length mismatch")
    audit, mapping = blind(labels, data["outputs"], secrets.token_hex(32))
    local = folder / "local"
    local.mkdir(mode=0o700)
    save(local / "outputs.json", data["outputs"])
    (local / "prefix.f32le").write_bytes(codes)
    save(local / "masked.json", audit)
    save(local / "assignment.json", mapping)
    save(local / "scores.json", result)
    return {"totals": result["totals"], "learned_minus": result["learned_minus"],
            "audit_rows": len(audit), "prediction_pin": prediction_pin}


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("preview", "launch", "evaluate"):
        sub = actions.add_parser(name)
        sub.add_argument("--lock", required=True)
        if name == "evaluate":
            sub.add_argument("--prediction-pin", required=True)
    args = parser.parse_args()
    if args.action == "evaluate":
        result = evaluate(args.lock, args.prediction_pin)
    else:
        result = (preview if args.action == "preview" else launch)(args.lock)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
