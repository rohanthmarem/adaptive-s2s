import base64
import math
import subprocess

from scripts import reasoning_verbs_review as review
from scripts import reasoning_verbs_train as train
from scripts import reasoning_verbs_wire as wire
from scripts.reasoning_verbs_wire import check


def recipient(folder, stage):
    check(stage in ("dev", "held"), "recipient_stage")
    cert, key = folder / (stage + ".pem"), folder / (stage + "_private.pem")
    check(not any(p.exists() or p.resolve() != p for p in (cert, key)), "existing_key")
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:3072", "-sha256", "-nodes", "-days", "1",
         "-subj", "/CN=synthetic-" + stage, "-keyout", str(key), "-out", str(cert)],
        check=True, capture_output=True, stdin=subprocess.DEVNULL, timeout=15,
    )
    key.chmod(0o400)
    cert.chmod(0o400)
    return wire.sha(cert.read_bytes())


def envelope(record):
    check(type(record) is dict and set(record) == {"plaintext_sha256", "ciphertext_sha256", "ciphertext"},
          "envelope")
    check(review.DIGEST.fullmatch(record["plaintext_sha256"]), "plaintext_digest")
    encrypted = base64.b64decode(record["ciphertext"], validate=True)
    check(encrypted and wire.sha(encrypted) == record["ciphertext_sha256"], "ciphertext_digest")
    return encrypted


def decrypt(folder, stage, result):
    check(stage in ("dev", "held"), "stage")
    cert = review.regular(folder / (stage + ".pem"))
    key = review.regular(folder / (stage + "_private.pem"))
    check(key.stat().st_mode & 0o777 == 0o400, "private_mode")
    review.read_bound(cert, result["recipients"][stage], 16384)
    sealed = result["sealed"][stage]
    data = subprocess.run(
        ["openssl", "smime", "-decrypt", "-binary", "-inform", "DER",
         "-recip", str(cert), "-inkey", str(key)],
        input=envelope(sealed), capture_output=True, check=True, timeout=12,
    ).stdout
    check(wire.sha(data) == sealed["plaintext_sha256"], "plaintext_digest")
    decoded = wire.parse(data)
    check(wire.raw(decoded) == data, "serialization")
    return decoded


def fixture_frames(inputs):
    return [wire.Frame(r["id"], tuple(r[k] for k in review.INPUTS[:3]), 0, 0, r["cue"],
                       wire.MOVES.index(r["expected"]), int(r["kind"] == "preference"))
            for r in inputs]


def arm_names(plan, stage):
    check(stage in ("dev", "held"), "stage")
    return plan["development" if stage == "dev" else "held"]["arms"]


def validate_payload(payload, result, packet, stage):
    check(set(payload) == {"stage", "job", "lock", "rows", "token_ids", "gates"}, "payload_fields")
    check(payload["stage"] == stage and payload["job"] == packet["job"]
          and payload["lock"] == packet["lock"], "payload_binding")
    rows, sequences = payload["rows"], payload["token_ids"]
    inputs = packet["splits"][stage]
    ids = {r["id"] for r in inputs}
    check(len(ids) == len(inputs) and set(payload["gates"]) == ids
          and all(type(v) is bool for v in payload["gates"].values()), "gates")
    plan = packet["plan"]
    arms = arm_names(plan, stage)
    goal = {(ident, arm) for ident in ids for arm in arms}
    check(len(rows) == len(sequences) == result["counts"][stage] == len(goal), "output_count")
    seen = {}
    stops = set(result["stops"])
    limit = plan["generation"]["spoken_limit"]
    fields = set(packet["fixture"]["outputs"]["public_columns"])
    for row, tokens in zip(rows, sequences, strict=True):
        check(type(row) is dict and set(row) == fields, "output_fields")
        key = (row["id"], row["arm"])
        check(key in goal and key not in seen, "output_identity")
        check(type(row["reply"]) is str and type(row["truncated"]) is bool, "output_types")
        check(type(tokens) is list and type(row["tokens"]) is int and 1 <= len(tokens) == row["tokens"] <= limit
              and all(type(t) is int and 0 <= t < result["vocabulary"] for t in tokens), "token_ownership")
        ended = tokens[-1] in stops
        check(not set(tokens[:-1]) & stops and row["end"] == ("eos" if ended else "limit")
              and row["truncated"] != ended and (ended or len(tokens) == limit), "stop")
        check((row["verb"] is None if row["arm"] == "A" else row["verb"] in wire.MOVES), "private_action")
        seen[key] = row
    check(set(seen) == goal and all(seen[i, "B"]["verb"] == seen[i, "C"]["verb"] for i in ids), "tied_action")
    if stage == "dev":
        mechanical = train.development(fixture_frames(inputs), rows, payload["gates"], plan)
        check(wire.raw(mechanical) == wire.raw(result["development"]), "recomputed_gate")
    return rows


def gate_from_summary(record, plan):
    check(type(record) is dict and set(record) == {"counts", "passed"}, "gate_record")
    thresholds = plan["development"]["mechanical_gate_before_held"]
    check(set(record["counts"]) == set(thresholds) and type(record["passed"]) is bool, "gate_fields")
    for name, count in record["counts"].items():
        maximum = int(name.rsplit("_", 1)[1])
        check(type(count) is int and 0 <= count <= maximum, "gate_count")
    passed = all(record["counts"][k] >= v for k, v in thresholds.items())
    check(passed == record["passed"], "gate_mismatch")
    return passed


def verify_progress(packet, result, deadline, source_sha256):
    check(result["packet"] == wire.pin(packet) and result["job"] == packet["job"] and
          result["lock"] == packet["lock"] and result["recipients"] == packet["recipients"], "return_binding")
    check(result["source_sha256"] == source_sha256, "remote_source")
    plan = packet["plan"]
    limit = plan["resources"]
    check(result["wire_pin"] == wire.pin(packet["wire"]) and result["verbs"] == packet["wire"]["ids"],
          "token_digest")
    check(result["revision"] == plan["revision"] and result["transformers"] == plan["transformers"], "snapshot")
    check("T4" in result["device"] and result["initial_free"] >= limit["free_gib_min"] * 2**30 and
          0 < result["peak_bytes"] <= limit["reserved_gib_max"] * 2**30, "device_receipt")
    check(deadline - limit["seconds_max"] <= result["started"] < result["finished"] <= deadline, "run_time")
    check(type(result["vocabulary"]) is int and result["vocabulary"] > max(result["verbs"])
          and result["stops"] and all(type(t) is int and 0 <= t < result["vocabulary"] for t in result["stops"])
          and not set(result["stops"]) & set(result["verbs"]), "vocabulary")
    prompt = result["pilot"]
    times = prompt["first_spoken_ms"]
    check(all(times[k]["n"] == limit["timing_samples"] and 0 < times[k]["median"] <= times[k]["p95"]
              <= times[k]["max"] and math.isfinite(times[k]["max"]) for k in ("A", "C")), "pilot_samples")
    check(prompt["extra_p95_ms"] == times["C"]["p95"] - times["A"]["p95"]
          and prompt["extra_p95_ms"] <= 100, "latency")
    for key in ("A", "C"):
        fit = result["fit"][key]
        check(fit["steps"] == plan["training"]["steps_per_fit"] and
              len(fit["losses"]) == plan["training"]["epochs"] and review.DIGEST.fullmatch(fit["weights"])
              and all(math.isfinite(x) for epoch in fit["losses"] for x in epoch), "fit")
        for parity in (fit["cache"], prompt["parity"][key]):
            check(parity["greedy_exact"] is True and 1 <= parity["tokens"] <= 4
                  and math.isfinite(parity["max_logit_drift"]), "parity")
    check("weights" in result["sealed"], "missing_weights")
    for value in result["sealed"].values():
        envelope(value)
    passed = gate_from_summary(result["development"], plan)
    check(result["counts"]["dev"] == plan["development"]["n"] * len(arm_names(plan, "dev")), "dev_count")
    if not passed:
        check(result["ok"] is False and result.get("reason") == "development_gate"
              and set(result["sealed"]) == {"weights", "dev"} and set(result["counts"]) == {"dev"}, "held_leak")
        return False
    check(result["ok"] is True and result["stage"] == "sealed" and
          set(result["sealed"]) == {"weights", "dev", "held"} and set(result["counts"]) == {"dev", "held"}
          and result["counts"]["held"] == plan["held"]["n_per_arm"] * len(arm_names(plan, "held"))
          and sum(result["counts"].values()) == limit["generations_max"], "held_count")
    return True
