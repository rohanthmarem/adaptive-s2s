import hashlib
import json
import math
import re
from pathlib import Path

from scripts import reasoning_softprefix_lock as p97


require = p97.require
BIND = p97.RECORDS / "prefix_reply_bind.json"
WEIGHT = p97.ROOT / "job/g960.pt"
CORRECTIONS = {
    "prepare": "35f6b7efa9e3be3b72c976220fed9efec3d4f42b94ced36654d7385cdc109669",
    "recovery": "4f8ff9af8a9a41f90cc3a8131897fd33b9cd6aa94711a5f0b310db40d67eb48d",
}
PREPARATION = (
    "scripts/reasoning_softprefix_prepare.py",
    "tests/test_reasoning_softprefix_prepare.py",
    "scripts/v6_gated_timing.py",
    "scripts/v6_gated_lineage.py",
    "scripts/reasoning_softprefix_recovery.py",
    "tests/test_reasoning_softprefix_recovery.py",
)
GATES = {
    "free_gain", "actor_test", "ranked", "leave_one_out", "ablation",
    "change_at_fixed_clocks", "command_minimum", "command_vs_text",
}


def _read(path, expected=None):
    sha = p97.committed(path, expected)
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == sha, "Receipt changed during verification")
    return sha, json.loads(raw)


def validate_chain(cfg, sources, entries, preparation):
    require(len(entries) == len(p97.CHAIN) - 1, "Incomplete P97 chain")
    hashes = {"sources": sources}
    stages = {}
    prior = sources
    for stage, (digest, row) in zip(p97.CHAIN[1:], entries, strict=True):
        require(
            set(row) == {"stage", "plan", "sources", "prior", "utc", "result"}
            and row["stage"] == stage and row["prior"] == prior and row["sources"] == sources
            and row["plan"] == p97.PLAN_SHA and row["utc"]
            and isinstance(row["result"], dict) and row["result"],
            "Missing, replaced or reordered P97 stage",
        )
        hashes[stage] = prior = digest
        stages[stage] = row["result"]
    inputs, preview = stages["inputs"], stages["preview"]
    require(
        stages["owner"]["rows_sha"] == cfg["sources"]["cohort_sha256"]
        and inputs["correction"] == CORRECTIONS["prepare"]
        and inputs["recovery"] == CORRECTIONS["recovery"] and inputs["preparation"] == preparation
        and preview["inputs"] == hashes["inputs"] and preview["sources"] == sources
        and preview["study"] == "softprefix"
        and all(inputs["files"][k] == v for k, v in stages["audit"]["files"].items())
        and all(preview["files"][k] == v["sha"] for k, v in inputs["files"].items()),
        "Mismatched P97 capture or preview",
    )
    prediction, verified, result = (stages[k] for k in ("predictions", "verified", "result"))
    arms = set(cfg["evaluation"]["predictions"])
    fits = set(cfg["fit"]["arms"])
    checks = verified["independent_checks"]
    groups = (prediction["conditions"], prediction["fits"], result["expressive"], result["contrasts"],
              result["synthetic_rule_control"], result["results"])
    require(
        verified["owner_verified"] == hashes["predictions"]
        and prediction["preflight"]["padding_and_words_equal"] is True
        and prediction["preflight"]["greedy_replay_equal"] is True
        and set(prediction["fits"]) == fits
        and set(checks) == set(prediction["replay"]) == set(prediction["conditions"]) == arms
        and set(result["results"]) == arms and set(result["contrasts"]) == arms - {"g960"}
        and set(result["expressive"]) == arms - {"g960", "fixed_swap"}
        and set(result["synthetic_rule_control"]) == fits | {"text"}
        and all(isinstance(row, dict) and row for group in groups for row in group.values())
        and all(row["primary"]["pairs"] == 71 and row["primary"]["actors"] == 18
                for row in result["results"].values())
        and all(row["free"]["pairs"] == 44 for row in result["expressive"].values())
        and all(row["clips"] == 110 for row in result["synthetic_rule_control"].values())
        and set(result["whole_exchange"]) == {"free", "both"}
        and 0 <= result["no_content_normalized_changes"] <= 110
        and result["scope"] == cfg["scope"],
        "Incomplete P97 verification, replay or result",
    )
    for arm, check in checks.items():
        rows = 142 if arm == "fixed_swap" else 110
        count = rows * (3 if arm in fits | {"text"} else 1)
        error = check["score_max_abs"]
        require(
            math.isfinite(error) and 0 <= error <= cfg["evaluation"]["parity"]["score_max_abs"]
            and error == prediction["replay"][arm]["score_max_abs"]
            and check["decisions"] == rows * 10 and check["generations"] == count
            and count <= check["generated_tokens"] <= rows * 40 + (count - rows) * 8,
            "Failed P97 replay",
        )
    gate = result["gate"]
    require(
        gate["promotion"] is False and set(gate["conditions"]) == GATES
        and all(type(v) is bool for v in gate["conditions"].values())
        and gate["all_pass"] is all(gate["conditions"].values()),
        "Malformed scientific result",
    )
    fit = prediction["fits"]["g960"]
    sha = fit["checkpoint"]
    require(
        re.fullmatch("[0-9a-f]{64}", sha) and sha == prediction["outputs"]["g960.pt"]
        and fit["steps"] == cfg["fit"]["steps"] and fit["swaps"] == 0
        and re.fullmatch("[0-9a-f]{32}", prediction["job"]),
        "Wrong P97 checkpoint",
    )
    return {
        "chain": list(map(list, hashes.items())), "job": prediction["job"], "g960": sha,
        "scientific_gate": gate["all_pass"], "promotion": False,
    }


def sources():
    from scripts.reasoning_prefix_reply_sources import PINS

    direct = {k: p97.committed(Path(k), v) for k, v in PINS.items()}
    direct["scripts/reasoning_prefix_reply_sources.py"] = p97.committed(
        Path("scripts/reasoning_prefix_reply_sources.py")
    )
    runtime = p97.literal("HEAD", "scripts/v6_attention_reply.py", "SOURCES")
    shared = (
        *runtime, "scripts/v6_reply_data.py", "scripts/v6_prosem_qwen_data.py",
        "scripts/decode_live_asr_models.py", "scripts/v6_note_alignment.py",
        "src/adaptive_s2s/speaker_stream.py", "src/adaptive_s2s/affect_runtime.py",
        "src/adaptive_s2s/tick_alignment.py", "src/inkling_duplex/qwen_audio_bridge.py",
        "src/inkling_duplex/endpoint_audio.py", "src/inkling_duplex/phrases.py",
        "experiments/encoder_v6/spoken_runtime.json", "experiments/decode/live_asr/assets.json",
    )
    return direct | {k: p97.committed(Path(k)) for k in shared}


def identity():
    cfg = p97.plan()
    p97.references()
    source = p97.sources()
    entries = [_read(p97.record(stage)) for stage in p97.CHAIN[1:]]
    preparation = {k: p97.committed(Path(k)) for k in PREPARATION}
    proof = validate_chain(cfg, source, entries, preparation)
    anchors = {"plan": p97.PLAN_SHA, **dict(proof["chain"])}
    for name, digest in CORRECTIONS.items():
        path = p97.RECORDS / f"softprefix_{name}.json"
        _, correction = _read(path, digest)
        require(all(anchors[k] == v for k, v in correction["prior"].items()),
                "Changed pre-correction P97 chain")
        for filename, sha in correction.get("previous", {}).items():
            p97.committed(Path(filename), sha)
    p97.require_local(WEIGHT)
    require(WEIGHT.is_file() and 0 < WEIGHT.stat().st_size <= 4 * 1024**2
            and p97.digest(WEIGHT) == proof["g960"], "Missing or stale P97 G960 weights")
    return proof | {"study": "P103", "plan": p97.PLAN_SHA, "corrections": CORRECTIONS,
                    "files": sources(), "research_only": True}


def bind(result_sha256):
    from scripts import reasoning_softprefix as runner

    require(not BIND.exists(), "P103 is already bound")
    p97.committed(p97.record("result"), result_sha256)
    record = identity()
    checked = runner.operator_check(dict(record["chain"])["predictions"])
    require(checked == p97.read("verified"), "Owner replay verification changed")
    from inkling_duplex.reasoning_softprefix import load_prefix

    load_prefix(WEIGHT, record["g960"])
    require(record == identity() and dict(record["chain"])["result"] == result_sha256,
            "Changed authorization inputs")
    p97.write(BIND, record)
    return p97.digest(BIND)


def authorized():
    require(BIND.is_file(), "P103 requires committed owner authorization")
    sha, saved = _read(BIND)
    require(p97.encoded(saved) == p97.encoded(identity()), "Stale P103 authorization")
    return sha, saved
