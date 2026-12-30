from __future__ import annotations

from pathlib import Path

from scripts import decode_d57 as prior
from scripts.decode_d55 import encoded, require, sha
from scripts.decode_d55.audit import chronology
from scripts.decode_d55.score import distribution
from scripts.decode_d56 import contract as baseline
from scripts.decode_d56.contract import ROOT, committed, raw, read
from scripts.decode_d57.audit import costs
from scripts.decode_d57.guard import read_stage
from scripts.decode_d57.replay import replay as replay_primary
from scripts.decode_d57.score import LANES, compare
from scripts.reasoning_audio_repair.common import write_once

from . import CAP, TARGET_NS, aggregate, project

PLAN = Path("experiments/decode/d60/plan.json")
PROTOCOL = PLAN.with_name("protocol.json")
RESULT = PLAN.with_name("result.json")
FIXTURES = PLAN.with_name("fixtures.json")
FROZEN = "6c280f51eed03ff588f82b566bd7062190dd776d18b77ead31f7f616031c693d"


def protocol():
    require(sha(raw(PROTOCOL)) == FROZEN, "D60 protocol")
    return read(PROTOCOL)


def registration():
    require(Path.cwd() == ROOT and RESULT.absolute().resolve() == ROOT / RESULT, "workspace")
    plan_sha = sha(committed(PLAN))
    plan, spec = read(PLAN), protocol()
    require(plan["protocol_sha256"] == FROZEN and plan["study"] == spec["study"] == "D60"
            and spec["policy"]["cap_ids_including_first"] == CAP
            and spec["decision"]["target_strictly_below_ns"] == TARGET_NS
            and spec["primary"]["order"] == list(map(list, prior.ORDER)), "registration")
    files = {str(PROTOCOL), str(FIXTURES)}
    for pattern in ("scripts/decode_d60/*.py", "tests/test_decode_d60*.py"):
        files.update(map(str, Path().glob(pattern)))
    require(set(plan["sources"]) == files, "D60 source coverage")
    for path, expected in (plan["sources"] | spec["prior"]).items():
        require(sha(raw(Path(path))) == expected, "changed " + path)
    sources = read(prior.PLAN)["sources"]
    for path in plan["replay_dependencies"]:
        require(sha(raw(Path(path))) == sources[path], "changed D57 dependency " + path)
    return plan_sha


def reference_row(row, evidence):
    ns = row["ns"]
    steps = evidence["voice"]["graph"]["steps_ns"]
    require(len(steps) == 69 and row["offer_after"] == 34, "D56 native shape")
    actual, ready, decision = ns["end_to_ready"], ns["request_to_ready"], ns["request_to_decision"]
    offset = actual - ready
    first, issue = ns["request_to_first_id"], ns["first_issued"]
    chronology(0, offset)
    chronology(0, *(stamp for pair in steps for stamp in pair), decision, ready)
    chronology(steps[33][1], issue, steps[34][0])
    require(steps[0][1] == first and offset + decision == ns["end_to_decision"], "D56 origin")
    floor = project(0, decision, issue, ns["request_to_private_pcm"], ready, steps[CAP - 1][1])
    return dict(actual=actual, decision=offset + decision, instant_input=ready,
                instant_input_and_first_ID=ready - first, full_28_ID_credit_floor=offset + floor)


def reference(data, spec):
    rows, evidence = data["summary"]["warm"], data["evidence"]
    require(data["study"] == "D56" and data["matched"] is True and data["order"] == spec["order"]
            and len(rows) == 8 and len(evidence) == 9, "D56 baseline")
    result = dict(recordings=1, pooled=False, eligibility_assessed=False, decision_input=False)
    for column, variant in enumerate(("control", "tiles")):
        values = []
        for pair in spec["warm_pairs"]:
            index = pair[column]
            row, trace = rows[index - 1], evidence[index]
            require(row["index"] == trace["index"] == index
                    and row["variant"] == trace["variant"] == variant, "D56 order")
            values.append(reference_row(row, trace))
        require([v["actual"] for v in values] == data["summary"]["actual"][variant + "_ns"], "D56 pairs")
        result[variant] = {name: distribution([v[name] for v in values]) for name in spec["fields"]}
    return result


def screen(primary_receipt, primary_events, *, cap=CAP):
    spec = protocol()
    settings = spec["primary"]
    root = ROOT / settings["directory"]
    require(type(cap) is int and cap == CAP and primary_events == root, "D57 primary only")
    require(sha(encoded(primary_receipt) + b"\n") == settings["receipt_sha256"], "unverified receipt")
    require(root.resolve(strict=True) == root and not (root / "unfinished.json").exists(), "incomplete primary")
    data = primary_receipt["data"]
    require(data["head"] == settings["journal_sha256"], "unverified journal")
    for index in range(2 * len(prior.ORDER)):
        path = root / f"event-{index:02}.json"
        require(path.resolve(strict=True) == path and path.is_file() and 0 < path.stat().st_size <= 4 << 20,
                "event envelope")
    rows = replay_primary(data, "primary", root, spec["prior"][str(prior.PLAN)])
    observed = compare(rows, "primary")
    frozen = read(prior.RESULT)["primary"]
    metadata = {"costs", "receipt_sha256", "guard_sha256", "journal_sha256"}
    require(encoded(observed) == encoded({k: v for k, v in frozen.items() if k not in metadata})
            and observed["exact_pairs"] == settings["pairs"]
            and observed["matched_accepted"] == settings["accepted_pairs"]
            and observed["matched_declines"] == settings["declined_pairs"], "primary drift")
    report = aggregate(rows)
    require(report["groups"]["cold"]["accepted"] == 2 and report["groups"]["warm"]["accepted"] == 0,
            "accepted pair changed")
    deadlines = {}
    for arm, values in observed["arms"].items():
        lanes = values["lanes"]
        require(dict(samples=values["samples"], deadlines=lanes["asr"]["deadlines"],
                     partials=values["partial_calls"], stops=values["stop_calls"]) == settings["per_arm"],
                "D57 denominators")
        deadlines[arm] = {k: {f: lanes[k][f] for f in ("deadlines", "misses", "excess_ns", "max_excess_ns")}
                          for k in LANES}
    return report | dict(observed_deadlines=deadlines, pairs=observed["exact_pairs"],
                         matched_accepted=observed["matched_accepted"], matched_declines=observed["matched_declines"])


def replay():
    plan_sha = registration()
    spec = protocol()
    frozen = read(prior.RESULT)
    root = prior.OUTPUT / "primary"
    expected = spec["primary"]
    proof_path = root / "guard.json"
    require(sha(raw(proof_path)) == expected["guard_sha256"] and all(
        frozen["primary"][name] == expected[name] for name in ("guard_sha256", "receipt_sha256", "journal_sha256")),
        "D57 authority")
    receipt, proof = read_stage("primary", spec["prior"][str(prior.PLAN)], read(proof_path)["previous"])
    require(proof["receipt"] == expected["receipt_sha256"]
            and encoded(costs(receipt, proof)) == encoded(frozen["primary"]["costs"]), "primary guard")
    primary = screen(receipt, root)
    historical = reference(read(baseline.RESULT), spec["reference"])
    require(registration() == plan_sha and sha(raw(proof_path)) == expected["guard_sha256"], "authority changed")
    attribution = {k: frozen[k] for k in ("attribution", "license", "source", "exposure", "tail_origin", "first_audio")}
    return dict(study="D60", protocol_sha256=FROZEN, plan_sha256=plan_sha, dry=True, development=True,
                exposed=True, playback=False, promotion=False, measured_speedup=False, qualified=False,
                provisional_cue_verified=False, prompt_ids_verified=False, kv_continuation_verified=False,
                assumptions=spec["policy"]["optimistic_only"], target_strictly_below_ns=TARGET_NS, cap_ids=CAP,
                primary=primary, reference_ns=historical, **attribution)


def publish(result, path, verify):
    payload = encoded(result) + b"\n"
    if not verify and not path.exists():
        write_once(path, payload)
    require(raw(path) == payload, "aggregate mismatch")
    return sha(payload)
