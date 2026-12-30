from __future__ import annotations

from pathlib import Path

from scripts.decode_d56.contract import GUARD, ROOT, committed, protocol as d56_protocol, raw, read, save
from scripts.decode_d58 import contract as prior
from scripts.decode_d58.score import ARMS, ORDER, PAIRS
from scripts.reasoning_audio_repair.common import checkpoint, encoded, require, sha


PLAN = Path("experiments/decode/d61/plan.json")
PROTOCOL = PLAN.with_name("protocol.json")
PROTOCOL_SHA = "33459dae1273ec78e4800d7f8f4d53f1a862848a76ec487271753d8bac2787b7"
STOP = prior.PLAN.with_name("interrupted.json")
SOURCE = Path("scripts/decode_d61")
OUTPUT = ROOT / "out/decode/d61"
RESULT = OUTPUT / "analysis.json"
HANDOFF = OUTPUT / "extract/prompt.i64"
STAGES = ("synthetic", "extract", "diagnostic", "export", "verify")
INFERENCE = ("extract", "diagnostic")
ORACLE = ("native", "oracle")
ORDERS = (ORACLE, ORACLE[::-1], ORACLE[::-1], ORACLE)


def protocol():
    require(sha(raw(PROTOCOL)) == PROTOCOL_SHA, "protocol")
    return read(PROTOCOL)


def registration():
    require(Path.cwd() == ROOT and OUTPUT.resolve() == OUTPUT and RESULT.resolve() == RESULT, "workspace")
    plan, digest = read(PLAN), sha(committed(PLAN))
    spec = protocol()
    require(plan["study"] == spec["study"] == "D61" and plan["protocol_sha256"] == PROTOCOL_SHA
            and plan["retry"] == spec["attempts"]["retry"] == 0
            and plan["per_stage"] == spec["attempts"]["max_per_stage"] == 1
            and plan["owner_only"] is spec["owner_only"] is True and plan["publish"] is spec["publish"] is False
            and plan["production_changed"] is spec["production_changed"] is False
            and spec["attempts"]["order"] == list(STAGES) and spec["limits"] == plan["limits"]
            and spec["guard"]["preflight"] == list(INFERENCE)
            and spec["language"]["warm"] == list(map(list, ORDER))
            and spec["language"]["first_separate"] == list(ARMS)
            and spec["oracle"]["first_separate"] == list(ORACLE)
            and spec["oracle"]["warm"] == list(map(list, ORDERS))
            and spec["projection"]["warm_pairs"] == list(map(list, PAIRS)), "D61 registration")
    files = {str(PROTOCOL), *(str(p) for p in SOURCE.rglob("*.py"))}
    files.update(map(str, Path("tests").glob("test_decode_d61*.py")))
    require(files == plan["sources"].keys(), "D61 source coverage")
    for name, expected in (plan["sources"] | spec["prior"]).items():
        require(sha(committed(Path(name))) == expected, "D61 source pin")
    anchor = prior.protocol()["authority"]
    require(prior.registration() == spec["prior"][str(prior.PLAN)]
            and all(spec["authority"][k] == anchor[k] for k in ("d56_plan", "d56_result", "revision"))
            and spec["extract"]["file"] == d56_protocol()["input"]["file"], "D58 authority")
    return digest


def verify_stop(launch, proof, receipt, expected, previous):
    require(launch["status"] == "admitted" and proof["status"] == "stopped"
            and launch["study"] == "D58" and launch["mode"] == "screen"
            and launch["previous"] == previous and launch["plan"] == expected["plan_sha256"]
            and all(encoded(launch[k]) == encoded(proof[k]) for k in (
                "study", "mode", "plan", "previous", "grant_ns", "pid", "limit", "deadline")), "D58 grant")
    require(proof.get("return_code") != 0 and abs(proof["elapsed"] - expected["elapsed_s"]) <= 0.000001
            and proof["combined"] == expected["peak_combined_bytes"]
            and proof["swap_after"][2] == proof["swap_initial"][2] == expected["pressure"]
            and proof["after"]["out"] - proof["initial"]["out"] == expected["new_swapouts"], "D58 stop counters")
    require(receipt["study"] == "D58" and receipt["phase"] == "screen" and receipt["status"] == "stopped"
            and receipt["plan_sha256"] == proof["plan"] and receipt["admission"] == expected["admission_sha256"]
            and receipt["error"] == expected["error"] == "Rejected"
            and receipt["failure_lines"][-3:] == expected["failure_suffix"]
            and not {"capture", "experiment", "projection"}.intersection(receipt), "D58 interruption")


def interruption():
    from scripts.decode_d58.guard import preceding

    expected = read(STOP)
    previous, history = preceding("screen", expected["plan_sha256"])
    require(expected["plan_sha256"] == protocol()["prior"][str(prior.PLAN)]
            and history["synthetic"][0]["tests"] == 40 and expected["interruption"] == "asr_queue_full",
            "D58 prior")
    primitive = history["primitive"][0]["primitive"]
    require(len(primitive["cases"]) == expected["paired_fixtures"] == 14 and primitive["rolled_back"] is True,
            "D58 primitive")
    root = prior.OUTPUT / "screen"
    records = []
    for file, key in (("admission", "admission"), ("guard", "stop_guard"), ("receipt", "stop_receipt")):
        path = root / (file + ".json")
        require(sha(raw(path)) == expected[key + "_sha256"], "interruption digest")
        records.append(read(path))
    verify_stop(*records, expected, previous)
    return dict(stop_sha256=checkpoint(STOP), primitive_guard_sha256=previous,
                synthetic_guard_sha256=history["primitive"][1]["previous"], synthetic_tests=40,
                exact_primitive_cases=14, kv_rollback=True, interruption=expected["interruption"],
                guard_sha256=expected["stop_guard_sha256"], receipt_sha256=expected["stop_receipt_sha256"])
