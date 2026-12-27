import argparse
import json
from datetime import UTC, datetime

from reasoning_note_archive import OUT, RECORD, encode, require, sha, write
from reasoning_note_replay import LOCK, codes, committed, run, verify

PLAN = RECORD / "note_audit_plan.json"
SEALED = RECORD / "note_asr_predictions.json"
MODULES = ("asr", "context", "integration", "overlap", "parity", "transfer")
RESULT = RECORD / "note_audit_results.json"


def sealed():
    proof = committed(SEALED)
    require(proof["plan"] == sha(PLAN), "Audit protocol differs")
    require(proof["held_lock"] == sha(LOCK), "Held selection changed")
    require(proof["scripts"] == codes(MODULES), "Audit modules changed")
    require(proof["demo"] == verify("demo"), "ASR outputs differ")
    return proof


def execute(stage):
    committed(PLAN)
    if stage == "seal":
        verify("test")
        run("demo")
        value = {
            "plan": sha(PLAN),
            "held_lock": sha(LOCK),
            "scripts": codes(MODULES),
            "demo": verify("demo"),
        }
        write(SEALED, encode(value))
        print(sha(SEALED), flush=True)
        return
    sealed()
    if stage == "alignment":
        from reasoning_note_asr import audit

        verify("train")
        value = audit()
        write(OUT / "alignment.json", encode(value))
        print(value["counts"], value["clocks"]["500"], flush=True)
    elif stage == "duplicates":
        from reasoning_note_overlap import audit

        value = audit()
        write(OUT / "duplicates.json", encode(value))
        print(value, flush=True)
    elif stage == "parity":
        from reasoning_note_integration import audit

        verify("test")
        value = audit()
        write(OUT / "integration.json", encode(value))
        print(value, flush=True)
    else:
        report = {
            "created": datetime.now(UTC).isoformat(timespec="seconds"),
            "plan": sha(PLAN),
            "seal": sha(SEALED),
            "resources": [
                entry for entry in map(json.loads, (OUT / "runs.jsonl").read_text().splitlines())
                if "transfer" in entry["args"]
            ],
        }
        for name in ("integration", "duplicates", "alignment"):
            report[name] = json.loads((OUT / f"{name}.json").read_bytes())
        require(report["integration"]["test"]["selected"]>0,"No held blocks checked")
        require(report["alignment"]["asr_rows"] > 0, "No ASR input")
        require(report["duplicates"]["held_questions"] == 243, "Changed denominator")
        if RESULT.exists():
            previous = json.loads(RESULT.read_bytes())
            for key in ("plan","seal","integration","duplicates","alignment"):
                require(previous[key]==report[key], "Reproduction mismatch")
        else:
            write(RESULT, encode(report))
        print(sha(RESULT), flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("seal","alignment","duplicates","parity","export"))
    execute(parser.parse_args().stage)
