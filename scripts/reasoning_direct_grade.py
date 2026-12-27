from __future__ import annotations

from collections import Counter
from datetime import datetime

from reasoning_direct_data import MANIFEST, clips
from reasoning_direct_metrics import (
    GRADES, HEARING, PREFIX, canonical, distribution, hearing, summary, target,
)
from reasoning_direct_store import (
    committed, digest, file_hash, implementation, parse, rank, read, require, save,
)


def labels(study, phase, selected):
    committed(study.public(phase + "_predictions"))
    study.report(phase + "_predictions")
    escrow = study.root / "escrow" / MANIFEST
    require(file_hash(escrow) == study.report("questions")["aggregate"]["manifest_sha256"], "Source drift")
    allowed = {r["id"] for r in selected}
    result = {}
    with escrow.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = parse(line)
            clip = rank("clip", row["audio_path"])
            if clip not in allowed:
                continue
            answer = row["gold_answer"]
            require(type(answer) in (str, int, float) and str(answer).strip() and clip not in result,
                    "Invalid reference answer")
            result[clip] = {"question": row["question"], "gold": str(answer)}
    require(allowed == set(result), "Incomplete answer join")
    return result


def task_key(clip, prefix, text):
    return rank("partial_grade" if prefix else "full_grade", digest([clip, text]))[:16]


def question_key(clip):
    return rank("review_question", clip)[:16]


def make_packet(references, outputs, transcripts, phase):
    prompt = {question_key(clip): ref for clip, ref in references.items()}
    require(len(prompt) == len(references), "Review question ID collision")
    packet = {"questions": prompt, "answers": {}, "prefix": {}, "hearing": {}}
    for row in outputs:
        clip = row["clip"]
        require(clip in references, "Unexpected prediction")
        if row["status"] != "ok":
            continue
        reply = row["result"]["text"]
        prefix = row["view"] == "prefix"
        task = task_key(clip, prefix, reply)
        if prefix:
            value = {"heard": transcripts[clip, "prefix"], "reply": reply}
            pool = packet["prefix"]
        else:
            value = {"question": question_key(clip), "reply": reply}
            pool = packet["answers"]
        require(pool.setdefault(task, value) == value, "Answer ID collision")
    if phase == "dev":
        for clip, ref in references.items():
            packet["hearing"][question_key(clip)] = {
                "script": ref["question"], "heard": transcripts[clip, "raw"], "wav": clip + ".wav",
            }
    return packet


def ratings_template(packet):
    return {
        "packet_sha256": digest(packet), "ambiguous_questions": [],
        "answers": dict.fromkeys(packet["answers"], ""),
        "prefix": dict.fromkeys(packet["prefix"], ""),
        "hearing": {key: {"errors": [], "recording": ""} for key in packet["hearing"]},
    }


def validate(packet, ratings):
    require(set(ratings) == set(ratings_template(packet)) and ratings["packet_sha256"] == digest(packet),
            "Stale or unexpected grading fields")
    for name, possible in (("answers", GRADES), ("prefix", PREFIX)):
        require(set(ratings[name]) == set(packet[name]) and set(ratings[name].values()) <= possible,
                "Unreviewed or invalid answer")
    ambiguous = ratings["ambiguous_questions"]
    require(isinstance(ambiguous, list) and len(set(ambiguous)) == len(ambiguous)
            and set(ambiguous) <= set(packet["questions"]), "Unknown ambiguous question")
    require(set(ratings["hearing"]) == set(packet["hearing"]), "Incomplete script hearing check")
    for row in ratings["hearing"].values():
        require(set(row) == {"errors", "recording"} and row["recording"] in ("match", "mismatch", "unchecked"),
                "Unexpected hearing verdict")
        errors = row["errors"]
        require(isinstance(errors, list) and errors and len(set(errors)) == len(errors)
                and set(errors) <= HEARING and (len(errors) == 1 or not {"none", "unresolved"}.intersection(errors)),
                "Unexpected hearing discrepancy labels")


def review(study, phase):
    selected = clips(study, phase)
    refs = labels(study, phase, selected)
    predictions = study.load(phase + "_predictions")
    raw = study.load(phase + "_asr", ("audio",))
    texts = {(r["clip"], r["view"]): r["text"] for r in raw}
    packet = make_packet(refs, predictions, texts, phase)
    save(study.local(phase + "_grading_template"), ratings_template(packet))
    counts = {k: len(v) for k, v in packet.items()}
    study.seal(phase + "_review", packet, counts | {"code": implementation("grade", "metrics")},
               (phase + "_predictions", phase + "_asr"))
    print(counts)


def grades(study, phase):
    study.admit(phase)
    packet = study.load(phase + "_review", (phase + "_predictions", phase + "_asr"))
    ratings = read(study.local(phase + "_labels"))
    validate(packet, ratings)
    study.seal(phase + "_grades", ratings, {
        "full": len(ratings["answers"]), "prefix": len(ratings["prefix"]),
        "ambiguous_questions": len(ratings["ambiguous_questions"]), "code": implementation("grade", "metrics"),
    }, (phase + "_review",))


def attach(outputs, selected, packet, ratings, sufficiency):
    validate(packet, ratings)
    lookup = {r["id"]: r for r in selected}
    joined = []
    for row in outputs:
        clip = row["clip"]
        prefix = row["view"] == "prefix"
        grade = row["status"]
        exact = False
        if grade == "ok":
            reply = row["result"]["text"]
            section = "prefix" if prefix else "answers"
            grade = ratings[section][task_key(clip, prefix, reply)]
            if not prefix:
                gold = packet["questions"][question_key(clip)]["gold"]
                exact = bool(canonical(gold)) and canonical(gold) == canonical(reply)
        info = lookup[clip]
        joined.append(row | {
            "family": info["family"], "reader": info["reader"],
            "sufficiency": sufficiency[rank("prefix", clip)[:12]] if prefix else None,
            "grade": grade, "exact": exact,
        })
    return joined


def resource_summary(study, phase):
    identity = study.report(phase + "_predictions")["aggregate"]["context"]
    receipts = {file_hash(study.public(phase + suffix)) for suffix in ("_asr", "_plan")}
    cpu = {}
    with (study.root / "guard.jsonl").open() as stream:
        for line in stream:
            record = parse(line)
            if record.get("receipt_sha256") in receipts and record["ok"] and record["phase"] == phase:
                cpu.setdefault(record["stage"], record)
    require(set(cpu) == {"asr", "parity"}, "Missing guarded recognition or parity receipt")
    rows = []
    with (study.root / "native_runs.jsonl").open() as stream:
        for line in stream:
            run = parse(line)
            if run["context"] == identity:
                rows.append(run)
    require(rows and rows[-1]["ok"], "Missing complete native execution log")
    require(all(r["phase"] == phase for r in rows), "Mismatched native log")
    return {
        "segments": len(rows), "failed_or_partial_segments": sum(not r["ok"] for r in rows),
        "elapsed_s": sum((datetime.fromisoformat(r["end"]) - datetime.fromisoformat(r["start"])).total_seconds()
                         for r in rows),
        "peak_mib": max(r["max_mib"] for r in rows), "max_pressure": max(r["max_pressure"] for r in rows),
        "max_swap_growth_mib": max(r["max_swap_growth_mib"] for r in rows),
        "swapouts": sum(r["swapouts"] for r in rows),
        "startup_s": distribution(v for r in rows for v in r["startup_s"]),
        "cpu": cpu,
    }


def score(study, phase):
    committed(study.public(phase + "_grades"))
    selected = clips(study, phase)
    outputs = study.load(phase + "_predictions")
    packet = study.load(phase + "_review", (phase + "_predictions", phase + "_asr"))
    ratings = study.load(phase + "_grades", (phase + "_review",))
    checks = implementation("grade", "metrics")
    require(study.report(phase + "_grades")["aggregate"]["code"] == checks
            and study.report(phase + "_review")["aggregate"]["code"] == checks, "Scoring logic drift")
    sufficiency = study.load("dev_prefix")["labels"] if phase == "dev" else {}
    joined = attach(outputs, selected, packet, ratings, sufficiency)
    report = summary(joined, phase)
    report["ambiguous_references"] = len(ratings["ambiguous_questions"])
    report["reference_rows"] = len(packet["questions"])
    report["runtime"] = resource_summary(study, phase)
    report["asr_s"] = distribution(r["asr_s"] for r in study.load(phase + "_asr") if r["view"] == "raw")
    report["input_failures"] = Counter(r["status"] for r in outputs if r["status"] != "ok")
    parents = [phase + "_predictions", phase + "_grades"]
    if phase == "dev":
        report["hearing"] = hearing(packet["hearing"], ratings["hearing"])
    else:
        parents.append("dev_results")
        development = study.report("dev_results")["aggregate"]
        report["target"] = target(report["raw"]["paired"]["native_minus_blocked"], development["prefix"])
    study.seal(phase + "_results", joined, report, parents)
    print({key: arm["correct"] for key, arm in report["raw"]["arms"].items()})
