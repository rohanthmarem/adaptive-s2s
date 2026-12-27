import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path("experiments/policy/replay")
TEMP = Path("out/policy/replay")
SOURCE = Path("experiments/encoder_v6")
RAW = Path("out/encoder_v6/spoken")
PUBLIC = Path("experiments/policy/spoken")
DESIGN = ROOT / "protocol.json"
REFERENCE = TEMP / "public.json"
MASK = TEMP / "masked.json"
RECEIPT = ROOT / "receipts.json"
GRADES = ROOT / "grades.json"


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def checked(path, expected):
    if file_hash(path) != expected:
        raise ValueError(f"Changed input {path}")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def freeze(path, item):
    body = json.dumps(item, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)
    payload = (body + "\n").encode("utf-8")
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"Changed output {path}")
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("xb") as handle:
        handle.write(payload)


def inputs():
    for name, value in read(DESIGN)["sha256"].items():
        checked(SOURCE / name, value)
    cohort = read(SOURCE / "spoken_panel.json")
    for name, value in cohort["inputs"].items():
        checked(Path(name), value)
    return cohort, read(SOURCE / "spoken_plan.json")


def official():
    cohort, plan = inputs()
    path = PUBLIC / "data/usa-00000-of-00001.parquet"
    expected = read(PUBLIC / "protocol.json")["files"][path.name]["sha256"]
    checked(path, expected)
    import pyarrow.parquet as pq

    with pq.ParquetFile(path, pre_buffer=False) as table:
        rows = table.read(columns=["prompt", "reference"], use_threads=False).to_pylist()
    if len(rows) != 553 or plan["selection"]["aliases"]:
        raise ValueError("Unexpected source or aliases")
    public = {}
    for item in cohort["questions"]:
        row = rows[item["row"]]
        identity = digest(plan["selection"]["salt"] + row["prompt"])
        if identity != item["question"] or identity in public or not row["reference"]:
            raise ValueError("Unpaired reference")
        public[identity] = row
    freeze(REFERENCE, {"sha256": expected, "questions": public})
    print("official", len(public), file_hash(REFERENCE))


def identity(question, answer):
    return digest(json.dumps([question, answer], ensure_ascii=False, separators=(",", ":")))


def played(record):
    phrases = record.get("result", {}).get("played", [])
    if not isinstance(phrases, list):
        raise ValueError("Expected recorded phrases")
    return " ".join(phrases).strip()


def recordings(cohort, plan):
    scope = read(DESIGN)["scope"]
    questions = {q["row"]: q["question"] for q in cohort["questions"]}
    expected = {f"{q}/{region}" for q in questions for region in plan["regions"]}
    rows = cohort["recordings"]
    if (
        len(questions) != scope["questions"]
        or len(set(questions.values())) != len(questions)
        or len(plan["regions"]) != scope["regions"]
        or len(plan["arms"]) != scope["arms"]
        or len(rows) != len(expected)
        or {row["key"] for row in rows} != expected
    ):
        raise ValueError("Unbalanced recording cohort")
    for row in rows:
        if sorted(row["arms"]) != sorted(plan["arms"]):
            raise ValueError("Unpaired replay arms")
        yield row, questions[int(row["key"].split("/")[0])]


def verify_trials(cohort, plan):
    from scripts import v6_spoken_ledger as ledger

    predictions = read(SOURCE / "spoken_predictions.json")
    audio = read(SOURCE / "spoken_audio.json")
    jobs = ledger.jobs(cohort["recordings"])
    replay = RAW / "replays"
    if (
        predictions != ledger.seal(replay, jobs, file_hash(SOURCE / "spoken_runtime.json"))
        or audio["trials"] != file_hash(SOURCE / "spoken_predictions.json")
        or audio["asr"] != "base.en"
        or len(jobs) != len(audio["files"])
        or len(jobs) != read(DESIGN)["scope"]["trials"]
    ):
        raise ValueError("Broken replay chain")
    prior = {}
    for row, _ in recordings(cohort, plan):
        checked(RAW / "inputs" / (row["key"].replace("/", "_") + ".wav"), row["sha256"])
    for job, checksum in zip(jobs, audio["files"], strict=True):
        index = job["ordinal"]
        heard = RAW / f"retranscribed/{index:04d}.json"
        checked(heard, checksum)
        record = read(ledger.Files(replay, job).record)
        out = record["files"].get("trace.wav") if "result" in record else None
        item = read(heard)
        if (
            set(item) != {"pcm", "job", "text"}
            or item["job"] != index
            or item["pcm"] != out
            or not isinstance(item["text"], str)
            or (not out and item["text"])
            or prior.setdefault(out, item["text"]) != item["text"]
        ):
            raise ValueError("Misaligned retranscription")
    return jobs


def anonymize(pairs, public):
    view = {}
    counts = Counter()
    for question, answer in pairs:
        row = public[question]
        code = identity(question, answer)
        entry = [row["prompt"], row["reference"], answer]
        if view.setdefault(code, entry) != entry:
            raise ValueError("Duplicate identity")
        counts[code] += 1
    return dict(sorted(view.items())), Counter(counts.values())


def inventory():
    cohort, plan = inputs()
    runtime = read(SOURCE / "spoken_runtime.json")
    for path in ("v6_spoken_ledger", "policy_spoken_score", "v6_spoken_score"):
        script = Path(f"scripts/{path}.py")
        checked(script, runtime["files"][str(script)])
    jobs = verify_trials(cohort, plan)
    refs = read(REFERENCE)
    public = refs["questions"]
    questions = {row["key"]: q for row, q in recordings(cohort, plan)}
    if refs["sha256"] != read(PUBLIC / "protocol.json")["files"]["usa-00000-of-00001.parquet"]["sha256"]:
        raise ValueError("Unexpected reference source")
    if set(questions.values()) != set(public) or any(
        digest(plan["selection"]["salt"] + item["prompt"]) != question
        for question, item in public.items()
    ):
        raise ValueError("Changed public question")
    pairs = (
        (questions[job["key"]], played(read(RAW / f"replays/{job['ordinal']:04d}/record.json")))
        for job in jobs
    )
    view, histogram = anonymize(pairs, public)
    freeze(MASK, view)
    receipt = {
        "protocol": file_hash(DESIGN),
        "script": file_hash(Path(__file__)),
        "metadata": file_hash(REFERENCE),
        "masked": file_hash(MASK),
        "trials": len(jobs),
        "unique": len(view),
        "multiplicity": {str(k): v for k, v in histogram.items()},
        "records_sha256": file_hash(SOURCE / "spoken_predictions.json"),
        "readbacks_sha256": file_hash(SOURCE / "spoken_audio.json"),
    }
    freeze(RECEIPT, receipt)
    print("replays", len(jobs), "unique", len(view), file_hash(RECEIPT))


def masked():
    receipt = read(RECEIPT)
    checked(Path(__file__), receipt["script"])
    checked(DESIGN, receipt["protocol"])
    checked(MASK, receipt["masked"])
    checked(REFERENCE, receipt["metadata"])
    view = read(MASK)
    if len(view) != receipt["unique"] or list(view) != sorted(view):
        raise ValueError("Changed grading order")
    return view


def seal_grades(view, codes):
    labels = set(read(DESIGN)["rubric"]["precedence"]) | {"w"}
    if len(codes) != len(view) or not set(codes) <= labels:
        raise ValueError("Incomplete or invalid grades")
    return {
        "receipts": file_hash(RECEIPT),
        "codes": dict(zip(view, codes, strict=True)),
        "codes_sha256": digest(codes),
    }


def grades():
    view = masked()
    data = read(GRADES)
    if data != seal_grades(view, "".join(data["codes"].values())):
        raise ValueError("Changed grades or receipts")
    return data["codes"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["public", "mask", "view", "seal", "verify"])
    parser.add_argument("--first", type=int, default=1)
    parser.add_argument("--count", type=int, default=20)
    opts = parser.parse_args()
    if opts.stage == "public":
        official()
    elif opts.stage == "mask":
        inventory()
    elif opts.stage == "view":
        for i, item in enumerate(masked().values(), 1):
            if opts.first <= i < opts.first + opts.count:
                print(i, json.dumps(item, ensure_ascii=False))
    else:
        if opts.stage == "seal":
            codes = "".join((TEMP / "codes.txt").read_text().split())
            freeze(GRADES, seal_grades(masked(), codes))
        else:
            inventory()
        print("grades", len(grades()), file_hash(GRADES))


if __name__ == "__main__":
    main()
