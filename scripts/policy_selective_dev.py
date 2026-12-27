import argparse
from pathlib import Path

from scripts import policy_confidence_ledger as ledger
from scripts import policy_confidence_metrics as metrics
from scripts import policy_confidence_panel as panel
from scripts import policy_confidence_score as prior
from scripts import policy_selective_metrics as selective

ROOT = Path("experiments/policy/selective")
LOCAL = Path("out/policy/selective")
DESIGN = ROOT / "design.json"
MASK = LOCAL / "dev.json"
RECEIPT = ROOT / "receipt.json"
GRADES = ROOT / "grades.json"
CALIBRATION = ROOT / "calibration.json"
RUBRIC = Path("experiments/policy/replay/protocol.json")


def protocol():
    plan = panel.read(DESIGN)
    for path, digest in plan["sha256"].items():
        panel.checked(Path(path), digest)
    return plan


def methods():
    return ledger.lock([
        DESIGN, Path(__file__).resolve().relative_to(Path.cwd()),
        Path(selective.__file__).resolve().relative_to(Path.cwd()),
    ])


def development():
    plan = protocol()["dev"]
    clips = prior.subset("dev")
    responses = ledger.predictions("dev")
    accepted = {k for (_, k), row in responses.items() if row["status"] == "ok"}
    if (
        len(clips) != plan["questions"]
        or len(accepted) != plan["recognized"]
        or any((r["status"] == "ok") != (k in accepted) for (_, k), r in responses.items())
    ):
        raise ValueError("Unexpected development cohort")
    return clips, responses


def make_mask(clips, responses, source):
    view = {}
    for clip in clips:
        record = source[clip["row"]]
        for arm in ("literal", "factual"):
            item = responses[arm, clip["key"]]
            if item["status"] != "ok":
                continue
            identity = prior.blind_id(clip["question"], item["answer"])
            view[identity] = [record["prompt"], record["reference"], item["answer"]]
    return view


def project():
    clips, responses = development()
    wanted = {r["row"]: r["question"] for r in clips}
    path = panel.parquet_path("usa")
    panel.checked(path, panel.read(panel.EXPOSURES)["voicebench_usa"])
    import pyarrow.parquet as pq

    with pq.ParquetFile(path, pre_buffer=False) as table:
        source = prior.reference_batches(table, wanted, True)
    view = make_mask(clips, responses, source)
    LOCAL.mkdir(mode=0o700, parents=True, exist_ok=True)
    panel.freeze(MASK, view)
    panel.freeze(RECEIPT, {
        "methods": methods(),
        "mask": panel.fingerprint(MASK),
        "unique": len(view),
    })
    print("development projection", len(view), "distinct replies")


def masked():
    protocol()
    receipt = panel.read(RECEIPT)
    if methods() != receipt["methods"]:
        raise ValueError("Changed development methods")
    panel.checked(MASK, receipt["mask"])
    view = panel.read(MASK)
    if len(view) != receipt["unique"] or list(view) != sorted(view):
        raise ValueError("Misaligned blind order")
    return view


def assign(view, codes):
    allowed = set(panel.read(RUBRIC)["rubric"]["precedence"]) | {"w"}
    vector = "".join(codes.split())
    if len(view) != len(vector) or not set(vector) <= allowed:
        raise ValueError("Incomplete or invalid grade sequence")
    return dict(zip(sorted(view), vector, strict=True))


def seal():
    view = masked()
    codes = assign(view, (LOCAL / "codes.txt").read_text())
    panel.freeze(GRADES, {"receipt": panel.fingerprint(RECEIPT), "codes": codes})
    print("sealed", len(codes), panel.fingerprint(GRADES))


def decision_input(clip, item, code):
    return selective.Example(
        (clip["region"], clip["reader"]), code, item.status, item.first,
        None if item.agreement == -2 else item.agreement == 0,
    )


def dev_data():
    view = masked()
    grades = panel.read(GRADES)
    panel.checked(RECEIPT, grades["receipt"])
    if grades["codes"].keys() != view.keys():
        raise ValueError("Unexpected development identity")
    clips, responses = development()
    acoustic = {r["key"]: r["transcript"] for r in ledger.read_rows("capture")}
    refusal = panel.read(panel.DESIGN)["inputs"]["abstention"]
    rows = []
    for clip in clips:
        key = clip["key"]
        item = metrics.proposal(responses["factual", key], refusal)
        if item.status == "failure":
            continue
        identity = prior.blind_id(clip["question"], item.answer)
        question, _, answer = view[identity]
        if panel.digest(question) != clip["question"] or answer != item.answer:
            raise ValueError("Changed development question or proposal")
        example = decision_input(clip, item, grades["codes"][identity])
        exact = panel.normalize(acoustic[key]) == panel.normalize(question)
        rows.append((example, exact))
    return rows


def calibrate():
    data = dev_data()
    plan = protocol()["decision"]
    old = panel.read(ledger.CALIBRATION)["rule"]["thresholds"]["first"]
    return {
        "grades": panel.fingerprint(GRADES),
        "rule": selective.calibrate(data, plan["retention_percent"], old),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["project", "view", "seal", "calibrate"])
    parser.add_argument("--first", type=int, default=1)
    parser.add_argument("--count", type=int, default=20)
    args = parser.parse_args()
    if args.action == "project":
        project()
    elif args.action == "view":
        for i, triple in enumerate(masked().values(), 1):
            if args.first <= i < args.first + args.count:
                print(i, panel.packed(triple))
    elif args.action == "seal":
        seal()
    elif args.action == "calibrate":
        result = calibrate()
        panel.freeze(CALIBRATION, result)
        print(panel.packed(result))


if __name__ == "__main__":
    main()
