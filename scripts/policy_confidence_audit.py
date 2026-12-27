import argparse
import math
import re
import statistics
import unicodedata
from collections import Counter
from pathlib import Path

from scripts import policy_confidence_ledger as ledger
from scripts import policy_confidence_panel as panel


DEV_CHECK = ledger.DEV_CHECK
TIMINGS = panel.ROOT / "timing.json"


def words(value):
    return re.findall(r"\w+", unicodedata.normalize("NFKC", value).casefold())


def canonical(value):
    return tuple(w for w in words(value) if w not in {"a", "an", "the"})


def capture_counts():
    clips = panel.manifest()
    rows = ledger.read_rows("capture")
    ledger.validate_inputs(clips, rows)
    return {
        "recordings": len(rows),
        "statuses": dict(Counter(row["stream_status"] for row in rows)),
        "comparison_available": sum(row["disagreement"] is not None for row in rows),
        "same_recognition": sum(row["disagreement"] == 0 for row in rows),
        "splits": {
            split: dict(Counter(
                r["status"] for clip, r in zip(clips, rows, strict=True)
                if clip["split"] == split
            )) for split in panel.SPLITS
        },
    }


def dev_references(table, assignment):
    available = {}
    for i, block in enumerate(table.iter_batches(columns=["reference"], batch_size=1, use_threads=False)):
        if block.num_rows != 1:
            raise ValueError("Expected diagnostic singleton rows")
        if i in assignment:
            reference = block.column(0)[0].as_py()
            if not isinstance(reference, str) or not reference.strip():
                raise ValueError("Missing calibration reference")
            available[assignment[i]] = reference
    if len(available) != len(assignment):
        raise ValueError("Missing or repeated dev question")
    return available


def reproduce(rows, refs, acoustic, abstain):
    factual = {}
    anchor = set()
    for r in rows:
        key = r["key"]
        if key not in refs:
            raise ValueError("Unexpected calibration ID")
        if r["arm"] == "literal" and key not in anchor:
            anchor.add(key)
        elif r["arm"] == "factual" and key not in factual:
            factual[key] = r
        else:
            raise ValueError("Repeated or unknown calibration arm")
    if anchor != refs.keys() or factual.keys() != refs.keys() or acoustic.keys() != refs.keys():
        raise ValueError("Unpaired calibration")
    scores = {name: [] for name in ("first", "minimum", "length", "agreement")}
    for key, row in factual.items():
        actual = canonical(row["answer"])
        if (
            row["status"] != "ok" or not actual
            or actual == canonical(abstain) or actual != canonical(refs[key])
        ):
            continue
        scores["first"].append(row["first"])
        scores["minimum"].append(row["minimum"])
        scores["length"].append(-len(words(row["answer"])))
        scores["agreement"].append(-2.0 if acoustic[key] is None else -acoustic[key])
    hits = len(scores["first"])
    required = next(k for k in range(hits + 1) if k * 100 >= 85 * hits)
    cutoffs = {}
    for name, values in scores.items():
        valid = [c for c in set(values) if sum(v >= c for v in values) >= required]
        cutoffs[name] = max(valid, default=None)
    return {"n": len(refs), "exact": hits, "keep_at_least": required, "thresholds": cutoffs}


def validate_dev():
    clips = panel.manifest()
    dev = [r for r in clips if r["split"] == "dev"]
    selected = {r["row"]: r["key"] for r in dev}
    expected = panel.read(panel.DESIGN)["selection"]["dev"]
    if len(selected) != expected or len(dev) != expected or any(
        r["row"] in selected for r in clips if r["split"] == "test"
    ):
        raise ValueError("Calibration split mismatch")
    calibration = panel.read(ledger.CALIBRATION)
    panel.checked(panel.PANEL, calibration["panel"])
    panel.checked(ledger.RECEIPTS["dev"], calibration["dev"])
    rows = ledger.read_rows("dev")
    ledger.validate_outputs(ledger.jobs("dev"), rows)
    inputs = {
        r["key"]: r["disagreement"]
        for r in ledger.read_rows("capture") if r["key"] in selected.values()
    }
    path = panel.parquet_path("usa")
    panel.checked(path, panel.read(panel.EXPOSURES)["voicebench_usa"])
    import pyarrow.parquet as pq

    with pq.ParquetFile(path, pre_buffer=False) as table:
        refs = dev_references(table, selected)
    abstain = panel.read(panel.DESIGN)["inputs"]["abstention"]
    independent = reproduce(rows, refs, inputs, abstain)
    if independent != calibration["rule"]:
        raise ValueError("Discrepant dev-only thresholds")
    return {
        "calibration": panel.fingerprint(ledger.CALIBRATION),
        "script": panel.fingerprint(Path(__file__)),
        "dev": panel.fingerprint(ledger.RECEIPTS["dev"]),
        "questions": len(refs),
        "predictions": len(rows),
        "agreement": True,
    }


def verify_dev():
    check = panel.read(DEV_CHECK)
    panel.checked(ledger.CALIBRATION, check["calibration"])
    panel.checked(Path(__file__), check["script"])
    panel.checked(ledger.RECEIPTS["dev"], check["dev"])
    n = panel.read(panel.DESIGN)["selection"]["dev"]
    if (
        check["agreement"] is not True or check["questions"] != n or check["predictions"] != 2 * n
        or panel.read(ledger.RECEIPTS["dev"])["n"] != 2 * n
        or panel.read(ledger.CALIBRATION)["rule"]["n"] != n
    ):
        raise ValueError("Incomplete independent calibration check")


def timings(rows):
    attempts = [r for r in rows if r["status"] != "asr_failure"]
    samples = sorted(r["seconds"] for r in attempts if r["seconds"] is not None)
    if any(r["seconds"] is None and r["status"] != "decoder_failure" for r in attempts):
        raise ValueError("Missing wall timing")
    if any(not math.isfinite(t) or t < 0 for t in samples):
        raise ValueError("Invalid wall timing")
    return {
        "n": len(rows), "attempted": len(attempts), "untimed": len(attempts) - len(samples),
        "statuses": dict(Counter(r["status"] for r in rows)),
        "sum_s": math.fsum(samples),
        "median_s": statistics.median(samples) if samples else None,
        "p95_s": samples[math.ceil(0.95 * len(samples)) - 1] if samples else None,
        "output_tokens_ok": sum(r["output_tokens"] for r in rows if r["status"] == "ok"),
    }


def latency():
    captures = panel.manifest()
    data = {
        "warmup_s": panel.read(ledger.SERVER)["warmup_s"],
        "clock": "per_request_wall_including_stream_consumption_and_scalar_extraction",
        "p95": "nearest_rank",
        "validation": panel.fingerprint(DEV_CHECK),
        "receipts": ledger.lock(ledger.RECEIPTS.values()),
        "capture": capture_counts(),
    }
    for split in panel.SPLITS:
        rows = list(ledger.predictions(split).values())
        primary = {r["key"] for r in captures if r["split"] == split and r["primary"]}
        data[split] = {}
        for arm in ("literal", "factual"):
            group = [row for row in rows if row["arm"] == arm]
            data[split][arm] = {
                "all": timings(group),
                "primary": timings([r for r in group if r["key"] in primary]),
            }
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("capture", "dev", "timing"))
    parser.add_argument("--release-dev", action="store_true")
    args = parser.parse_args()
    if args.stage == "capture":
        print(capture_counts())
    elif args.stage == "dev":
        if (
            not args.release_dev or ledger.stream_path("test").exists()
            or ledger.checkpoint_path("test").exists() or ledger.DECISIONS.exists()
        ):
            raise ValueError("Expected a development-only release before held prediction")
        panel.freeze(DEV_CHECK, validate_dev())
        print("dev validation", panel.read(DEV_CHECK))
    else:
        verify_dev()
        panel.freeze(TIMINGS, latency())
        print("timing", panel.fingerprint(TIMINGS))


if __name__ == "__main__":
    main()
