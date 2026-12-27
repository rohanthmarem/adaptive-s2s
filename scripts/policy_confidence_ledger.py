import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

from scripts import policy_confidence_panel as panel
from scripts.policy_confidence_signal import ARMS, HIDDEN, prompt

CALIBRATION = panel.ROOT / "calibration.json"
DEV_CHECK = panel.ROOT / "dev_validation.json"
DECISIONS = panel.ROOT / "decisions.json"
SERVER = panel.ROOT / "server.json"
RESTART = panel.ROOT / "resumption.json"
RECEIPTS = {
    "capture": panel.ROOT / "capture.json",
    "dev": panel.ROOT / "dev_predictions.json",
    "test": panel.ROOT / "test_predictions.json",
}
INPUT_FIELDS = {
    "key", "wav", "status", "transcript", "disagreement", "batch_sha256", "stream_status"
}
OUTPUT_FIELDS = {
    "key", "arm", "input", "status", "answer", "first", "minimum", "content_tokens",
    "prompt_tokens", "output_tokens", "seconds"
}


def lock(paths):
    return {str(p): panel.fingerprint(p) for p in paths}


def files(stage):
    deps = [panel.DESIGN, panel.PANEL]
    deps.extend(Path("scripts").glob("policy_confidence_*.py"))
    if stage != "capture":
        deps.extend((RECEIPTS["capture"], SERVER))
        if RESTART.exists():
            deps.append(RESTART)
    if stage == "test":
        deps.extend((RECEIPTS["dev"], CALIBRATION))
        if DEV_CHECK.exists():
            deps.append(DEV_CHECK)
    return lock(sorted(deps))


def stream_path(stage):
    return panel.LOCAL / f"{stage}.jsonl"


def checkpoint_path(stage):
    if stage not in panel.SPLITS:
        raise ValueError("Unknown prediction stage")
    return panel.LOCAL / f"{stage}.sqlite3"


def read_rows(stage):
    receipt = panel.read(RECEIPTS[stage])
    path = stream_path(stage)
    panel.checked(path, receipt["sha256"])
    observed = files(stage)
    if receipt["implementation"] != observed:
        if stage != "capture" or not RESTART.exists():
            raise ValueError("Changed study implementation")
        update = panel.read(RESTART)
        panel.checked(RECEIPTS["capture"], update["capture_receipt"])
        if update["implementation"] != observed:
            raise ValueError("Changed resumption implementation")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != receipt["n"]:
        raise ValueError("Missing study record")
    return rows


def output(stage, records):
    path = stream_path(stage)
    if path.exists() or RECEIPTS[stage].exists():
        raise ValueError("Existing attempt must be preserved")
    binding = files(stage)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        n = 0
        for row in records:
            stream.write(panel.packed(row) + "\n")
            stream.flush()
            n += 1
            if n % 12 == 0:
                print(stage, n, flush=True)
    if not n or binding != files(stage):
        raise ValueError("Study inputs changed during execution")
    panel.freeze(RECEIPTS[stage], {"implementation": binding, "n": n, "sha256": panel.fingerprint(path)})
    return n


def validate_inputs(clips, rows):
    for clip, row in zip(clips, rows, strict=True):
        value = row["disagreement"]
        if (
            set(row) != INPUT_FIELDS
            or row["key"] != clip["key"]
            or row["wav"] != clip["wav"]
            or row["status"] not in ("ok", "asr_failure")
            or not isinstance(row["transcript"], str)
            or bool(row["transcript"].strip()) != (row["status"] == "ok")
            or (value is not None and (type(value) not in (float, int) or not 0 <= value <= 1))
        ):
            raise ValueError("Invalid capture or leaked metadata")


def systems():
    design, _, _ = panel.sources()
    anchor = panel.read(Path(design["inputs"]["anchor_source"]))["profiles"]["literal_stream"]
    if anchor["reply_policy"] != "separate":
        raise ValueError("Expected plain transcript condition")
    return {"literal": anchor["system"], "factual": design["inputs"]["factual_system"]}


@dataclass(frozen=True)
class Request:
    key: str
    arm: str
    body: str
    disagreement: float | None

    def identity(self):
        return {"key": self.key, "arm": self.arm, "input": panel.digest(self.body)}


def schedule(split, clips, rows, instructions):
    if split not in panel.SPLITS or set(instructions) != set(ARMS):
        raise ValueError("Unknown comparison")
    validate_inputs(clips, rows)
    selected = [row for clip, row in zip(clips, rows, strict=True) if clip["split"] == split]
    if not selected or len({r["key"] for r in selected}) != len(selected):
        raise ValueError("Empty or repeated ASR assignment")
    requests = []
    for i, row in enumerate(selected):
        for arm in (ARMS if i % 2 == 0 else ARMS[::-1]):
            text = prompt(instructions[arm], row["transcript"]) if row["status"] == "ok" else ""
            requests.append(Request(row["key"], arm, text, row["disagreement"]))
    return requests


def jobs(split):
    return schedule(split, panel.manifest(), read_rows("capture"), systems())


def validate_outputs(requests, records):
    results = {}
    for job, item in zip(requests, records, strict=True):
        if set(item) != OUTPUT_FIELDS or any(item[k] != v for k, v in job.identity().items()):
            raise ValueError("Invalid or unpaired model output")
        ok = item["status"] == "ok"
        duration = item["seconds"]
        valid_signal = (
            type(item["first"]) in (float, int) and 0 <= item["first"] <= 1
            and type(item["minimum"]) in (float, int) and math.isfinite(item["minimum"]) and item["minimum"] <= 0
        )
        counts = (item["content_tokens"], item["output_tokens"], item["prompt_tokens"])
        if (
            item["status"] not in ("ok", "asr_failure", "invalid_signal", "decoder_failure")
            or (not job.body) != (item["status"] == "asr_failure")
            or not isinstance(item["answer"], str)
            or HIDDEN.search(item["answer"])
            or ok != bool(item["answer"].strip())
            or any(type(n) is not int or n < 0 for n in counts)
            or (ok and (not valid_signal or not 0 < counts[0] <= counts[1] or not counts[2]))
            or (not ok and (any(counts) or item["first"] is not None or item["minimum"] is not None))
            or (duration is None and item["status"] != "decoder_failure")
            or (duration is not None and (
                type(duration) not in (int, float) or not math.isfinite(duration) or duration < 0
            ))
        ):
            raise ValueError("Malformed completion")
        key = job.arm, job.key
        if key in results:
            raise ValueError("Duplicated model output")
        results[key] = item | {"disagreement": job.disagreement}
    return results


def predictions(split):
    return validate_outputs(jobs(split), read_rows(split))


def empty_result(request, status):
    return request.identity() | dict(
        answer="", first=None, minimum=None, content_tokens=0, prompt_tokens=0,
        output_tokens=0, status=status, seconds=None,
    )


def execute(requests, complete):
    from scripts.policy_confidence_signal import InvalidSignal

    for request in requests:
        start = time.monotonic()
        result = empty_result(request, "asr_failure")
        if request.body:
            try:
                result = request.identity() | complete(request.body) | {"status": "ok"}
            except InvalidSignal:
                result = empty_result(request, "invalid_signal")
            except (OSError, ValueError, TypeError, KeyError, RuntimeError):
                result = empty_result(request, "decoder_failure")
        result["seconds"] = time.monotonic() - start
        validate_outputs([request], [result])
        yield result
