import json
import time
from dataclasses import dataclass
from pathlib import Path

from scripts import policy_confidence_panel as panel
from scripts.policy_confidence_signal import ARMS, HIDDEN, prompt

CALIBRATION = panel.ROOT / "calibration.json"
DECISIONS = panel.ROOT / "decisions.json"
SERVER = panel.ROOT / "server.json"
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
    if stage == "test":
        deps.extend((RECEIPTS["dev"], CALIBRATION))
    return lock(sorted(deps))


def stream_path(stage):
    return panel.LOCAL / f"{stage}.jsonl"


def read_rows(stage):
    receipt = panel.read(RECEIPTS[stage])
    path = stream_path(stage)
    panel.checked(path, receipt["sha256"])
    if receipt["implementation"] != files(stage):
        raise ValueError("Changed study implementation")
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
        if (
            item["status"] not in ("ok", "asr_failure", "invalid_signal", "decoder_failure")
            or (not job.body) != (item["status"] == "asr_failure")
            or not isinstance(item["answer"], str)
            or HIDDEN.search(item["answer"])
            or ok != bool(item["answer"].strip())
            or (ok and not 0 < item["content_tokens"] <= item["output_tokens"])
            or (ok and not item["prompt_tokens"])
        ):
            raise ValueError("Malformed completion")
        key = job.arm, job.key
        if key in results:
            raise ValueError("Duplicated model output")
        results[key] = item | {"disagreement": job.disagreement}
    return results


def predictions(split):
    return validate_outputs(jobs(split), read_rows(split))


def execute(requests, complete):
    from scripts.policy_confidence_signal import InvalidSignal

    for request in requests:
        start = time.monotonic()
        values = dict(answer="", first=None, minimum=None, content_tokens=0, prompt_tokens=0, output_tokens=0)
        status = "asr_failure"
        if request.body:
            try:
                values = complete(request.body)
                status = "ok"
            except InvalidSignal:
                status = "invalid_signal"
            except (OSError, ValueError, TypeError, KeyError, RuntimeError):
                status = "decoder_failure"
        result = request.identity() | values | {"status": status, "seconds": time.monotonic() - start}
        validate_outputs([request], [result])
        yield result
