import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
import time
import traceback
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path

from scripts import reasoning_gain as previous
from scripts import reasoning_gain_store as store
from scripts.reasoning_gain_store import (
    Guard,
    check,
    committed,
    deadline,
    digest,
    encode,
    read,
    rss,
    save,
    sha,
    timestamp,
)

ROOT = Path("out/reasoning/audition")
FRAME = ROOT / "owner/frame.json"
PRIVATE = ROOT / "sealed_b"
AMENDMENT = "42fdf4f2d5590151c0175670e9202e2c695fdeacbd8384e57b1fb5e02d3bb3ff"
PUBLIC = Path("experiments/reasoning")
STAGES = ("project", "text", "fit", "panel", "predict", "replay", "score")
OUTPUTS = {
    "project": ("training", "acoustic", "index", "custody", "prior"),
    "text": ("text",), "fit": ("bridge",), "panel": ("queries", "key"),
    "predict": ("first",), "replay": ("second",), "score": (),
}
READS = {
    "project": (), "text": ("prior",), "fit": ("training", "text"),
    "panel": ("index",), "predict": ("acoustic", "queries", "bridge", "key"),
    "replay": ("acoustic", "queries", "bridge", "key", "first"),
    "score": ("custody", "index", "queries", "key", "acoustic", "bridge", "first", "second"),
}
MLX = ("text", "predict", "replay")
RATINGS_KEY = "experiments/encoder_v6/rav_ratings_key.json"


def receipt(stage):
    return PUBLIC / f"audition_b_{stage}.json"


def cache(name):
    return PRIVATE / (name + ".json")


def check_sha(value):
    check(type(value) is str and re.fullmatch("[0-9a-f]{64}", value), "Expected a SHA256")
    return value


def amendment(frame):
    raw = committed(receipt("amendment"))
    check(sha(raw) == AMENDMENT, "Changed training eligibility")
    prior = json.loads(raw)["prior"]
    check(frame == prior["frame"], "Sealed evaluation request changed")
    for field, name in (("sources", "sources"), ("stopped_project", "project"), ("plan", "plan")):
        check(sha(committed(PUBLIC / f"audition_{name}.json")) == prior[field], "Prior evidence changed")


def contract(stage, seal):
    from scripts.reasoning_audition_design import PLAN, PLAN_SHA, registration

    raw = committed(receipt("sources"))
    lock = json.loads(raw)
    check(
        sha(raw) == check_sha(seal) and lock["study"] == "P94B" and lock["plan_sha256"] == PLAN_SHA
        and lock["amendment_sha256"] == AMENDMENT,
        "Changed P94 source seal",
    )
    files = lock["blobs"]
    check(
        str(PLAN) in files and RATINGS_KEY in files and str(Path(__file__).resolve().relative_to(Path.cwd())) in files,
        "Incomplete source manifest",
    )
    tree = subprocess.check_output(
        ["git", "ls-tree", "-r", "HEAD", "--", *sorted(files)], stdin=subprocess.DEVNULL, timeout=8,
    )
    versioned = {}
    for line in tree.decode("ascii").splitlines():
        header, path = line.split("\t")
        mode, kind, blob = header.split()
        check(kind == "blob" and mode in ("100644", "100755") and path not in versioned, "Non-file dependency")
        versioned[path] = blob
    check(versioned == files, "Changed committed source")
    for path, blob in files.items():
        if path != RATINGS_KEY or stage == "score":
            check(store._blob(read(Path(path))) == blob, "Changed dependency")
    plan = registration()
    check(
        plan["study"] == "P94" and plan["promotion"] is False and plan["deployment"] is False
        and tuple(plan["operation"]["stages"]) == STAGES and tuple(plan["operation"]["mlx"]) == MLX
        and plan["operation"]["rss_mib"] * 1024 ** 2 == store.MAX_RSS, "Different operation",
    )
    return plan


@contextmanager
def exclusive():
    check(sys.platform == "darwin", "Local Mac required")
    os.umask(0o077)
    PRIVATE.mkdir(mode=0o700, parents=True, exist_ok=True)
    check(PRIVATE.resolve() == PRIVATE.absolute() and PRIVATE.stat().st_mode & 0o077 == 0, "Private run directory")
    fd = os.open(PRIVATE, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def scope(stage, seal, frame, runtime, prior):
    return {
        "stage": stage, "study": "P94B", "seal": seal, "frame_sha256": frame,
        "runtime": runtime, "previous": dict(prior), "engine": "mlx" if stage in MLX else "cpu",
    }


def validate_receipt(raw, expected, marker, max_seconds, native):
    item = json.loads(raw)
    stage = expected["stage"]
    check(
        raw == encode(item) and all(item[k] == v for k, v in expected.items())
        and item["passed"] is True and item["marker"] == sha(marker)
        and set(item["outputs"]) == set(OUTPUTS[stage]) and item["promotion"] is False
        and 0 < item["worker_s"] <= max_seconds and 0 < item["peak_bytes"] <= store.MAX_RSS,
        "Stage proof changed",
    )
    proof = json.loads(marker)
    check(
        proof["scope"] == digest(expected) and proof["start"] == item["start"] and proof["until"] == item["until"],
        "Stage attempt changed",
    )
    for value in item["outputs"].values():
        check_sha(value)
    if stage in MLX:
        check_sha(item["native"])
        check(native is None or item["native"] == native, "Native session drift")
        native = item["native"]
    else:
        check(item["native"] is None, "Unexpected backend")
    if stage == "replay":
        check(
            item["metrics"]["exact"] is True and item["metrics"]["rows_per_arm"] == 11040
            and item["metrics"]["actors"] == 23 and item["metrics"]["panels"] == 2,
            "Missing complete replay",
        )
    return item["outputs"], native


def lineage(stage, seal, frame, runtime, operation):
    previous_receipts, files = {}, {}
    native = None
    for name in STAGES:
        expected = scope(name, seal, frame, runtime, previous_receipts)
        if name == stage:
            for later in STAGES[STAGES.index(name):]:
                check(
                    not receipt(later).exists() and not cache("attempt_" + later).exists()
                    and all(not cache(output).exists() for output in OUTPUTS[later]), "Attempt already consumed",
                )
            return expected, files, native
        raw = committed(receipt(name))
        outputs, native = validate_receipt(
            raw, expected, read(cache("attempt_" + name)), operation["max_seconds"][name], native,
        )
        previous_receipts[name] = sha(raw)
        files.update(outputs)
    raise ValueError("Invalid stage")


def loader(stage, files):
    def get(name):
        check(name in READS[stage] and name in files, "Unauthorized stage input")
        raw = read(cache(name))
        check(sha(raw) == files[name], "Changed private input")
        return json.loads(raw, object_hook=store._restore)
    return get


def authorize_controls(plan, bridge):
    controls = plan["score"]["controls"]
    return [name for name in controls if name != "gain" or bridge["gain"] is not None]


def compute(stage, plan, frame_hash, get, guard, expected_native):
    language = plan["language"]
    if stage == "project":
        from scripts.reasoning_audition_data import project

        return (*project(guard), None)
    if stage == "fit":
        from scripts.reasoning_audition_fit import fit

        data, text = get("training"), get("text")
        if not text["gain_request_gate"]:
            data["gain"] = None
        bridge, report = fit(data, text, guard)
        bridge["prefix"] = text["prefix"]
        bridge["request_hashes"] = text["request_hashes"]
        return {"bridge": bridge}, report, None
    if stage == "panel":
        from scripts.reasoning_audition_design import held_design, owner_frame

        check(FRAME.stat().st_size <= 8192, "Oversized frame")
        frame = owner_frame(read(FRAME), frame_hash, language)
        index = get("index")
        queries, key = held_design(language, frame, index["pairs"], index["line"])
        check(len(queries["rows"]) == 11040 and len(queries["texts"]) == 32, "Panel quota")
        return {"queries": queries, "key": key}, {"rows_per_arm": 11040, "prompts": 32, "pairs": 690}, None
    if stage == "score":
        from scripts.reasoning_audition_score import score

        fitted = get("bridge")
        metrics = score(
            get("custody"), get("index"), get("queries"), get("key"), get("acoustic"), fitted,
            get("first"), get("second"), authorize_controls(plan, fitted), guard,
        )
        return {}, metrics, None
    check(stage in MLX, "Unknown backend")
    from scripts.reasoning_audition_apple import Native, neutral
    from scripts.reasoning_gain_apple import apple

    start = time.perf_counter()
    with apple(guard) as model:
        cold = time.perf_counter() - start
        check(expected_native is None or model.identity == expected_native, "Changed decoder identity")
        session = Native(model)
        if stage == "text":
            frozen, report = neutral(session, language, get("prior"))
            artifacts = {"text": frozen}
        else:
            from scripts.reasoning_audition_predict import (
                native_predict,
                replay,
                seal_controls,
            )

            bank, queries, bridge = get("acoustic"), get("queries"), get("bridge")
            blind, report = native_predict(session, bank, queries, bridge, language, guard)
            sealed = seal_controls(blind, bank, queries, get("key"))
            if stage == "replay":
                report.update(replay(get("first"), sealed, authorize_controls(plan, bridge)))
                artifacts = {"second": sealed}
            else:
                artifacts = {"first": sealed}
        report.update(cold_load_s=cold, device_peak_bytes=int(model.mx.get_peak_memory()))
        identity = model.identity
    return artifacts, report, identity


def redacted(error):
    return {
        "type": type(error).__name__,
        "locations": [
            [Path(item.filename).name, item.lineno] for item in traceback.extract_tb(error.__traceback__)
            if Path(item.filename).name.startswith("reasoning_")
        ][-6:],
    }


def run(options):
    stage, seal, frame = options.stage, options.seal, check_sha(options.frame_sha256)
    guard = Guard(deadline(options.until) - 3)
    check(guard.left() > 5, "Insufficient time")
    amendment(frame)
    plan = contract(stage, seal)
    operation = plan["operation"]
    expected, files, native = lineage(stage, seal, frame, previous._identity(), operation)
    check(guard.left() > 4, "Insufficient time after preflight")
    start = timestamp()
    marker = encode({"scope": digest(expected), "start": start, "until": options.until})
    save(cache("attempt_" + stage), marker)
    proof = expected | {
        "start": start, "until": options.until, "marker": sha(marker), "promotion": False, "passed": False,
    }
    try:
        with guard.bounded(operation["max_seconds"][stage]):
            artifacts, metrics, identity = compute(stage, plan, frame, loader(stage, files), guard, native)
            check(set(artifacts) == set(OUTPUTS[stage]), "Output schema")
            outputs = {}
            for name, payload in artifacts.items():
                guard()
                raw = encode(payload)
                save(cache(name), raw)
                outputs[name] = sha(raw)
                check(outputs[name] == sha(read(cache(name))), "Incomplete private seal")
            if stage == "replay":
                check(outputs["second"] == files["first"], "Incomplete replay")
            details = {"metrics": metrics, "outputs": outputs, "native": identity}
            encode(details)
        proof.update(details, passed=True)
    except Exception as error:
        proof["error"] = redacted(error)
    proof.update(end=timestamp(), worker_s=time.monotonic() - guard.start, peak_bytes=rss())
    if proof["worker_s"] > operation["max_seconds"][stage] or rss() > store.MAX_RSS:
        proof.update(passed=False, error={"type": "ResourceLimit"})
    save(receipt(stage), encode(proof))
    return {"stage": stage, "passed": proof["passed"], "receipt_sha256": sha(encode(proof))}


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--frame-sha256", required=True)
    parser.add_argument("--seal", required=True)
    parser.add_argument("--until", required=True)
    options = parser.parse_args()
    try:
        previous.configure()
        sys.path[:0] = [str(Path(p).absolute()) for p in previous.LIBS]
        with exclusive(), open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            result = run(options)
    except Exception as error:
        result = {"stage": options.stage, "passed": False, "error": redacted(error)}
    print(encode(result).decode("ascii"), flush=True)
    return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
