import argparse
import fcntl
import hashlib
import json
import os
import sys
import tempfile
import time
import traceback
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path

from scripts import reasoning_audition as prior
from scripts import reasoning_gain as runtime
from scripts import reasoning_gain_store as store
from scripts.reasoning_gain_store import check, committed, digest, encode, read, save, sha, timestamp


PUBLIC = Path("experiments/policy/audition_reader")
ROOT = Path("out/policy/audition_reader")
PRIVATE = ROOT / "sealed"
OWNER = ROOT / "owner/frames.json"
PLAN_SHA = "0c8f221b5aac718ff93202fda50f79276708f1838800aca174228a28dfdef379"
STAGES = ("text", "fit", "panel", "predict", "replay", "score")
MLX = ("text", "predict", "replay")
SOURCES = (
    "scripts/policy_audition_reader.py", "scripts/policy_audition_reader_design.py",
    "scripts/policy_audition_reader_apple.py", "scripts/policy_audition_reader_fit.py",
    "scripts/policy_audition_reader_predict.py", "scripts/policy_audition_reader_score.py",
    "src/inkling_duplex/policy_audition_reader.py",
    "tests/test_policy_audition_reader.py", "tests/test_policy_audition_reader_score.py",
)
OUTPUTS = {
    "text": ("text", "positions"), "fit": ("bridge",), "panel": ("queries", "key"),
    "predict": ("first",), "replay": ("second",), "score": (),
}
READS = {
    "text": (), "fit": ("training", "old", "text", "positions"), "panel": ("index",),
    "predict": ("acoustic", "old", "bridge", "queries"),
    "replay": ("acoustic", "old", "bridge", "queries", "first"),
    "score": ("first", "second", "acoustic", "old", "bridge", "queries", "key", "index", "custody"),
}
PRIOR = {"old": "bridge", "training": "training", "index": "index", "custody": "custody", "acoustic": "acoustic"}


def receipt(name):
    return PUBLIC / (name + ".json")


def cache(name):
    return PRIVATE / (name + (".npy" if name == "positions" else ".json"))


def prior_contract(plan, environment):
    pins = plan["lineage"]["p94b"]
    base = prior.contract("fit", pins["sources"])
    check(
        pins["amendment"] == prior.AMENDMENT
        and sha(committed(prior.PUBLIC / "audition_plan.json")) == plan["lineage"]["base_plan"],
        "Changed correction or base",
    )
    chain, outputs, metrics = {}, {}, {}
    native = None
    for phase in ("project", "text", "fit"):
        raw = committed(prior.receipt(phase))
        proof = json.loads(raw)
        check(
            sha(raw) == pins[phase] and proof["passed"] is True and proof["study"] == "P94B"
            and proof["runtime"] == environment and proof["seal"] == pins["sources"] and proof["stage"] == phase
            and proof["previous"] == chain, "Changed P94B provenance",
        )
        if phase == "project":
            prior.amendment(proof["frame_sha256"])
            metrics = proof["metrics"]
        if phase == "text":
            native = prior.check_sha(proof["native"])
        chain[phase] = pins[phase]
        outputs.update(proof["outputs"])
    check(
        metrics["train_clips"] == 1409 and metrics["held_clips"] == 516 and metrics["train_pairs"] == 3520
        and metrics["held_pairs"] == metrics["available_pairs"] == 690
        and metrics["train_actors"] == 59 and metrics["held_actors"] == 23
        and metrics["unique_active_pcm"] == metrics["unique_active_frames"] == metrics["unique_vectors"] == 1925
        and metrics["excluded_silent_training"] == 1 and metrics["omitted_training_pairs"] == 5
        and metrics["previous_speaker_gate"] is True
        and metrics["previous_fit_overlap"] == {"speakers": 0, "recordings": 0, "vectors": 0},
        "Acoustic identity or quota changed",
    )
    return base["language"], {k: prior.check_sha(outputs[v]) for k, v in PRIOR.items()}, native


def contract(stage, seal, environment):
    check(stage in STAGES, "Invalid stage")
    raw = committed(receipt("plan"))
    lock = committed(receipt("sources"))
    plan, pins = json.loads(raw), json.loads(lock)
    check(
        prior.check_sha(seal) == sha(lock) and pins["plan_sha256"] == sha(raw) == PLAN_SHA
        and plan["study"] == pins["study"] == "P102" and set(pins["files"]) == set(SOURCES)
        and plan["promotion"] is False and plan["deployment"] is False
        and plan["language"]["private_path"] == str(OWNER), "Unregistered P102 inputs",
    )
    for path in SOURCES:
        check(sha(committed(Path(path))) == pins["files"][path], "Changed reader source")
    operation = plan["operation"]
    check(
        tuple(operation["stages"]) == STAGES and tuple(operation["mlx"]) == MLX
        and operation["rss_mib"] * 1024 ** 2 == store.MAX_RSS and operation["cpu_threads"] == 1,
        "Unregistered execution",
    )
    return plan, *prior_contract(plan, environment)


@contextmanager
def exclusive():
    check(sys.platform == "darwin", "Local macOS only")
    os.umask(0o077)
    PRIVATE.mkdir(mode=0o700, parents=True, exist_ok=True)
    check(PRIVATE.resolve() == PRIVATE.absolute() and PRIVATE.stat().st_mode & 0o077 == 0, "Private lease")
    fd = os.open(PRIVATE, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def lineage(stage, plan, seal, native, environment):
    previous, files = {}, {}
    for phase in STAGES:
        scope = {
            "study": "P102", "stage": phase, "seal": seal, "runtime": environment,
            "owner_sha256": plan["language"]["owner_sha256"], "previous": dict(previous),
            "engine": "mlx" if phase in MLX else "cpu",
        }
        if phase == stage:
            for other in STAGES[STAGES.index(phase):]:
                check(
                    not receipt(other).exists() and not cache("attempt_" + other).exists()
                    and not any(cache(k).exists() for k in OUTPUTS[other]), "Reservation consumed",
                )
            return scope, files
        raw = committed(receipt(phase))
        proof = json.loads(raw)
        marker = read(cache("attempt_" + phase))
        check(
            all(proof[k] == v for k, v in scope.items()) and encode(proof) == raw
            and proof["marker"] == sha(marker) and marker == encode({
                "scope": digest(scope), "start": proof["start"], "until": proof["until"],
            })
            and proof["passed"] is True and proof["promotion"] is False
            and proof["native"] == (native if phase in MLX else None)
            and 0 < proof["peak_bytes"] <= store.MAX_RSS
            and 0 < proof["worker_s"] <= plan["operation"]["max_seconds"][phase]
            and set(proof["outputs"]) == set(OUTPUTS[phase]), "Invalid preceding stage",
        )
        files.update({k: prior.check_sha(v) for k, v in proof["outputs"].items()})
        if phase == "replay":
            check(
                files["first"] == files["second"] and proof["metrics"]["exact"] is True
                and proof["metrics"]["rows_per_arm"] == 88320 and proof["metrics"]["prompts"] == 256,
                "No exact independent replay",
            )
        previous[phase] = sha(raw)
    raise ValueError("Unknown stage")


def array_sha(path):
    check(path.resolve() == path.absolute() and path.is_file(), "Unsafe activation file")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_output(name, value):
    path = cache(name)
    if name == "positions":
        import numpy as np

        check(value.dtype == np.float16 and value.shape[1:] == (2, 1024) and 0 < len(value) <= 160000, "Token bank")
        with tempfile.NamedTemporaryFile(dir=PRIVATE, prefix=".pending-") as stream:
            np.save(stream, value, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
            fingerprint = array_sha(Path(stream.name))
            os.link(stream.name, path)
        check(array_sha(path) == fingerprint, "Changed token bank")
        return fingerprint
    raw = encode(value)
    save(path, raw)
    check(sha(read(path)) == sha(raw), "Incomplete private output")
    return sha(raw)


def loader(stage, files):
    def get(name):
        check(name in READS[stage] and name in files, "Unauthorized input")
        if name == "positions":
            import numpy as np

            path = cache(name)
            check(array_sha(path) == files[name], "Corrupt token bank")
            return np.load(path, allow_pickle=False, mmap_mode="r")
        path = prior.cache(PRIOR[name]) if name in PRIOR else cache(name)
        raw = read(path)
        check(sha(raw) == files[name], "Unsealed artifact")
        return json.loads(raw, object_hook=store._restore)

    return get


def owner_frames(stage, plan, language):
    from scripts.policy_audition_reader_design import owner

    check(stage in ("panel", "score") and OWNER.stat().st_size <= 8192, "Owner access")
    return owner(read(OWNER), plan["language"]["owner_sha256"], language)


def compute(stage, plan, language, get, guard, native):
    if stage == "fit":
        from scripts.policy_audition_reader_fit import fit

        bridge, report = fit(get("training"), get("text"), get("positions"), get("old"), guard)
        return {"bridge": bridge}, report, None
    if stage == "panel":
        from scripts.policy_audition_reader_design import panel

        queries, key = panel(language, owner_frames(stage, plan, language), get("index"))
        return {"queries": queries, "key": key}, {
            "rows_per_arm": len(queries["rows"]), "prompts": len(queries["texts"]), "families": 8, "pairs": 690,
        }, None
    if stage == "score":
        from scripts.policy_audition_reader_predict import replay
        from scripts.policy_audition_reader_score import score

        first, second = get("first"), get("second")
        replay(first, second)
        prior.contract("score", plan["lineage"]["p94b"]["sources"])
        metrics = score(
            first, second, get("acoustic"), get("bridge"), get("old"), get("queries"), get("key"), get("index"),
            get("custody"), language, owner_frames(stage, plan, language), guard,
        )
        return {}, metrics, None
    check(stage in MLX, "Unexpected backend")
    from scripts.policy_audition_reader_apple import ReaderSession, capture_fit
    from scripts.reasoning_gain_apple import apple

    start = time.perf_counter()
    with apple(guard) as model:
        cold = time.perf_counter() - start
        check(model.identity == native, "Unmatched P94B decoder")
        session = ReaderSession(model)
        if stage == "text":
            outputs, report = capture_fit(session, language)
        else:
            from scripts.policy_audition_reader_predict import predict, replay

            result, report = predict(session, get("acoustic"), get("queries"), get("bridge"), get("old"), language, guard)
            if stage == "replay":
                report.update(replay(get("first"), result))
            outputs = {"second" if stage == "replay" else "first": result}
        report.update(cold_load_s=cold, device_peak_bytes=int(model.mx.get_peak_memory()))
    return outputs, report, native


def redacted(error):
    return {
        "type": type(error).__name__,
        "locations": [
            [Path(frame.filename).name, frame.lineno] for frame in traceback.extract_tb(error.__traceback__)
            if Path(frame.filename).name.startswith(("policy_audition_reader", "reasoning_"))
        ][-8:],
    }


def run(stage, seal, until):
    guard = store.Guard(store.deadline(until) - 3)
    guard()
    environment = runtime._identity()
    plan, language, locked, native = contract(stage, seal, environment)
    scope, files = lineage(stage, plan, seal, native, environment)
    check(guard.left() > 5, "Insufficient stage budget")
    limit = plan["operation"]["max_seconds"][stage]
    start = timestamp()
    marker = encode({"scope": digest(scope), "start": start, "until": until})
    save(cache("attempt_" + stage), marker)
    proof = scope | {
        "marker": sha(marker), "promotion": False, "passed": False, "start": start, "until": until,
    }
    try:
        with guard.bounded(limit):
            artifacts, report, identity = compute(stage, plan, language, loader(stage, locked | files), guard, native)
            check(set(artifacts) == set(OUTPUTS[stage]), "Output identity")
            outputs = {}
            for name, payload in artifacts.items():
                guard()
                outputs[name] = write_output(name, payload)
            if stage == "replay":
                check(outputs["second"] == files["first"], "Changed sealed forecasts")
            checks = {"metrics": report, "outputs": outputs, "native": identity}
            encode(checks)
        proof.update(checks, passed=True)
    except Exception as error:
        proof["error"] = redacted(error)
    proof.update(end=timestamp(), peak_bytes=store.rss(), worker_s=time.monotonic() - guard.start)
    if proof["worker_s"] > limit or store.rss() > store.MAX_RSS:
        proof.update(passed=False, error={"type": "ResourceLimit"})
    raw = encode(proof)
    save(receipt(stage), raw)
    return {"stage": stage, "passed": proof["passed"], "receipt_sha256": sha(raw)}


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--seal", required=True)
    parser.add_argument("--until", required=True)
    args = parser.parse_args()
    try:
        runtime.configure()
        sys.path[:0] = [str(Path(p).absolute()) for p in runtime.LIBS]
        with exclusive(), open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            result = run(args.stage, args.seal, args.until)
    except Exception as error:
        result = {"stage": args.stage, "passed": False, "error": redacted(error)}
    print(encode(result).decode("ascii"), flush=True)
    return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
