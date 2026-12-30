import argparse
import errno
import fcntl
import math
import os
import secrets
import subprocess
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

from scripts import reasoning_gain as original
from scripts import reasoning_gain_store as store
from scripts import reasoning_reply_sets_blind as blind
from scripts import reasoning_reply_sets_data as data
from scripts.reasoning_gain_store import check, committed, digest, encode, read, save, sha


ROOT = Path("out/reasoning_reply_sets")
PLAN = "03337d1ca9d903e2a9ef2a821505eb6a7e805626"
LIMITS = {"prepare": 1, "generate": 7, "blind": 1, "seal": 1, "score": 1}
FILES = {
    "prepare": ("owner/prompts.json", "owner/panel.json", "owner/blinding.json"),
    "blind": ("blind/situations.json", "blind/replies.json"),
    "seal": ("owner/grades.json",),
}
BASE = (
    "experiments/reasoning/gain_sources.json", "experiments/reasoning/gain_train.json",
    "experiments/reasoning/gain_pilot.json", "experiments/encoder_v6/reply_inputs.json",
    "experiments/encoder_v6/reply_plan.json", "experiments/encoder_v6/qwen_lock.json",
    "experiments/encoder_v6/prosem_plan.json",
    "experiments/encoder_v6/prosem_translation_plan.json", "experiments/encoder_v6/reply_stream_plan.json",
    "scripts/reasoning_gain.py", "scripts/reasoning_gain_store.py", "scripts/reasoning_gain_data.py",
    "scripts/reasoning_gain_apple.py", "scripts/reasoning_gain_score.py",
    "scripts/v6_reply_corpus.py", "scripts/v6_reply_data.py", "scripts/v6_prosem.py",
    "scripts/v6_prosem_qwen_data.py", "scripts/v6_attention_reply.py", "scripts/v6_tone_attention_parity.py",
    "scripts/v6_reply.py", "scripts/v6_reply_stream.py", "scripts/v6_turn_reply.py",
    "scripts/v6_tone_generate.py", "scripts/v6_tone_metrics.py", "scripts/v6_translate_metrics.py",
    "scripts/v6_tone_reply.py", "scripts/v6_tone_data.py", "scripts/v6_quartet_contrasts.py",
    "scripts/v6_translate_corpus.py", "scripts/v6_translate_data.py", "scripts/v6_prosem_slots.py",
    "scripts/run_v6_tone.py", "scripts/local_gpu.py",
    "src/inkling_duplex/apple_generation.py", "src/inkling_duplex/reasoning_gain.py",
    "src/inkling_duplex/qwen_audio_bridge.py", "src/inkling_duplex/qwen_audio_runtime.py",
    "src/inkling_duplex/tone_attention_apple.py", "src/inkling_duplex/tone_router.py",
)


def receipt(stage):
    return Path("experiments/reasoning") / f"reasoning_reply_sets_{stage}.json"


def _tree(revision, names):
    raw = subprocess.check_output(
        ["git", "ls-tree", "-r", revision, "--", *sorted(names)], stdin=subprocess.DEVNULL, timeout=8,
    )
    index = {}
    for line in raw.decode().splitlines():
        info, path = line.split("\t")
        mode, kind, blob = info.split()
        check(mode in ("100644", "100755") and kind == "blob", "Regular source required")
        index[path] = blob
    check(set(index) == set(names), "Pin coverage")
    return index


def contract():
    raw = committed(receipt("plan"))
    check(store._blob(raw) == PLAN, "Protocol drift")
    plan = blind.parse(raw)
    registry = committed(receipt("sources"))
    pins = blind.parse(registry)
    check(set(pins) == set(plan["sources"]) and set(pins).isdisjoint(BASE), "Registry coverage")
    expected = _tree(plan["base"], BASE) | pins
    check(expected == _tree("HEAD", expected), "Source revision mismatch")
    for path, blob in expected.items():
        check(store._blob(read(Path(path))) == blob, "Uncommitted source change")
    return plan, digest({"plan": sha(raw), "registry": sha(registry), "files": expected})


def _private(path):
    check(
        path.resolve() == path.absolute() and path.stat().st_uid == os.getuid()
        and not path.stat().st_mode & 0o077, "Private owner-only path required",
    )


@contextmanager
def exclusive():
    check(ROOT.resolve() == ROOT.absolute(), "Private root redirected")
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    _private(ROOT)
    with os.fdopen(os.open(ROOT / ".lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600), "r+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in ("owner", "journal", "blind"):
            directory = ROOT / name
            directory.mkdir(mode=0o700, exist_ok=True)
            _private(directory)
        old_mask = os.umask(0o077)
        try:
            yield
        finally:
            os.umask(old_mask)


def _load(name):
    path = ROOT / name
    _private(path)
    return read(path)


def _write(name, raw):
    path = ROOT / name
    if not path.exists():
        save(path, raw)
    check(_load(name) == raw, "Private file drift")
    return sha(raw)


def _secret(binding):
    name = "owner/key.json"
    if not (ROOT / name).exists():
        _write(name, encode({"scope": binding, "secret": secrets.token_hex(32)}))
    key = blind.parse(_load(name))
    check(key["scope"] == binding and len(bytes.fromhex(key["secret"])) == 32, "Key mismatch")
    return key["secret"]


def _packets():
    return {key: blind.parse(_load(f"blind/{key}.json")) for key in ("situations", "replies")}


def _generation(job, native):
    prompts = blind.parse(_load("owner/prompts.json"))
    rows = job.all()
    check(len(prompts) == 7 and len(rows) <= len(prompts), "Generation coverage")
    for i, group in enumerate(rows):
        data.verify_group(group, i, prompts[i])
        check(group["native"] == native, "Changed response generator")
    return prompts, rows


def _evidence(stage, job, native):
    check(job.count == LIMITS[stage], "Incomplete evidence")
    if stage != "generate":
        value = job.read(0)
        expected = FILES.get(stage, ())
        check(set(value["files"]) == set(expected), "File inventory drift")
        for path in expected:
            check(sha(_load(path)) == value["files"][path], "Artifact drift")
        return value
    from scripts.reasoning_gain_score import timings

    _, rows = _generation(job, native)
    replies = [item for group in rows for item in group["replies"]]
    return {
        "files": {}, "aggregate": {
            "native": native, "slots": len(replies), "mlx_peak_bytes": max(r["mlx_peak_bytes"] for r in rows),
            **{k: timings([r[k] for r in replies]) for k in ("first_s", "elapsed_s")},
        },
    }


def _prior(stage, manifest, runtime, native, references):
    previous = {}
    jobs = {}
    for name, limit in LIMITS.items():
        grades_hash = None
        if name == "seal":
            raw = _load("owner/grades.json")
            blind.validate(blind.parse(raw), _packets())
            grades_hash = sha(raw)
        scope = digest({
            "study": "P105", "stage": name, "manifest": manifest, "runtime": runtime,
            "previous": previous, "grades_hash": grades_hash, "references": name == "score" and references,
        })
        root = ROOT / "journal" / name
        if root.exists():
            _private(root)
        job = store.Journal(root, scope, limit)
        if name == stage:
            check(not receipt(name).exists() and job.state != "failed", "Closed or failed stage")
            return jobs, job, previous, grades_hash
        raw = committed(receipt(name))
        proof = blind.parse(raw)
        check(
            proof["study"] == "P105" and proof["stage"] == name and proof["passed"] is True
            and proof["manifest"] == manifest and proof["runtime"] == runtime and proof["scope"] == scope
            and proof["previous"] == previous and job.state == "complete" and not job.pending
            and job.summary() == proof["journal"] and proof["evidence"] == _evidence(name, job, native),
            "Unsealed or changed prerequisite",
        )
        jobs[name] = job
        previous[name] = sha(raw)
    raise ValueError("Unknown stage")


def _cpu(stage, plan, binding, jobs, guard, references, grades_hash):
    if stage == "prepare":
        panel = data.prepare(plan, guard)
        secret = _secret(binding)
        masks = {"secret": secret, "scenes": [{"messages": r["messages"]} for r in panel["scenes"]]}
        files = {
            "owner/prompts.json": _write("owner/prompts.json", encode([s["prompt"] for s in panel["scenes"]])),
            "owner/panel.json": _write("owner/panel.json", encode(panel)),
            "owner/blinding.json": _write("owner/blinding.json", encode(masks)),
        }
        return {"files": files, "aggregate": {
            "train_only": True, "scripts": len(panel["scenes"]), "clips": len(panel["clips"]),
            "primary": len(panel["primary"]), "secondary": len(panel["secondary"]), "key_commitment": digest(secret),
        }}
    if stage == "blind":
        masks = blind.parse(_load("owner/blinding.json"))
        packets = blind.packs(masks["secret"], masks["scenes"], jobs["generate"].all())
        files = {f"blind/{k}.json": _write(f"blind/{k}.json", blind.pack_bytes(v)) for k, v in packets.items()}
        return {"files": files, "aggregate": {k: len(v["items"]) for k, v in packets.items()}}
    if stage == "seal":
        raw = _load("owner/grades.json")
        check(sha(raw) == grades_hash, "Grade input changed during admission")
        grades = blind.validate(blind.parse(raw), _packets())
        return {"files": {"owner/grades.json": sha(raw)}, "aggregate": {
            "assessment_kind": grades["reviewer"]["kind"], "situations": len(grades["situations"]),
            "reply_reviews": len(grades["replies"]), "independence_attested_only": True,
        }}
    if stage == "score":
        from scripts.reasoning_reply_sets_score import score

        raw = _load("owner/grades.json")
        check(sha(raw) == jobs["seal"].read(0)["files"]["owner/grades.json"], "Assessment drift")
        grades = blind.validate(blind.parse(raw), _packets())
        panel = blind.parse(_load("owner/panel.json"))
        panel["secret"] = blind.parse(_load("owner/blinding.json"))["secret"]
        return {"files": {}, "aggregate": score(panel, jobs["generate"].all(), grades, references, guard)}
    raise ValueError("Unknown CPU stage")


def _failure(error):
    frames = traceback.extract_tb(error.__traceback__)
    return {
        "kind": type(error).__name__,
        "frames": [[Path(f.filename).name, f.lineno] for f in frames if "reasoning_reply_sets" in f.filename],
    }


def _interruption(error):
    return (
        isinstance(error, (store.WindowEnd, MemoryError))
        or (isinstance(error, OSError) and error.errno in (errno.ENOMEM, errno.ENOSPC, errno.EDQUOT))
        or (isinstance(error, RuntimeError) and "kIOGPUCommandBufferCallbackErrorOutOfMemory" in str(error))
    )


def run(stage, until, scripts, references):
    guard = store.Guard(store.deadline(until) - 3)
    guard()
    plan, manifest = contract()
    runtime = original._identity()
    native = plan["generator"]["native"]
    jobs, job, prior, grades_hash = _prior(stage, manifest, runtime, native, references)
    if job.state == "partial":
        reserved = store.reserve_seconds(guard.left(), 1800)
        job.begin(reserved)
        try:
            with guard.bounded(reserved):
                if job.count < job.limit:
                    if stage == "generate":
                        prompts, _ = _generation(job, native)
                        end = min(job.count + scripts, job.limit)
                        for group in data.generate(prompts, job.count, end, native, guard):
                            guard()
                            data.verify_group(group, job.count, prompts[job.count])
                            check(group["native"] == native, "Changed response generator")
                            job.put(group)
                    else:
                        job.put(_cpu(stage, plan, job.binding, jobs, guard, references, grades_hash))
                guard()
                if job.count == job.limit:
                    _evidence(stage, job, native)
        except Exception as error:
            if _interruption(error):
                return {"stage": stage, "state": "interrupted", "passed": False, "failure": _failure(error)}
            job.close("failed", reserved, store.rss())
            return {"stage": stage, "state": "failed", "failure": _failure(error), "passed": False}
        state = "complete" if job.count == job.limit else "partial"
        elapsed = max(1, min(reserved, math.ceil(time.monotonic() - guard.start)))
        job.close(state, elapsed, store.rss())
        if state != "complete":
            return {"stage": stage, "state": state, "scripts": job.count, "passed": False}
    guard()
    evidence = _evidence(stage, job, native)
    check(contract()[1] == manifest and original._identity() == runtime, "Source or runtime drift")
    check({key: sha(committed(receipt(key))) for key in prior} == prior, "Prior receipt drift")
    for key, previous in jobs.items():
        _evidence(key, previous, native)
    result = {
        "study": "P105", "stage": stage, "scope": job.binding, "manifest": manifest, "runtime": runtime,
        "previous": prior, "journal": job.summary(), "evidence": evidence, "passed": True, "utc": store.timestamp(),
        "exploratory": True, "promotion": False, "deployment": False,
    }
    guard()
    save(receipt(stage), blind.pack_bytes(result))
    return {"stage": stage, "passed": True, "receipt": str(receipt(stage))}


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("stage", choices=("preflight", *LIMITS))
    parser.add_argument("--until", help="Absolute UTC deadline YYYY-MM-DDTHH:MM:SSZ")
    parser.add_argument("--scripts", type=int, help="Maximum complete prompts this generation call")
    parser.add_argument("--references", action="store_true", help="Extra train-only lexical comparison at score")
    args = parser.parse_args(argv)
    check(
        (args.stage == "preflight") == (args.until is None)
        and (args.scripts is None or (args.stage == "generate" and 1 <= args.scripts <= 7))
        and (not args.references or args.stage == "score"), "Incompatible options",
    )
    check(sys.platform == "darwin", "Local Apple runtime only")
    original.configure()
    sys.path[:0] = [str(Path(p).absolute()) for p in original.LIBS]
    if args.stage == "preflight":
        contract()
        return data.preflight()
    with exclusive():
        return run(args.stage, args.until, args.scripts or 7, args.references)


if __name__ == "__main__":
    try:
        outcome = main()
    except Exception as exc:
        outcome = {"passed": False, "failure": _failure(exc)}
    print(encode(outcome).decode("ascii"), flush=True)
    raise SystemExit(0 if outcome.get("passed", outcome.get("complete", False)) else 1)
