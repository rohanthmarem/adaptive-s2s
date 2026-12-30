import argparse
import fcntl
import math
import os
import secrets
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

from scripts import reasoning_gain as runtime
from scripts import reasoning_gain_store as store
from scripts import reasoning_reply_sets as precedent
from scripts import reasoning_reply_sets_blind as blind
from scripts import reasoning_transfer_data as data
from scripts import reasoning_transfer_decode as decoder
from scripts import reasoning_transfer_review as review
from scripts.reasoning_gain_store import check, committed, digest, encode, read, save, sha


ROOT = Path("out/reasoning_transfer")
PLAN = "3b576f2507ba8e13a8b356f60751cda85915d849"
BASE = (*precedent.BASE, "scripts/reasoning_reply_sets.py", "scripts/reasoning_reply_sets_data.py",
        "scripts/reasoning_reply_sets_blind.py", "scripts/reasoning_reply_sets_score.py")
LIMIT = {
    "prepare": 1, "select": 1, "generate": 7, "replay": 2, "blind": 1, "seal": 1, "score": 1,
    "commands": 7, "commands_replay": 2, "veto": 1,
}
GENERATION = ("generate", "replay", "commands", "commands_replay")
REPEATS = {"replay": "generate", "commands_replay": "commands"}
GRADES = {"select": "owner/situations.json", "seal": "owner/replies.json"}
FILES = {
    "prepare": ("owner/key.json", "owner/scenes.json", "blind/situations.json"),
    "select": (GRADES["select"], "owner/selection.json", "owner/prompts.json"),
    "blind": ("blind/replies.json",),
    "seal": (GRADES["seal"],),
}


def receipt(stage):
    return Path("experiments/reasoning") / f"reasoning_transfer_{stage}.json"


def contract():
    raw = committed(receipt("plan"))
    check(store._blob(raw) == PLAN, "P108 protocol drift")
    plan = blind.parse(raw)
    check(plan["review"]["order"] == list(LIMIT) and plan["generator"]["slots"] == list(decoder.SLOTS),
          "Stage or slot order")
    registry = committed(receipt("sources"))
    pins = blind.parse(registry)
    check(set(pins) == set(plan["sources"]) and set(pins).isdisjoint(BASE), "Source lock coverage")
    expected = precedent._tree(plan["base"], BASE) | pins
    check(expected == precedent._tree("HEAD", expected), "Source commit drift")
    for path, blob in expected.items():
        check(store._blob(read(Path(path))) == blob, "Working source drift")
    return plan, digest({"plan": sha(raw), "registry": sha(registry), "files": expected})


@contextmanager
def exclusive():
    check(ROOT.resolve() == ROOT.absolute(), "Private root redirected")
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    precedent._private(ROOT)
    flags = os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW
    with os.fdopen(os.open(ROOT / ".lock", flags, 0o600), "r+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in ("owner", "journal", "blind"):
            path = ROOT / name
            path.mkdir(mode=0o700, exist_ok=True)
            precedent._private(path)
        old = os.umask(0o077)
        try:
            yield
        finally:
            os.umask(old)


def _load(name):
    path = ROOT / name
    precedent._private(path)
    return read(path)


def _value(name):
    return blind.parse(_load(name))


def _write(name, raw):
    path = ROOT / name
    if not path.exists():
        save(path, raw)
    check(_load(name) == raw, "Private file drift")
    return sha(raw)


def _secret(binding):
    path = "owner/key.json"
    if not (ROOT / path).exists():
        _write(path, encode({"scope": binding, "secret": secrets.token_hex(32)}))
    key = _value(path)
    check(key["scope"] == binding and len(bytes.fromhex(key["secret"])) == 32, "Blinding commitment drift")
    return key["secret"]


def _assessment(complete):
    phases = ("situations", "replies") if complete else ("situations",)
    packets = {name: _value(f"blind/{name}.json") for name in phases}
    submissions = {name: _value(f"owner/{name}.json") for name in phases}
    return review.validate(packets, submissions)


def _panels():
    panels = _value("owner/prompts.json")
    check(len(panels) == 7, "Prompt coverage")
    return panels


def _generated(jobs):
    return [row["views"][0] for row in jobs["generate"].all()]


def _cpu(stage, plan, binding, jobs, guard):
    if stage == "prepare":
        key = _secret(binding)
        scenes = data.prepare(plan, guard)
        packet = review.situations(key, scenes)
        files = {
            "owner/key.json": sha(_load("owner/key.json")),
            "owner/scenes.json": _write("owner/scenes.json", encode(scenes)),
            "blind/situations.json": _write("blind/situations.json", blind.pack_bytes(packet)),
        }
        return {"files": files, "aggregate": {
            "inventory": plan["inventory"]["support"], "key_commitment": digest(key), "train_only": True,
        }}
    if stage == "veto":
        return {"files": {}, "aggregate": review.veto(jobs["commands"].all())}
    if stage == "seal":
        grades = _assessment(True)
        return {
            "files": {GRADES[stage]: sha(_load(GRADES[stage]))},
            "aggregate": {
                "kind": grades["reviewer"]["kind"], "reply_grades": len(grades["replies"]),
                "independence_attested_only": True,
            },
        }
    key = _secret(jobs["prepare"].binding)
    scenes = _value("owner/scenes.json")
    check(
        blind.pack_bytes(review.situations(key, scenes)) == _load("blind/situations.json"),
        "Situation assignment drift",
    )
    if stage == "select":
        grades = _assessment(False)
        choices = data.choose(scenes, review.policies(key, grades))
        prompts = data.build(scenes, choices, plan["review"], guard)
        files = {
            GRADES[stage]: sha(_load(GRADES[stage])),
            "owner/selection.json": _write("owner/selection.json", encode(choices)),
            "owner/prompts.json": _write("owner/prompts.json", encode(prompts)),
        }
        return {"files": files, "aggregate": {
            "situation_grades": len(grades["situations"]), "donor_pairs": len(choices) * 2,
            "kind": grades["reviewer"]["kind"],
        }}
    groups = _generated(jobs)
    if stage == "blind":
        packet = review.replies(key, scenes, groups)
        checksum = _write("blind/replies.json", blind.pack_bytes(packet))
        return {
            "files": {"blind/replies.json": checksum},
            "aggregate": {"answers": len(packet["items"]), "hidden_repeats": len(scenes)},
        }
    check(stage == "score", "Unknown CPU stage")
    check(
        blind.pack_bytes(review.replies(key, scenes, groups)) == _load("blind/replies.json"),
        "Candidate assignment drift",
    )
    choices = _value("owner/selection.json")
    result = review.score(key, scenes, choices, groups, _assessment(True))
    return {"files": {}, "aggregate": result}


def _source(stage, jobs):
    return jobs[REPEATS[stage]].all() if stage in REPEATS else None


def _evidence(stage, job, jobs, native):
    check(job.count == LIMIT[stage], "Missing blocks")
    if stage in GENERATION:
        result = decoder.evidence(job.all(), _panels(), native, stage.startswith("commands"), _source(stage, jobs))
        return {"files": {}, "aggregate": result}
    record = job.read(0)
    check(set(record["files"]) == set(FILES.get(stage, ())), "File inventory drift")
    for name, expected in record["files"].items():
        check(sha(_load(name)) == expected, "Changed private file")
    return record


def _admit(stage, manifest, identity, native):
    previous = {}
    jobs = {}
    for name, limit in LIMIT.items():
        if name == "commands":
            check(jobs["score"].read(0)["aggregate"]["allow_commands"] is True, "Action screen failed")
        assessment = sha(_load(GRADES[name])) if name in GRADES else None
        if name in GRADES:
            _assessment(name == "seal")
        binding = digest({
            "study": "P108", "manifest": manifest, "runtime": identity, "stage": name,
            "previous": previous, "assessment": assessment,
        })
        path = ROOT / "journal" / name
        if path.exists():
            precedent._private(path)
        job = store.Journal(path, binding, limit)
        if name == stage:
            check(not receipt(name).exists() and job.state != "failed", "Closed or failed stage")
            return jobs, job, previous, assessment
        raw = committed(receipt(name))
        proof = blind.parse(raw)
        check(
            proof["study"] == "P108" and proof["stage"] == name and proof["passed"] is True
            and proof["manifest"] == manifest and proof["runtime"] == identity and proof["scope"] == binding
            and proof["previous"] == previous and job.state == "complete" and not job.pending
            and job.summary() == proof["journal"] and proof["evidence"] == _evidence(name, job, jobs, native),
            "Changed prerequisite",
        )
        jobs[name] = job
        previous[name] = sha(raw)
    raise ValueError("Unexpected stage")


def _record(stage, job, jobs, plan, guard, scripts, assessment):
    if job.count == job.limit:
        return
    if stage not in GENERATION:
        value = _cpu(stage, plan, job.binding, jobs, guard)
        if stage in GRADES:
            check(value["files"][GRADES[stage]] == assessment, "Assessment changed during stage")
        job.put(value)
        return
    order = decoder.REPLAY if stage in REPEATS else tuple(range(7))
    indices = order[job.count:job.count + scripts]
    result = decoder.generate(
        _panels(), indices, plan["generator"]["native"], guard, stage.startswith("commands"), _source(stage, jobs),
    )
    for group in result:
        guard()
        check(group["scene"] == order[job.count], "Unexpected generation order")
        job.put(group)


def _failure(error):
    return {
        "kind": type(error).__name__,
        "frames": [
            [Path(f.filename).name, f.lineno] for f in traceback.extract_tb(error.__traceback__)
            if "reasoning_transfer" in f.filename
        ],
    }


def run(stage, until, scripts):
    guard = store.Guard(store.deadline(until) - 3)
    guard()
    plan, manifest = contract()
    identity = runtime._identity()
    native = plan["generator"]["native"]
    jobs, job, previous, assessment = _admit(stage, manifest, identity, native)
    if job.state == "partial":
        reserved = store.reserve_seconds(guard.left(), 1800)
        job.begin(reserved)
        try:
            with guard.bounded(reserved):
                _record(stage, job, jobs, plan, guard, scripts, assessment)
                guard()
                if job.count == job.limit:
                    _evidence(stage, job, jobs, native)
        except Exception as error:
            if precedent._interruption(error):
                return {"stage": stage, "state": "interrupted", "passed": False, "failure": _failure(error)}
            job.close("failed", reserved, store.rss())
            return {"stage": stage, "state": "failed", "passed": False, "failure": _failure(error)}
        state = "complete" if job.count == job.limit else "partial"
        elapsed = max(1, min(reserved, math.ceil(time.monotonic() - guard.start)))
        job.close(state, elapsed, store.rss())
        if state == "partial":
            return {"stage": stage, "state": state, "scripts": job.count, "passed": False}
    guard()
    evidence = _evidence(stage, job, jobs, native)
    check(contract()[1] == manifest and runtime._identity() == identity, "Source or runtime drift")
    check({name: sha(committed(receipt(name))) for name in previous} == previous, "Receipt drift")
    for name, prior in jobs.items():
        _evidence(name, prior, jobs, native)
    result = {
        "study": "P108", "stage": stage, "scope": job.binding, "manifest": manifest, "runtime": identity,
        "previous": previous, "journal": job.summary(), "evidence": evidence, "passed": True,
        "utc": store.timestamp(), "train_only": True, "promotion": False, "deployment": False,
    }
    guard()
    save(receipt(stage), blind.pack_bytes(result))
    outcome = {"stage": stage, "passed": True, "receipt": str(receipt(stage))}
    if stage in ("score", "veto"):
        outcome["criterion"] = evidence["aggregate"]["allow_commands" if stage == "score" else "teacher_screen_passed"]
    return outcome


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("stage", choices=("preflight", *LIMIT))
    parser.add_argument("--until", help="Absolute UTC deadline YYYY-MM-DDTHH:MM:SSZ")
    parser.add_argument("--scripts", type=int, help="Maximum complete script groups per generation invocation")
    args = parser.parse_args(argv)
    check(
        (args.stage == "preflight") == (args.until is None)
        and (args.scripts is None or (args.stage in GENERATION and 1 <= args.scripts <= LIMIT[args.stage])),
        "Incompatible options",
    )
    check(sys.platform == "darwin", "Local Apple runtime only")
    runtime.configure()
    sys.path[:0] = [str(Path(p).absolute()) for p in runtime.LIBS]
    if args.stage == "preflight":
        contract()
        return data.original.preflight() | {"study": "P108"}
    with exclusive():
        return run(args.stage, args.until, args.scripts or 7)


if __name__ == "__main__":
    try:
        outcome = main()
    except Exception as exc:
        outcome = {"passed": False, "failure": _failure(exc)}
    print(encode(outcome).decode("ascii"), flush=True)
    raise SystemExit(0 if outcome.get("passed", outcome.get("complete", False)) else 1)
