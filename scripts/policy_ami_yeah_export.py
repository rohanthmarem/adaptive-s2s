from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import signal
import sys
import time
import unittest
from pathlib import Path

from scripts import policy_ami_yeah as study
from scripts import policy_ami_yeah_continuation as c1
from scripts import policy_ami_yeah_guard as guard
from scripts import policy_ami_yeah_run as runner
from scripts.policy_ami_yeah import floor, require

NAME = "P31-D1-S1"
REGISTRATION = "c406560bbad9a2b2356461f8284c92f8ed0ad25c"
PLAN = runner.DIRECTORY / "directional_storage.json"
PROPOSAL = runner.DIRECTORY / "deep_voice_proposal.json"
DIRECTION = runner.DIRECTORY / "deep_voice_direction.json"
DEST = study.OUT / "d1"
INDEX = DEST / "windows.jsonl"
LIMITS = {
    "checks": (180, 90, 8),
    "accept": (1536, 120, 9),
    "inventory": (320, 180, 9),
    "probe": (5120, 240, 11),
    "stem": (3072, 600, 11),
    "context": (5120, 1800, 11),
    "validate": (384, 300, 9),
    "oracle": (5120, 480, 11),
}
BULK = ("stem", "context")
TESTS = ("inventory", "export", "directional")
FILES = [PLAN, *(f"scripts/policy_ami_yeah_{f}.py" for f in (*TESTS, "blocks")),
         *(f"tests/test_policy_ami_yeah_{f}.py" for f in TESTS)]


def environment():
    os.environ.update(CUDA_VISIBLE_DEVICES="", PYTORCH_ENABLE_MPS_FALLBACK="0",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false")


def clean(modules):
    require(not {"torch", "numpy", "mlx", "transformers", "onnxruntime"}.intersection(modules), "early imports")


def sources(freeze, policy):
    pins = runner.committed(freeze, FILES)
    runner.committed(REGISTRATION, [PLAN])
    plan = json.loads(PLAN.read_bytes())
    versions = plan["inherits"]
    require(plan["id"] == NAME and plan["limits_mib_seconds_gib"] == {k: list(v) for k, v in LIMITS.items()},
            "changed execution plan")
    pins.update(runner.committed(c1.AUTHORITY, [runner.PERMIT, c1.original.LAUNCHER]))
    require(hashlib.sha256(policy).hexdigest() == pins[str(runner.PERMIT)], "changed admission")
    pins.update(runner.committed(versions["proposal"], [PROPOSAL]))
    pins.update(runner.committed(versions["directional"], [DIRECTION]))
    pins.update(runner.committed(c1.original.HEADERS, [c1.MONITOR]))
    pins.update(runner.committed(versions["headers"], [runner.DIRECTORY / "headers.json"]))
    pins.update(runner.committed(versions["c1_permit"], [c1.CONFIG, c1.SOURCE, c1.TEST]))
    pins.update(runner.committed(versions["c1_tests"], [runner.DIRECTORY / "checks.c1.json"]))
    pins.update(runner.committed(versions["c1_seal"], [runner.DIRECTORY / "seal.c1.json"]))
    require(versions["science"] == c1.original.FREEZE and versions["census"] == runner.CENSUS,
            "original analysis changed")
    pins.update(runner.sources(versions["science"]))
    proposal = json.loads(PROPOSAL.read_bytes())
    spec = json.loads(DIRECTION.read_bytes())
    original = proposal["anchors"]["model_and_preprocessing_git_blobs"]
    additional = spec["lineage"]["git_blobs"]
    require(len(original) == 20 and len(additional) == 7 and not set(original).intersection(additional),
            "unexpected pinned sources")
    for name, blob in (original | additional).items():
        path = floor.ROOT / name
        require(path.resolve() == path, "nonlocal source")
        raw = path.read_bytes()
        require(hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() == blob, "changed deep voice pin")
        pins[name] = hashlib.sha256(raw).hexdigest()
    double, fp32 = spec["fidelity"]["precision_artifacts"]
    pins.update(runner.committed(versions["double"], [double]))
    pins.update(runner.committed(versions["directional_fp32"], [fp32]))
    return pins


def verified(previous, current):
    stage = current["stage"]
    prior = previous["stage"]
    require(prior in LIMITS and stage in LIMITS and stage != "checks", "wrong sequence")
    cap, seconds, launch = LIMITS[prior]
    result = previous["result"]
    require(previous["id"] == current["id"] == NAME and previous["ok"] is True
            and previous["freeze"] == current["freeze"] and previous["sources"] == current["sources"]
            and 0 < previous["until"] - previous["from"] <= seconds and previous["stable_seconds"] >= 5
            and previous["minimum_launch_gib"] == launch and previous["minimum_gib"] >= previous["active_gib"] == 7
            and previous["pressure"] == 1 and previous["growth_mib"] == previous["swapouts"] == 0
            and 0 < previous["peak_mib"] < previous["cap_mib"] == cap
            and previous["scans"] >= 2 and previous["host_states"]
            and all(set(row) == {"helpers", "groups"} and not row["groups"] for row in previous["host_states"])
            and not {"stop", "error", "guard_refusal"}.intersection(previous)
            and result["labels_opened"] == [], "ineligible prior run")
    if prior == stage:
        require(stage in BULK and result["complete"] is False and 0 < result.get("count", 0) < result["shards"]
                and re.fullmatch("[0-9a-f]{64}", result["head"]), "no verified resume point")
    else:
        require(tuple(LIMITS).index(stage) == tuple(LIMITS).index(prior) + 1 and result["complete"] is True,
                "missing prior lock")
    if prior == "checks":
        require(result.get("prior_tests") == c1.EXPECTED
                and result.get("directional_tests") == json.loads(PLAN.read_bytes())["new_tests"],
                "missing synthetic coverage")
    if prior == "accept":
        require(result.get("accepted") is True, "unapproved precision contract")


def predecessor(proof, previous, current):
    require(re.fullmatch(r"[a-z]+\.[a-z0-9_]+", previous), "invalid receipt name")
    path = runner.DIRECTORY / f"{previous}.json"
    digest = runner.committed(proof, [path])[str(path)]
    local = DEST / path.name
    require(local.is_file() and not local.is_symlink() and floor.digest(local) == digest, "changed private receipt")
    old = json.loads(path.read_bytes())
    require(previous == f"{old['stage']}.{old['attempt']}", "receipt misidentified")
    verified(old, current)
    current["previous"] = {"commit": proof, "name": previous, "sha256": digest}
    return old["result"]


def checks():
    original = c1.checks()
    suite = unittest.defaultTestLoader.loadTestsFromNames([f"test_policy_ami_yeah_{name}" for name in TESTS])
    result = unittest.TextTestRunner(failfast=True).run(suite)
    require(result.wasSuccessful() and not result.skipped
            and result.testsRun == json.loads(PLAN.read_bytes())["new_tests"], "failed directional tests")
    return {"prior_tests": original, "directional_tests": result.testsRun}


class Monitor(runner.Monitor):
    def check(self, *args):
        if "guard_refusal" in self.record:
            raise SystemExit(self.record["guard_refusal"])
        try:
            super().check(*args)
            if not self.active and self.record["minimum_gib"] < self.record["minimum_launch_gib"]:
                raise SystemExit("headroom")
        except SystemExit as exc:
            self.record["guard_refusal"] = str(exc)[:120]
            raise


def inspect_export():
    from scripts import policy_ami_yeah_blocks as blocks
    from scripts import policy_ami_yeah_inventory as inventory

    rows, _, _, panels, summary = inventory.cohort()
    shards = list(blocks.layout(panels))
    schedule = blocks.schedule(shards)
    return rows, panels, shards, {"schedule": schedule, "support": summary}


def inventory_stage(accepted):
    from scripts import policy_ami_yeah_blocks as blocks
    from scripts import policy_ami_yeah_inventory as inventory

    require(not os.path.lexists(INDEX), "already inventoried")
    rows, panels, _, info = inspect_export()
    blocks.ensure_space(DEST, info["schedule"]["projected_bytes"])
    digests, pcm = inventory.scan(rows, panels, inventory.spectrum)
    require(pcm["bytes"] == 2560 * info["schedule"]["ticks"]
            and pcm["aligned_frames"] == 4 * info["schedule"]["ticks"] - pcm["windows"], "incomplete PCM")
    manifest = inventory.save_manifest(INDEX, panels, digests)
    blueprint = {**info, "manifest_sha256": manifest, "pcm": pcm, "model": accepted["model"]}
    return {"blueprint": blueprint}


def verify_inputs(blueprint, rescan):
    from scripts import policy_ami_yeah_inventory as inventory

    rows, panels, shards, info = inspect_export()
    require(all(blueprint[k] == value for k, value in info.items()), "changed inventory")
    digests = inventory.load_manifest(INDEX, panels, blueprint["manifest_sha256"])
    if rescan:
        current, evidence = inventory.scan(rows, panels, inventory.spectrum)
        require(current == digests and evidence == blueprint["pcm"], "changed audio or alignment")
    return rows, shards, digests


def chain_root(stage, record, prior):
    evidence = {key: prior[key] for key in ("blueprint", "probe")}
    if stage == "context":
        evidence["stem"] = prior["stem"]
    return floor.sha(floor.line([NAME, stage, record["freeze"], evidence]))


def validate_chain(stage, record, prior, shards, chosen):
    from scripts import policy_ami_yeah_blocks as blocks

    root = chain_root(stage, record, prior)
    head = prior[stage]
    blocks.prefix(DEST / stage, stage, shards, root, chosen, len(shards), head)


def bulk(stage, prior, record, monitor, rows, shards, digests, chosen):
    from scripts import policy_ami_yeah_blocks as blocks
    from scripts import policy_ami_yeah_directional as network

    directory = DEST / stage
    root = chain_root(stage, record, prior)
    if prior["complete"]:
        directory.mkdir(mode=0o700)
        count, parent = 0, root
    else:
        require(prior["shards"] == len(shards), "changed shard count")
        count, parent = prior["count"], prior["head"]
    blocks.prefix(directory, stage, shards, root, chosen, count, parent)
    stop = min(len(shards), count + record["requested_shards"])
    pending = DEST / f"{stage}.{record['attempt']}.pending"
    pending.mkdir(mode=0o700)
    start = time.monotonic()
    backend = network.backend(stage)
    module = backend if stage == "stem" else backend[0]
    require(network.parameter_hash(module) == prior["probe"][stage], "incompatible export weights")
    loaded = time.monotonic() - start
    timings = []
    record["verified_prefix"] = {"count": count, "head": parent}
    for shard in shards[count:stop]:
        monitor.check()
        if timings and record["until"] - time.time() < max(15, 3 * max(timings)):
            break
        record["current_shard"] = shard.number
        start = time.monotonic()
        if stage == "stem":
            arrays, evidence = network.stem(backend, rows, shard, digests)
        else:
            arrays, evidence = network.context(backend, DEST / "stem", shard, chosen)
        monitor.check()
        parent = blocks.publish(directory, pending, stage, shard, root, parent, chosen, arrays, evidence)
        del arrays, evidence
        timings.append(time.monotonic() - start)
        record["verified_prefix"] = {"count": shard.number + 1, "head": parent}
        record.pop("current_shard")
    require(network.parameter_hash(module) == prior["probe"][stage], "export weights changed")
    done = record["verified_prefix"]["count"]
    require(done > count, "no completed shard")
    report = {"blueprint": prior["blueprint"], "probe": prior["probe"], "count": done, "shards": len(shards),
              "head": parent, "complete": done == len(shards), "start_shard": count,
              "load_seconds": loaded, "shard_seconds": timings, "ticks": sum(s.ticks for s in shards[count:done]),
              "windows": sum(len(s.rows) for s in shards[count:done]), "private_bytes": blocks.ensure_space(DEST, 0)}
    if stage == "context":
        report["stem"] = prior["stem"]
    if report["complete"]:
        report[stage] = parent
    return report


def dispatch(stage, prior, record, monitor):
    if stage == "checks":
        return checks()
    if stage == "inventory":
        return inventory_stage(prior)
    if stage != "validate":
        from scripts import policy_ami_yeah_directional as network

        model = network.accepted()
        if stage == "accept":
            return {"accepted": True, "model": model}
        require(model == prior["blueprint"]["model"], "changed network fingerprint")
    if stage == "probe":
        return {"blueprint": prior["blueprint"], "probe": network.probe(monitor)}
    rows, shards, digests = verify_inputs(prior["blueprint"], stage == "validate")
    chosen = set(prior["blueprint"]["schedule"]["oracle"])
    if stage != "stem":
        validate_chain("stem", record, prior, shards, chosen)
    if stage in BULK:
        return bulk(stage, prior, record, monitor, rows, shards, digests, chosen)
    validate_chain("context", record, prior, shards, chosen)
    fixed = {key: prior[key] for key in ("blueprint", "probe", "stem", "context")}
    if stage == "validate":
        return {**fixed, "verified": True}
    require(stage == "oracle" and prior["verified"] is True, "no independent blind verification")
    return {**fixed, "replay": network.oracle(DEST, rows, shards, digests, chosen, monitor, prior["probe"])}


def run(stage, freeze, attempt, start, end, proof=None, previous=None, shards=None):
    cap, limit, launch = LIMITS[stage]
    require(sys.platform == "darwin" and Path.cwd() == floor.ROOT, "Mac CPU only")
    require(start <= time.time() < end - 10 and end - start <= limit, "outside window")
    require(re.fullmatch("[a-z0-9_]{1,32}", attempt), "invalid attempt")
    require(bool(proof) == bool(previous) == (stage != "checks"), "need one committed prerequisite")
    require((shards is not None) == (stage in BULK) and (shards is None or 1 <= shards <= 316), "shard count")
    clean(sys.modules)
    raw = runner.PERMIT.read_bytes()
    policy = json.loads(raw)
    require(policy["revision"] == "host9" and not policy["remote_groups"] and "remote_parent" not in policy,
            "changed controller admission")
    require(DEST.resolve() == DEST, "invalid output location")
    DEST.mkdir(mode=0o700, exist_ok=True)
    path = DEST / f"{stage}.{attempt}.json"
    record = {"id": NAME, "stage": stage, "attempt": attempt, "freeze": freeze,
              "from": start, "until": end, "started": guard.now(), "ok": False,
              "cap_mib": cap, "minimum_launch_gib": launch, "active_gib": 7, "requested_shards": shards}
    try:
        with (study.OUT / "study.lock").open("a") as lock, c1.capture(path, record):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            monitor = Monitor(cap, end, record, policy)
            monitor.synthetic_allowance = stage == "checks"
            monitor.usage = c1.Probe(monitor.usage, record)
            environment()
            monitor.ready()
            signal.signal(signal.SIGALRM, monitor.check)
            try:
                signal.setitimer(signal.ITIMER_REAL, 0.08, 0.08)
                record["sources"] = sources(freeze, raw)
                prior = predecessor(proof, previous, record) if proof else {}
                result = dispatch(stage, prior, record, monitor)
                require(not {"mlx", "onnxruntime"}.intersection(sys.modules), "unexpected accelerator library")
                if stage in ("checks", "inventory", "validate"):
                    require(not {"torch", "transformers"}.intersection(sys.modules), "unexpected model import")
                require(record["sources"] == sources(freeze, raw), "changed sources during export")
                monitor.next_scan = 0
                monitor.check()
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
            result.setdefault("complete", True)
            record.update(ok=True, result={**result, "labels_opened": []})
    finally:
        summary = {k: v for k, v in record.items() if k not in ("sources", "last_location", "result")}
        if record["ok"]:
            summary["result"] = record["result"]
        else:
            summary["last_location"] = record.get("last_location")
        print(floor.line(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=LIMITS)
    parser.add_argument("--freeze", required=True)
    parser.add_argument("--attempt", required=True)
    parser.add_argument("--start", type=guard.utc, required=True)
    parser.add_argument("--end", type=guard.utc, required=True)
    parser.add_argument("--proof")
    parser.add_argument("--previous")
    parser.add_argument("--shards", type=int)
    run(**vars(parser.parse_args()))
