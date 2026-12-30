import argparse
import sys
import time
from pathlib import Path

from scripts import reasoning_softprefix_lock as old


PLAN = Path("experiments/reasoning/donor_plan.json")
PIN = "6bb149345925055a8700743e338fa7ae8fba951337026c9917d142121b497e30"
LOCK = PLAN.with_name("donor_sources.json")
OUTPUT = PLAN.with_name("donor_result.json")


def sources():
    from scripts.reasoning_replay_common import read

    plan = read(PLAN, old.committed(PLAN, PIN))
    anchor = old.committed(LOCK)
    pins = read(LOCK, anchor)
    old.require(pins["study"] == plan["study"] == "P112" and pins["plan"] == PIN
                and set(pins["files"]) == set(plan["sources"]), "Incomplete P112 lock")
    for path, sha in pins["files"].items():
        old.require(old.committed(Path(path)) == sha, "Unsealed P112 source")
    return plan, anchor


def verified(plan, replay, lock):
    spec = plan["provenance"]
    old.require(lock.PLAN_SHA == spec["replay_plan_sha256"]
                and lock.plan()["original"]["pins"]["stop"] == spec["original_stop_sha256"]
                and tuple(spec["prerequisites"]) == lock.CHAIN, "Different recovery protocol")
    anchor = lock.sources()
    proof = lock.read("reverified")
    grade = lock.read("result")
    old.require(proof == replay.grade_proof(grade) and proof["match"] is True
                and proof["original_protocol_completed"] is False, "No committed recovery grade and recheck")
    identity = replay.identity()
    chain = [[stage, old.committed(lock.record(stage))] for stage in lock.CHAIN]
    old.require(identity["study"] == "P111" and identity["plan"] == lock.PLAN_SHA
                and chain[0][1] == anchor and identity["chain"] == chain
                and identity["promotion"] is False and identity["research_only"] is True
                and identity["scientific_gate"] is grade["gate"]["all_pass"], "Changed recovery identity")
    receipts = dict(chain)
    check = lock.read("verified")
    old.require(check["owner_verified"] == receipts["predictions"]
                and check["independent"] == receipts["independent"]
                and set(check["independent_checks"]) == set(plan["inputs"]["arms"]), "Missing arm verification")
    return identity, grade, check["independent_checks"]


def consume(plan, replay, lock, grade, checks):
    from scripts import reasoning_donor_metrics as metrics
    from scripts import reasoning_softprefix_data as data
    from scripts import reasoning_softprefix_score as score

    old.require(tuple(plan["inputs"]["arms"]) == metrics.ARMS and plan["metrics"]["margin"] == metrics.EPS
                and tuple(plan["metrics"]["order"]) == metrics.CELLS, "Different scoring plan")
    panel = data.inventory()["test"]
    files = old.read("inputs")["files"]
    observed, proxy, language, fixed = (
        data.load_input(name + ".npz", files)
        for name in ("test_features", "test_proxy", "test_language", "fixed_swap")
    )
    data.validate_swap(panel, observed, language, fixed)
    d = metrics.design(panel, data.swapped_order(panel["pairs"]), observed, proxy, language, fixed, plan["census"])
    predictions = lock.read("predictions")
    original, repeated = {}, {}
    for arm in metrics.ARMS:
        a = score.unpack(replay.p97.JOB, predictions, arm, "prediction")
        b = score.unpack(lock.JOB, predictions, arm, "replay")
        old.require(score.compare_outputs(a, b) == checks[arm]["score_max_abs"], "Changed parity check")
        original[arm], repeated[arm] = a["scores"], b["scores"]
    result = metrics.diagnostic(d, original, repeated)
    metrics.reconcile(result, grade["results"])
    return result


def run():
    old.require_local(OUTPUT)
    old.require(not OUTPUT.exists(), "P112 is create-only")
    plan, anchor = sources()
    from scripts import reasoning_replay as replay
    from scripts import reasoning_replay_lock as lock

    identity, grade, checks = verified(plan, replay, lock)
    report = consume(plan, replay, lock, grade, checks)
    old.require(verified(plan, replay, lock)[0] == identity and sources() == (plan, anchor),
                "Changed provenance during diagnostic")
    payload = {
        "study": "P112", "schema": plan["schema"], "utc": old.now(), "plan": PIN, "sources": anchor,
        "prior_failure": plan["prior_failure"], "p111_identity": old.fingerprint(identity),
        "p111_chain": dict(identity["chain"]), "p111_scientific_gate": identity["scientific_gate"],
        "promotion": False, "research_only": True, "role": plan["role"], "census": plan["census"],
        "scope": plan["metrics"]["scope"], "results": report,
    }
    old.encoded(payload)
    old.write(OUTPUT, payload)
    print("P112", old.digest(OUTPUT), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", required=True)
    parser.add_argument("--until", required=True)
    parser.add_argument("--blocked", action="append", default=[])
    args = parser.parse_args()
    old.one_thread()
    from scripts.reasoning_softprefix import window

    until = window(args.start, args.until, args.blocked, time.time())
    with old.host_guard(until):
        run()


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("P112 stopped", type(error).__name__, file=sys.stderr)
        sys.exit(1)
