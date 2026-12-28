from __future__ import annotations

import json
import sys
import unittest
from datetime import UTC, datetime

from .guard import Guard, reject, require_window


def write(path, data):
    encoded = json.dumps(data, indent=2, sort_keys=True, allow_nan=False)
    if json.loads(encoded) != data:
        raise ValueError("Non-roundtrippable aggregate")
    with path.open("x") as f:
        f.write(encoded + "\n")


def main():
    require_window()
    sys.addaudithook(reject)
    guard = Guard()
    guard.start()
    from . import analysis, evidence, test_analysis

    started = datetime.now(UTC).isoformat()
    protocol = evidence.ROOT / "analysis.json"
    path = evidence.ROOT / "aggregate.json"
    inputs = [protocol, *sorted(evidence.SOURCE.glob("*.py"))]
    files = {str(p): evidence.sha(p) for p in inputs}
    if path.exists():
        raise FileExistsError(path.name)
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_analysis)
    result = unittest.TextTestRunner().run(suite)
    evidence.require(result.wasSuccessful() and result.testsRun == 5 and not result.skipped, "Incomplete checks")
    guard.check()
    data, launches = evidence.records(guard.check)
    guard.check()
    aggregate = analysis.aggregate(data)
    evidence.require(files == {str(p): evidence.sha(p) for p in inputs}, "Changed analysis")
    payload = {
        "inputs_git_blob": evidence.FILES, "analysis_sha256": files, "tests": result.testsRun,
        "started_utc": started, "primary_decision": None, "selection": None,
        "classification": "secondary_partial_descriptive_only", "workers": launches,
        "order": {
            "wheel_before_shared": 36, "wheel_before_native": 18, "native_before_shared": 18,
            "shared_before_wheel": 0, "shared_before_native": 0, "missing_native_B": 18,
            "reversed_order_observed": False, "order_effect_identifiable": False,
        },
        "extra_thread": {
            "observed": 27, "expected": 26, "mode": 1, "native_B_windows": 0,
            "counter": "whole_process_proc_pidinfo", "thread_ids_or_names_observed": False, "owner": None,
        },
        **aggregate,
    }
    write(path, payload)
    evidence.require(json.loads(path.read_bytes()) == payload, "Changed aggregate")
    digest = evidence.sha(path)
    record = guard.finish()
    write(evidence.ROOT / "receipt.json", {
        "aggregate_sha256": digest, "guard": record, "end_utc": datetime.now(UTC).isoformat(),
    })
    print("verified", digest, record)
    for name, s in payload["summaries"].items():
        print(name, s["windows"], s["endpoints"], s["ms"]["endpoint"], s["ms"]["cpu"], s["thread_histogram"])
        if name in ("wheel", "shared", "native_A"):
            print(
                name, {k: s["counts"][k] for k in ("ref", "edits", "insertions", "deletions", "substitutions")},
                {k: s[k] for k in ("blocked_over_32ms", "abandoned", "draining", "fallback", "unretired",
                                    "bad_captures", "incomplete_audio", "status", "updates", "pending_samples")},
            )
            print(name, {k: s["ms"][k] for k in ("align", "flush", "queue", "last_voice")})
    for record in launches:
        print(record["arm"], record["block"], record.get("startup"), record["cpu_s"], record["wall_s"])
    for key, pair in payload["pairs"].items():
        changed = {k: n for k, n in pair["disagreement"].items() if n}
        print(key, changed, pair["delta_ms"], pair["paired_endpoint_ms"], pair["over_32ms_slower"])
    for name in ("native_A", "shared_A", "shared"):
        print(name, payload["summaries"][name]["components_at_endpoint_quantiles_ms"])
        phases = payload["summaries"][name]["stages_per_update"]
        for phase, costs in phases.items():
            print(name, phase, {
                graph: [v["calls"], v["wall_ms"]["p95"], v["wall_ms"]["sum"], v["cpu_ms"]["sum"]]
                for graph, v in costs["stages"].items()
            })


if __name__ == "__main__":
    main()
