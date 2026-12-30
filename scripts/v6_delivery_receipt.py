import argparse
import hashlib
import json
import math
from pathlib import Path


FOLDER = Path("experiments/decode/sentence_preview_b")
SOURCE = Path("out/decode/sentence_preview_b/t4.json")
RECEIPT = "9a8da1630b2a55ca802c3826f322f26c046427a529133ebf79dea2cc20ede3c9"
PLAN = "ff4e1d02219d54e46b8095b8ce86381c365d815151ddb26e79a8e42041959093"
ORIGINAL = "67cf33236e3777a2ac9dc17d516b49f46b264751c193f8e8823ea1fd11e41bde"
MODES = ("whole", "split", "preview")


def require(value):
    if not value:
        raise ValueError("Inconsistent D39B receipt")


def pinned(path, expected):
    require(path.resolve() == path.absolute() and path.is_file())
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected)
    return json.loads(raw)


def measure(data, key, *, signed=False):
    value = data[key]
    require(type(value) in (int, float) and math.isfinite(value) and (signed or value >= 0))
    return value


def metric(data, n, key, *, signed=False):
    require(data["n"] == n)
    return measure(data, key, signed=signed)


def project(summary):
    status = {"accepted": 8, "incomplete": 3, "repeated_trigram": 1}
    require(summary["trials"] == 36 and summary["triples"] == summary["proposed"] == 12
            and summary["matched_with_overlap"] == 8 and not summary["failures"]
            and summary["accepted_without_offer"] == 0 and summary["observed_playback"] is False
            and summary["promote"] is False and summary["status"] == dict.fromkeys(MODES, status)
            and summary["discarded"] == {"incomplete": 3, "repeated_trigram": 1})
    matches = summary["matched_accepted"]
    require(isinstance(matches, list) and len(matches) == len(set(matches)) == 8 and 0 in matches
            and all(type(index) is int and 0 <= index < 12 for index in matches))
    accepted = summary["paired"]["all_accepted"]
    modes = {}
    for mode in MODES:
        row, cost = accepted[mode], summary["cost_all_attempts"][mode]
        require(cost["n"] == 12)
        modes[mode] = {
            "ready_ms": [metric(row["first_nonzero_ms"], 8, k) for k in ("p50", "p95")],
            "projected_stall_ms": [metric(row["projected_stall_ms"], 8, k) for k in ("p50", "p95")],
            "overlap_p50_ms": metric(row["overlap_ms"], 8, "p50"),
            "all_wall_ms": metric(cost["wall_ms"], 12, "total"),
            "all_process_cpu_ms": metric(cost["process_cpu_ms"], 12, "total"),
            "all_decision_ms": metric(cost["decision_ms"], 12, "total"),
            "tts_ms": measure(cost, "tts_ms"),
            "discarded_tts_ms": measure(cost, "discarded_tts_ms"),
            "native_calls": measure(cost, "native_calls"),
            "discarded_calls": measure(cost, "discarded_native_calls"),
        }
    paired = {}
    for key in ("split_minus_whole", "preview_minus_whole", "preview_minus_split"):
        row = accepted[key]
        earlier = measure(row, "earlier")
        stalls = measure(row, "extra_stalls")
        require(earlier <= 8 and stalls <= 8)
        paired[key] = {
            "earlier": earlier, "extra_projected_stalls": stalls,
            "ready_p50_ms": metric(row["first_nonzero_ms"], 8, "p50", signed=True),
            "ready_worst_ms": metric(row["first_nonzero_ms"], 8, "max", signed=True),
            "cpu_p50_ms": metric(row["process_cpu_ms"], 8, "p50", signed=True),
            "decision_p50_ms": metric(row["decision_ms"], 8, "p50", signed=True),
            "without_first_ready_p50_ms": metric(
                summary["paired"]["without_first_triple"][key]["first_nonzero_ms"], 7, "p50", signed=True,
            ),
        }
    return {
        "study": "D39B", "device": "t4", "receipt_sha256": RECEIPT,
        "plan_sha256": PLAN, "original_plan_sha256": ORIGINAL, "origin": "fresh_stream_start",
        "trials": 36, "per_mode": status, "matched_accepted": len(matches), "matched_with_overlap": 8,
        "offered": 12, "observed_playback": False, "promotion": False, "modes": modes, "paired": paired,
    }


def aggregate():
    plan = pinned(FOLDER / "plan.json", PLAN)
    receipt = pinned(SOURCE, RECEIPT)
    evaluation = receipt["evaluation"]
    worker = evaluation["worker"]
    result = worker["result"]
    require(receipt["study"] == plan["study"] == "D39B" and receipt["protocol"] == PLAN
            and receipt["original_failure"] == plan["original_failure"]["controller"]
            and evaluation["protocol"] == plan["pins"]["experiments/decode/sentence_preview/plan.json"] == ORIGINAL
            and evaluation["controller"]["success"] is True and evaluation["controller"]["source"] == worker["source"]
            and evaluation["study"] == result["study"] == "D39" and evaluation["device"] == "t4"
            and result["device"] == "t4_singleton_preloaded" and result["timing_evidence"] is True
            and result["scope"] == "P40_exposed_development_context" and result["origin"] == "fresh_stream_start"
            and len(evaluation["attempts"]) == worker["requests"] == 36)
    return (json.dumps(project(result["summary"]), indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("action", choices=("export", "verify"))
    args = parser.parse_args()
    raw = aggregate()
    path = FOLDER / "summary.json"
    require(path.resolve() == path.absolute())
    if args.action == "export" and not path.exists():
        with path.open("xb") as stream:
            stream.write(raw)
    require(path.read_bytes() == raw)
    print(hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
