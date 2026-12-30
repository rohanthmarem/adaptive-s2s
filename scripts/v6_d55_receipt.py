import argparse

from scripts.decode_d55 import OUTPUT, PLAN, digest, read, registration, require
from scripts.decode_d55.audit import interrupted, replay
from scripts.decode_d55.guard import preceding, read_stage
from scripts.decode_d55.inventory import schedule
from scripts.v6_d51_receipt import publish

ASSIGNMENT = "7afccd0fef9770f5a05cb7ad5fba60498b592452cf069cf1aecdf6b090dc04dc"
STOP_GUARD = "b23e31165f59b711fb587e0cd50007ff6f17cf48221c687797cea22f8d6fd4f2"
STOP_RECEIPT = "261f145e610aaa71624c71b38a1729cfaa51af2b02f44b34d91f7b529d00d528"


def project(blocks, stop, error, arm):
    require(
        len(blocks) == 3
        and all(n == 8 and 0 < peak <= 6144 * 2**20 for n, peak in blocks)
        and stop["incomplete"] is True
        and stop["review"] is False
        and stop["pending"] == 1
        and stop["paired"] == 1
        and stop["completed"] == 2
        and 0 < stop["peak"] <= 6144 * 2**20,
        "Unexpected interruption boundary",
    )
    require(
        error["status"] == "stopped"
        and error["error"] == "Rejected"
        and error["trace"][-2:] == [["decode_d48_lane.py", 103], ["common.py", 24]]
        and arm in ("stock", "shadow"),
        "Unexpected stop location",
    )
    complete = sum(n for n, _ in blocks) + stop["completed"]
    return {
        "study": "D55",
        "incomplete": True,
        "review": False,
        "measured_speed_claim": False,
        "playback": False,
        "draft_verifier_run": False,
        "scheduled_pairs": 16,
        "scheduled_turns": 32,
        "completed_pairs": complete // 2,
        "completed_turns": complete,
        "completed_blocks": len(blocks),
        "interrupted_arm": arm,
        "interrupted_block": 4,
        "interruption": "asr_queue_full",
        "reserved_packet_limit": 4,
        "peak_combined_bytes": max(stop["peak"], *(peak for _, peak in blocks)),
    }


def audit():
    plan = registration()
    root = OUTPUT / "block4"
    previous, rows = preceding("block4", ASSIGNMENT)
    guard = read(root / "guard.json")
    error = read(root / "receipt.json")
    require(
        digest(root / "guard.json") == STOP_GUARD
        and digest(root / "receipt.json") == STOP_RECEIPT
        and error["admission"] == digest(root / "admission.json")
        and error["plan"] == plan
        and guard["previous"] == previous
        and not (OUTPUT / "verify").exists(),
        "Stop identity",
    )
    blocks = []
    for i in range(1, 4):
        stage = f"block{i}"
        prior = "inventory" if i == 1 else f"block{i - 1}"
        record, resources = read_stage(
            stage, digest(OUTPUT / prior / "guard.json"), ASSIGNMENT
        )
        turns = replay(stage, plan, ASSIGNMENT, rows, record["data"])
        blocks.append((len(turns), resources["combined"]))
    stop = interrupted("block4", ASSIGNMENT)
    _, arm = schedule(rows, 4)[stop["completed"]]
    return project(blocks, stop, error, arm) | {
        "plan_sha256": plan,
        "assignment_sha256": ASSIGNMENT,
        "stop_guard_sha256": STOP_GUARD,
        "stop_receipt_sha256": STOP_RECEIPT,
        "journal_sha256": stop["last_seal"],
    }


def main():
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("action", choices=("export", "verify"))
    print(
        publish(
            PLAN.with_name("interrupted.json"),
            audit(),
            create=cli.parse_args().action == "export",
        )
    )


if __name__ == "__main__":
    main()
