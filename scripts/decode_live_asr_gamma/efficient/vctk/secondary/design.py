from __future__ import annotations

import argparse
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from .. import source as s
from .limits import PLAN, ROOT, SPEC, live_limits

CODE = Path("scripts/decode_live_asr_gamma/efficient/vctk/secondary")
REGISTRATION = ROOT / "registration.json"
ATTEMPT = ROOT / "attempt.json"
SEAL = ROOT / "implementation.json"
FAILURE = ROOT / "interruption.json"
FINISH = ROOT / "completion.json"
RESULT = ROOT / "secondary.json"
PRIVATE = s.PRIVATE / "secondary"
PRIOR = s.ROOT / "interrupted_observations.json"
PREVIOUS = s.ROOT / "implementation.json"
PANEL = s.ROOT / "panel.json"
EXCLUDE = frozenset(SPEC["sensitivity"]["excluded_speakers"])


def batch(block, arm):
    return ROOT / "batches" / f"{block}_{arm}.json"


def observations(block, arm):
    return PRIVATE / f"{block}_{arm}.jsonl"


def assert_empty():
    paths = [ATTEMPT, SEAL, FAILURE, FINISH, RESULT, ROOT / "batches", PRIVATE]
    if any(p.exists() for p in paths):
        raise FileExistsError("Preserve the only secondary attempt")


def panel_counts(rows):
    return {
        "speakers": len({r["team"] for r in rows}),
        "paired_recordings": len(rows),
        "ref_words_per_arm": sum(r["ref"] for r in rows),
        "frames_per_arm": sum((r["stop"] + 511) // 512 for r in rows),
        "samples_per_arm": sum(r["stop"] for r in rows),
        "source_ids_sha256": s.sha("\n".join(r["id"] for r in rows).encode()),
        "groups": dict(Counter(f"{r['block']}_{r['kind']}_{r['channel']}" for r in rows)),
    }


def panels():
    rows = s.read(PANEL)["rows"]
    exposure = s.read(PRIOR)
    expected = [SPEC["comparison"]["observed_stock"], SPEC["comparison"]["possible_partial_stock"]]
    if (
        [row["id"] for row in rows[:2]] != expected
        or [exposure["observation"]["id"], exposure["possible_partial_input"]] != expected
        or {row["team"] for row in rows[:2]} != EXCLUDE
    ):
        raise ValueError("Unaccounted original exposure")
    retained = [r for r in rows if r["team"] not in EXCLUDE]
    groups = {"comparison": panel_counts(rows), "sensitivity": panel_counts(retained)}
    if any(any(value != SPEC[name][k] for k, value in count.items() if k in SPEC[name])
           for name, count in groups.items()):
        raise ValueError("Unexpected paired cohort counts")
    return groups


def original():
    if (
        s.digest(PRIOR) != SPEC["original_observations_sha256"]
        or s.digest(s.PLAN) != SPEC["original_protocol_sha256"]
        or s.digest(PANEL) != SPEC["original_panel_sha256"]
    ):
        raise ValueError("Changed original registration or disposition")
    history = s.read(PRIOR)
    files = history["scope_sha256"]
    if any(s.digest(s.ROOT / k) != signature for k, signature in files.items()):
        raise ValueError("Changed interruption evidence")
    if (
        history["finished_pairs"] or history["finished_batches"] or history["reuse_for_comparison"]
        or history["attempted"] != [[0, "stock"]]
        or history["termination"]["reason"] != "available_gib"
        or history["potentially_exposed_speakers"] != SPEC["sensitivity"]["excluded_speakers"]
        or (s.ROOT / "confirmation.json").exists()
        or sorted(p.name for p in (s.ROOT / "batches").iterdir()) != ["0_stock.interrupted.json"]
    ):
        raise ValueError("Original study disposition changed")
    seal = s.read(PREVIOUS)
    if s.SPEC["design"]["order"] != SPEC["comparison"]["order"]:
        raise ValueError("Changed paired order")
    return {
        "prior": s.digest(PRIOR), "interrupted_private_journal_sha256": history["journal_sha256"],
        "initial_headroom_sha256": history["initial_window_no_study"]["log_sha256"],
        "source_files": seal["files"],
        "original_limits": seal["limits"], "live_limits": live_limits(seal["limits"]),
    }


def private_provenance():
    history = s.read(PRIOR)
    if (
        s.digest(s.PRIVATE / "0_stock.jsonl") != history["journal_sha256"]
        or s.digest(s.PRIVATE / "headroom-1735.jsonl") != history["initial_window_no_study"]["log_sha256"]
    ):
        raise ValueError("Changed private record of prior attempts")


def inventory():
    evidence = original()
    prior_sources = s.read(s.ROOT / "preregistration.json")["files"]
    for group in (prior_sources, evidence["source_files"]):
        for name, expected in group.items():
            if s.digest(Path(name)) != expected:
                raise ValueError("Unverified source " + name)
    modules = sorted(CODE.glob("*.py"))
    if [p.stem for p in modules] != ["design", "limits", "study", "test_limits"]:
        raise ValueError("Unexpected implementation inventory")
    return {
        "scope": SPEC["scope"], "evidence": evidence, "cohorts": panels(),
        "files": {str(p): s.digest(p) for p in [PLAN, *modules]},
        "original_preregistration": s.digest(s.ROOT / "preregistration.json"),
        "ordered_member_metadata": s.digest(s.RANGES),
    }


def check():
    registered = s.read(REGISTRATION)
    if registered["inventory"] != inventory():
        raise ValueError("Changed secondary design, code or evidence")
    return s.digest(REGISTRATION)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("register", "check"))
    action = parser.parse_args().action
    if action == "register":
        assert_empty()
        private_provenance()
        s.freeze(REGISTRATION, {"utc": datetime.now(UTC).isoformat(), "inventory": inventory()})
    print("secondary registration", check())


if __name__ == "__main__":
    main()
