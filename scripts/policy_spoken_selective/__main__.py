import argparse
from pathlib import Path

from policy_spoken_data import ROOT, file_hash, read, write_new
from policy_spoken_question.__main__ import LOCK, registration
from policy_spoken_question.transfer import POLICY
from policy_spoken_selective.inputs import (
    AMI, ASR, DIR, EXP, PROBES, TIMINGS, WORK, asr_cases, challenge, regressions, stress,
)
from policy_spoken_selective.replay import replay_selective

SEAL = EXP / "lock.json"
GROUPS = {
    "independent": lambda: {"stress": {t: stress(t) for t in TIMINGS}, **asr_cases()},
    "challenge": challenge,
    "prior": regressions,
    "replay": replay_selective,
}


def registration_selective():
    folder = Path(__file__).resolve().parent
    if PROBES["router_sha256"] != file_hash(folder / "__init__.py") or registration() != read(LOCK):
        raise ValueError("Router or preceding study changed")
    phase4, expected = read(POLICY / "grounding_protocol.json")["legacy"]["q2"]
    if file_hash(ROOT / phase4) != expected:
        raise ValueError("Changed historical cues")
    paths = [
        *folder.glob("*.py"), EXP / "protocol.json", EXP / "probes.json",
        ROOT / "src/adaptive_s2s/focus_cue.py", ROOT / "scripts/stress_understanding_source.py",
        ROOT / "scripts/phase5_extra_scenarios.json", ASR, LOCK, DIR / "replay_results.json",
        ROOT / phase4, ROOT / "scripts/policy_spoken_ablation/__main__.py",
        *(POLICY / f"grounding_{n}.json" for n in ("protocol", "public", "scope_cases", "scope_paraphrases", "cases")),
        *(AMI / (n + ".jsonl") for n in ("scene_test", "scene_function")),
        *(WORK / (n + ".jsonl") for n in (*TIMINGS, "manifest", "neutral", "evaluation/labels")),
    ]
    return {str(path.relative_to(ROOT)): file_hash(path) for path in sorted(paths)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "archive", "verify"))
    parser.add_argument("--group", choices=GROUPS)
    args = parser.parse_args()
    seal = registration_selective()
    if args.action == "freeze":
        write_new(SEAL, seal)
        print(file_hash(SEAL))
        return
    if read(SEAL) != seal:
        raise ValueError("Source changed after freeze")
    for group, run in GROUPS.items():
        if args.group and group != args.group:
            continue
        target = EXP / (group + ".json")
        result = run()
        if args.action == "archive":
            write_new(target, result)
        elif result != read(target):
            raise ValueError(f"Changed {group} evidence")
        print(group, file_hash(target))


if __name__ == "__main__":
    main()
