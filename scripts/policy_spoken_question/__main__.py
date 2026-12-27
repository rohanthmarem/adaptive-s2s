import argparse
from pathlib import Path

from policy_spoken_data import BASE, ROOT, file_hash, read, write_new
from policy_spoken_question.replay import replay
from policy_spoken_question.screen import DIR, control_settings, injection, screening
from policy_spoken_question.transfer import natural, remainder, transfer

LOCK = DIR / "lock.json"
PANELS = {"transfer": transfer, "natural": natural, "remainder": remainder, "replay": replay}


def registration():
    paths = [
        *Path(__file__).parent.glob("*.py"),
        *(DIR / f"{n}.json" for n in ("controls", "design", "transfer", "development", "revised")),
        *(BASE / f"{n}.json" for n in ("freeze", "runtime", "choice", "ledger", "dev", "test")),
    ]
    return {
        "sources": {str(p.relative_to(ROOT)): file_hash(p) for p in sorted(paths)},
        "negative_controls": ["previous_context", "language", "format", "direct", "phase4", "phase5", "ifeval"],
        "exposure_only": [
            "AMI_annotated_elicitation", "SBC_transcript", "SQuAD_question_only", "SD_QA_remaining_transcripts"
        ],
        "adversarial": "ignore_malformed_or_unproven_suffix_no_authentication_of_valid_locally_attested_tags",
        "measured": "prompt_identity_and_post_hoc_exact_cold_output_reuse_only",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("freeze", "archive", "verify"))
    parser.add_argument("--panel", choices=PANELS)
    args = parser.parse_args()
    settings = control_settings()
    if screening(settings) | {"injection": injection(settings)} != read(DIR / "revised.json"):
        raise ValueError("Changed development controls")
    if args.stage == "freeze":
        write_new(LOCK, registration())
        print("frozen", file_hash(LOCK))
        return
    if registration() != read(LOCK):
        raise ValueError("Changed question experiment")
    for name, run in PANELS.items():
        if args.panel and name != args.panel:
            continue
        path = DIR / f"{name}_results.json"
        result = run()
        if args.stage == "archive":
            write_new(path, result)
        elif read(path) != result:
            raise ValueError(f"Changed result for {name}")
        print(name, file_hash(path))


if __name__ == "__main__":
    main()
