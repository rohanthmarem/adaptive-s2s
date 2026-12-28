from unittest.mock import patch

from .width import plan

ORIGINAL = plan.PLAN
LOCKED = plan.code
ROOT = plan.ROOT.with_name("width_recovery")
OUT = plan.OUT.with_name(ROOT.name)
PLAN = ROOT / "protocol.json"
RECOVERY = plan.source.read(PLAN)
ENTRY = plan.CODE.parent / "width_recovery.py"


def code():
    evidence = {str(ORIGINAL.parent / name): digest for name, digest in RECOVERY["original_receipts"].items()}
    plan.verify(evidence)
    attempt = plan.source.read(ORIGINAL.parent / "build.attempt.json")
    refusal = plan.source.read(ORIGINAL.parent / "build.failure.json")
    with patch.object(plan, "PLAN", ORIGINAL):
        locked = LOCKED()
    if (
        locked != attempt["files"] or refusal["attempt"] != evidence[str(ORIGINAL.parent / "build.attempt.json")]
        or refusal["logs"] or refusal["observations"] or refusal["decision"] is not None
        or refusal["reason"] != "Preflight blocked: insufficient_preflight_headroom"
    ):
        raise ValueError("Expected unchanged, unobserved width study")
    return locked | evidence | {str(path): plan.source.digest(path) for path in (PLAN, ENTRY)}


def main():
    code()
    with patch.multiple(
        plan, ROOT=ROOT, OUT=OUT, API=OUT / "api", PLAN=PLAN, code=code,
        SPEC=plan.SPEC | {"authority_utc": RECOVERY["authority_utc"]},
        MODULE="decode_live_asr_gamma.width_recovery",
    ):
        from .width import run

        run.main()


if __name__ == "__main__":
    main()
