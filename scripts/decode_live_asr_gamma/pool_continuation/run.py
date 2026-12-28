import sys
from unittest.mock import patch

from ..pool import build, pilot, plan, run

ROOT = plan.ROOT.with_name("pool_continuation")
OUT = plan.OUT.with_name(ROOT.name)
AUTH = ROOT / "authorization.json"
ENTRY = plan.CODE.with_name(ROOT.name) / "run.py"
MODULE = "decode_live_asr_gamma.pool_continuation.run"
ATTEMPT = plan.ROOT / "build.attempt.json"
FAILURE = plan.ROOT / "build.failure.json"
ORIGINAL = plan.code


def code():
    grant = plan.source.read(AUTH)
    plan.verify({str(ATTEMPT): grant["attempt"], str(FAILURE): grant["failure"]})
    rejected = plan.source.read(FAILURE)
    files = ORIGINAL()
    if (
        rejected["attempt"] != grant["attempt"] or rejected["stage"] != "build"
        or rejected["reason"] != "Preflight blocked: insufficient_preflight_headroom"
        or rejected["logs"] or rejected["observations"] or rejected["decision"] is not None
        or plan.source.read(ATTEMPT)["files"] != files or grant["retry"]
    ):
        raise SystemExit("Unexpected prior evidence or source change")
    return files | {str(p): plan.source.digest(p) for p in (ENTRY, AUTH, ATTEMPT, FAILURE)}


def main():
    sys.addaudithook(plan.exclude)
    code()
    with (
        patch.dict(plan.SPEC, authority_utc=plan.source.read(AUTH)["authority_utc"]),
        patch.multiple(plan, ROOT=ROOT, OUT=OUT, API=OUT / "api", MODULE=MODULE, code=code),
        patch.multiple(build, OUT=OUT, API=OUT / "api"),
        patch.multiple(pilot, ROOT=ROOT, API=OUT / "api"),
    ):
        run.main()


if __name__ == "__main__":
    main()
