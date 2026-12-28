from __future__ import annotations

import os
from contextlib import contextmanager
from unittest.mock import patch

from ..prefix import analysis as scoring
from ..prefix import build as offline
from ..prefix import run as runner
from . import analysis, build, pilot, plan


def dependency(stage):
    if stage == "build":
        return None
    previous = plan.STAGES[plan.STAGES.index(stage) - 1]
    valid = runner.record(previous, "valid")
    record = runner.record(previous, "attempt")
    success = plan.source.read(valid)
    attempt = plan.source.read(record)
    if (
        success["result"] != plan.source.digest(runner.record(previous))
        or success["attempt"] != plan.source.digest(record)
        or success["stage"] != previous or runner.record(previous, "failure").exists()
        or attempt["protocol"] != plan.source.digest(plan.PLAN)
        or attempt["files"] != plan.code() or attempt["predecessor"] != dependency(previous)
    ):
        raise ValueError("Missing unchanged predecessor")
    plan.limits.check(success["guard"])
    return plan.source.digest(valid)


@contextmanager
def configured():
    if any(k in os.environ for k in (plan.SETTING, "ADAPTIVE_ORT_POOL", "ADAPTIVE_PREFIX_PROBE")):
        raise SystemExit("Unexpected ambient tuning")
    with (
        patch.multiple(
            runner, plan=plan, SPEC=plan.SPEC, ROOT=plan.ROOT, OUT=plan.OUT, PLAN=plan.PLAN,
            dependency=dependency, schedule=plan.schedule,
        ),
        patch.object(offline, "run", build.run),
        patch.object(scoring, "comparison", analysis.comparison),
        pilot.settings(),
    ):
        yield


def main():
    with configured():
        runner.main()


if __name__ == "__main__":
    main()
