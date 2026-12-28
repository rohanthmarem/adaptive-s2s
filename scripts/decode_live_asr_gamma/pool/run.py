from __future__ import annotations

import os
from contextlib import contextmanager
from unittest.mock import patch

from ..prefix import analysis as scoring
from ..prefix import build as offline
from ..prefix import run as runner
from . import analysis, build, pilot, plan


@contextmanager
def configured():
    if plan.SETTING in os.environ:
        raise SystemExit("Ambient ORT pool setting")
    with (
        patch.multiple(runner, plan=plan, SPEC=plan.SPEC, ROOT=plan.ROOT, OUT=plan.OUT, PLAN=plan.PLAN),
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
