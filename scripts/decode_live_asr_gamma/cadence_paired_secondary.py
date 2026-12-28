from pathlib import Path
from unittest.mock import patch

from .cadence_paired import panel, protocol, run
from .cadence_paired.protocol import git_blob, pinned as primary_pins, source

MODULE = "decode_live_asr_gamma.cadence_paired_secondary"
ORIGINAL = protocol.ROOT
ROOT = ORIGINAL.with_name("cadence_paired_secondary")
PRIVATE = protocol.PRIVATE.with_name(ROOT.name)
REGISTRY = ROOT / "preregistration.json"
LOCK = ROOT / "registration.json"
PREPARE = PRIVATE / "prepare"
PANEL = PREPARE / "panel.json"
CODE = Path("scripts/decode_live_asr_gamma/cadence_paired_secondary.py")


def pinned():
    files = primary_pins()
    current = source.read(REGISTRY)
    if git_blob(CODE) != current["authorization_git_blob"]:
        raise ValueError("Changed secondary launcher")
    for name, expected in current["prior_receipts"].items():
        path = ORIGINAL / name
        protocol.require_digest(path, expected)
        files[str(path)] = expected
    prior = source.read(ORIGINAL / "disposition.json")
    if (
        prior["state"] != "terminal_prepare_preflight_headroom" or prior["prepared_windows"]
        or prior["preparation_workers"] or prior["native_workers"] or prior["scored_pairs"]
        or prior["performance_decision"] is not None or (ORIGINAL / "paired.attempt.json").exists()
    ):
        raise ValueError("Unexpected primary exposure")
    files[str(CODE)] = source.digest(CODE)
    return files


def main():
    paths = dict(ROOT=ROOT, PREPARE=PREPARE, PANEL=PANEL, LOCK=LOCK)
    with (
        patch.multiple(protocol, **paths, PRIVATE=PRIVATE, MODULE=MODULE, REGISTRY=REGISTRY, pinned=pinned),
        patch.multiple(run, **paths, PRIVATE=PRIVATE, MODULE=MODULE),
        patch.multiple(panel, **paths),
    ):
        run.main()


if __name__ == "__main__":
    main()
