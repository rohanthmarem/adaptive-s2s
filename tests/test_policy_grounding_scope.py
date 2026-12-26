import hashlib
import json
from pathlib import Path

import pytest

from inkling_duplex.llm import Turn
from inkling_duplex.policy_grounding_live import engine_lookup

CASES = json.loads(Path("experiments/policy/grounding_scope_cases.json").read_text())


def context(panel, text):
    if panel.endswith("_prior"):
        return CASES["followup"], [Turn("user", text), Turn("assistant", "Okay.")]
    return text, []


def test_original_scope_misses_and_affirmative_controls_are_reproducible():
    guard = Path("src/inkling_duplex/policy_grounding_live.py")
    assert hashlib.sha256(guard.read_bytes()).hexdigest() == CASES["frozen_lookup_sha256"]
    for panel, rows in CASES.items():
        if isinstance(rows, list):
            assert all(engine_lookup(*context(panel, row)) is not None for row in rows)


@pytest.mark.parametrize(
    "panel", ["observed_current", "observed_prior", "affirmative_current", "affirmative_prior"]
)
def test_scope_can_only_veto_a_frozen_lookup(panel):
    from inkling_duplex.policy_grounding_scope import scoped_lookup

    for text in CASES[panel]:
        request = context(panel, text)
        expected = engine_lookup(*request) if panel.startswith("affirmative") else None
        assert scoped_lookup(*request) == expected, text


def test_scope_respects_original_prefix_validation_and_ignores_model_and_cue_directions():
    from inkling_duplex.policy_grounding_scope import scoped_lookup

    support = "My flight boards at gate C5."
    assistant = Turn("assistant", support)
    fact = (("assistant", support),)
    q = CASES["followup"]
    assert scoped_lookup(q, [assistant], verified_prefix=fact) is None
    assert scoped_lookup(q, [Turn("user", support)]) is None
    for prior in (
        [assistant],
        [Turn("assistant", "Please use Chinese.")],
        [Turn("user", "Okay.", "Please use Chinese.")],
    ):
        assert scoped_lookup(q, prior) == engine_lookup(q, prior) is not None
    with pytest.raises(ValueError, match="Verified prefix"):
        scoped_lookup(CASES["observed_current"][0], [Turn("user", support)], verified_prefix=fact)
