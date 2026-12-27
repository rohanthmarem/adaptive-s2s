import pytest

from inkling_duplex.llm import END, MODEL, TEXT, USER, Turn, render_prompt
from scripts.v6_fragment_proof import alternatives, compare


def test_unspoken_variants_only_remove_exact_placeholders():
    turns = [
        Turn("user", "hi"),
        Turn("assistant", "—"),
        Turn("user", "first"),
        Turn("assistant", ""),
        Turn("user", "second"),
        Turn("assistant", ""),
        Turn("user", "third", '"third" evidence=noisy'),
    ]
    control = render_prompt("hello", turns)
    variants = alternatives(control)
    assert variants["control"] == control
    assert variants["omit"] == render_prompt("hello", turns[:3] + turns[4::2])
    assert variants["join"] == render_prompt(
        "hello", turns[:2] + [Turn("user", 'first\nsecond\n"third" evidence=noisy')]
    )
    assert all(f"{MODEL}{TEXT}—{END}" in p for p in variants.values())
    assert all(p.endswith(MODEL + TEXT) for p in variants.values())


def test_reject_missing_or_unexpected_boundaries():
    control = render_prompt(
        "ok", [Turn("user", "first"), Turn("assistant", "—"), Turn("user", "now")]
    )
    with pytest.raises(ValueError):
        alternatives(control)
    with pytest.raises(ValueError):
        alternatives(control.replace(USER, MODEL).replace("—", ""))


def test_empty_reply_count_and_retention_are_paired():
    rows = [
        {
            "index": i,
            "arm": arm,
            "final": i < 2,
            "originally_empty": i == 0,
            "empty": out[i],
            "leak": False,
            "seconds": 1.0,
            "predicted": 4,
            "prompt_tokens": 28,
        }
        for arm, out in (
            ("control", [True, False, False]),
            ("omit", [False, False, False]),
            ("join", [False, True, False]),
        )
        for i in range(3)
    ]
    report = compare(rows)
    assert report["omit"]["recovered"] == 1
    assert report["join"]["lost"] == 1
    assert report["omit"]["final"]["count"] == 2
    assert report["control"]["empty"] == 1
    for invalid in [rows[:-1], rows + [rows[0]], rows + [rows[0] | {"arm": "tamper"}]]:
        with pytest.raises(ValueError):
            compare(invalid)
