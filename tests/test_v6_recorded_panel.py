import pytest

from scripts import v6_recorded_panel as p


def roster():
    script = [
        {"key": str(i), "text": text} for i, text in enumerate(("가", "나", "가", "가", "나"))
    ]
    waves = [{"key": r["key"], "file": r["key"] + ".wav"} for r in script]
    labels = [{"key": str(i), "label": label} for i, label in enumerate((1, 2, 0, 2, 1))]
    return script, waves, labels


def test_cyclic_swaps_do_not_depend_on_answer_choices_or_position(monkeypatch):
    script, waves, labels = roster()
    monkeypatch.setitem(
        p.SELECT,
        "test",
        {
            "first_groups": 2,
            "pairs_per_reader": 4,
            "rows_per_reader": 5,
            "sha": p.ps.sha(
                ",".join(
                    p.ps.sha(x)
                    for x in sorted("가나", key=lambda s: p.ps.sha(p.SELECT["seed"] + s))
                )
            ),
        },
    )
    entries = p.partition(script, waves, "test")
    assert {r["key"]: r["donor"] for r in entries} == {
        "0": "2",
        "2": "3",
        "3": "0",
        "1": "4",
        "4": "1",
    }
    assert len(p.pairs(entries)) == 4
    assert not any({"label", "text"}.intersection(r) for r in entries)
    assert p.partition(script[::-1], waves[::-1], "test") == entries
    with pytest.raises(ValueError):
        p.partition(script, waves, "test", labels)
    with pytest.raises(ValueError):
        p.partition(script, waves[::-1], "test")
    changed = script.copy()
    changed[0] = changed[0] | {"label": 1}
    with pytest.raises(ValueError):
        p.partition(changed, waves, "test")


def test_examples_include_only_locked_questions(monkeypatch):
    text = min("가나", key=lambda s: p.ps.sha(p.SELECT["seed"] + s))
    monkeypatch.setitem(
        p.SELECT,
        "dev",
        {
            "first_wh_yn": 1,
            "keep": ["yn", "wh"],
            "groups": [p.ps.sha(text)],
        },
    )
    script, waves, labels = roster()
    selected = p.partition(script, waves, "dev", labels)
    assert len(selected) == 2
    assert {labels[int(x["key"])]["label"] for x in selected} == {1, 2}
    assert len({x["group"] for x in selected}) == 1
    with pytest.raises(ValueError):
        p.partition(script, waves, "dev", labels[::-1])
    with pytest.raises(ValueError):
        p.partition(script, waves[:-1], "dev", labels)
    with pytest.raises(ValueError):
        p.partition(script, waves, "dev")


def test_selector_rejects_duplicate_or_changed_input():
    script, waves, _ = roster()
    for changed in [waves[:2] + waves[1:2] + waves[3:], waves + [waves[0]]]:
        with pytest.raises(ValueError):
            p.partition(script, changed, "test")
    with pytest.raises(ValueError):
        p.partition(script, waves, "test")
    with pytest.raises(ValueError):
        p.record("training")
