import json
from pathlib import Path

import pytest

from scripts import v6_prosem_charts as charts

ROOT = Path("experiments/encoder_v6")


def inputs():
    return [
        json.loads((ROOT / name).read_bytes())
        for name in ("prosem_test.json", "prosem_qwen_test.json")
    ]


def test_pairs_not_rankings_and_answer_order_changes():
    panels = charts.korean(*inputs())
    rows = {p["id"]: {x["id"]: x["values"] for x in p["rows"]} for p in panels}
    assert len(rows) == 6
    assert rows["prosem_pair"]["small"][0] == 357 / 2528
    assert rows["prosem_pair"]["hand_selected"][0] == 846 / 2528
    assert rows["prosem_qwen"]["small"][:2] == [259 / 2528, 248 / 2528]
    assert rows["prosem_rank"]["small"][0] > 0.89
    assert rows["prosem_reader"]["qwen_small"][:2] == [188 / 1264, 71 / 1264]
    assert rows["prosem_prompt"]["small"] == [59 / 482, 44 / 482, 39 / 482, 0, 0]
    assert (
        rows["prosem_nuisance"]["small"][0]
        == inputs()[0]["pooled"]["small"]["within_tick"]["both"] / 774
    )
    for panel in panels:
        assert panel["baseline"] in {r["id"] for r in panel["rows"]}


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p, q: q.update(plan="different"),
        lambda p, q: p["readers"]["FEMALE"]["joint"].update(both=0),
        lambda p, q: p["pooled"]["wide"]["wh_yn"].update(n=94),
        lambda p, q: p["pooled"]["wide"].update(pairs=1276),
        lambda p, q: q["overall"]["native"]["small"].update(both=404),
        lambda p, q: q["overall"]["intent"]["pq_zero"].update(both=1),
        lambda p, q: q["overall"]["reply"]["small"].update(both_orders_correct=200),
        lambda p, q: q["overall"]["reply"]["small"].update(pairs=4820),
        lambda p, q: q["target_reader"]["MALE"]["intent"]["pq"].update(hits=0),
    ],
)
def test_unaligned_or_selectively_missing_pairs_stop_the_chart(mutate):
    p, q = inputs()
    mutate(p, q)
    with pytest.raises(ValueError):
        charts.korean(p, q)
