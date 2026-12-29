import json
import shutil
from pathlib import Path

import pytest

from scripts import v6_wave_charts as charts

ROOT = Path("experiments/encoder_v6")


def indexed():
    blocks = charts.panels(ROOT)
    assert len({block["id"] for block in blocks}) == len(blocks)
    for block in blocks:
        keys = [line["id"] for line in block["rows"]]
        assert len(keys) == len(set(keys))
        assert block["baseline"] in keys
    return {block["id"]: {line["id"]: line for line in block["rows"]} for block in blocks}


def test_primary_uses_mean_seed_and_paired_speaker_intervals():
    pages = indexed()
    row = pages["wavlm_loss"]["wide"]
    assert row["values"][0] == pytest.approx(1.168493, abs=1e-5)
    assert "-0.0491" in row["detail"] and "-0.0367" in row["detail"]
    assert pages["wavlm_majority"]["gated"]["values"][0] == pytest.approx(0.82809, abs=1e-5)
    assert pages["wavlm_majority"]["late"]["values"][0] == pytest.approx(0.83986, abs=1e-5)
    assert pages["wavlm_history"]["gated"]["values"] == pytest.approx(
        [1.12578, 1.15061, 1.14299, 1.14680], abs=1e-5
    )


def test_reply_counts_share_the_same_denominator():
    pages = indexed()
    for group in ("reply_ablation", "reply_tokens"):
        assert pages[group]["small"]["values"] == [46 / 71, 29 / 71]
    for name, record in (("compact", (31, 24)), ("wide", (44, 26))):
        assert pages["reply_ablation"][name]["values"] == [n / 71 for n in record]
    for name in ("wf_gated", "mv_wide"):
        assert pages["reply_tokens"][name]["values"] == [17 / 71, 8 / 71]
    assert pages["reply_tokens"]["oracle"]["values"] == [20 / 71, 15 / 71]


@pytest.mark.parametrize(
    ("name", "path", "bad"),
    [
        ("wf_readout_test", "plan", "other"),
        ("wf_readout_test", "support/cremad/n", 1475),
        ("wf_readout_test", "single/contrasts/wide.self/equal_domain/listener_ce/valid", 5000),
        ("native_code_test", "readout", "changed"),
        ("context_reply_test", "arms/small/primary/both", 0),
        ("listener_reply_test", "arms/compact/primary/pairs", 110),
        ("listener_reply_test", "arms/timing/primary/both", 72),
    ],
)
def test_mixed_or_corrupt_results_are_rejected(tmp_path, name, path, bad):
    for key in charts.FILES:
        shutil.copy2(ROOT / (key + ".json"), tmp_path)
    target = tmp_path / (name + ".json")
    value = json.loads(target.read_bytes())
    item = value
    *keys, field = path.split("/")
    for key in keys:
        item = item[key]
    item[field] = bad
    target.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        charts.panels(tmp_path)
