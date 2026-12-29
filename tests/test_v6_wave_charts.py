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
        ("wf_morgan_test", "actors", 7),
        ("wf_morgan_test", "models/gated/self/open", 0.81),
        ("wf_morgan_test", "contrasts/mv_wide/delta", 0.50),
        ("wf_morgan_test", "all_eight/gated/self/mean", 0.71),
        ("wf_stream_test", "arms/gated/corpora/all/top1", 65),
        ("wf_stream_test", "arms/gated/corpora/all/time/ticks", 951),
        ("wf_stream_test", "inputs/baseline", "wrong"),
        ("direction_test", "arms/legacy/primary/both", 45),
        ("direction_test", "lock", "different"),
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


def test_transfer_distinguishes_the_offered_labels_and_calm_recall():
    pages = indexed()
    assert pages["wf_morgan"]["gated"]["values"] == pytest.approx([0.711597, 0.39861], abs=2e-5)
    assert pages["wf_morgan"]["mv_wide"]["values"] == pytest.approx([0.62548, 0.335625], abs=1e-4)
    assert "+5.46" in pages["wf_morgan"]["mv_wide"]["detail"]
    assert pages["wf_open"]["gated"]["values"][3] == pytest.approx(10 / 10800)
    assert pages["wf_open"]["guided_medium232"]["values"][3] > 0.45


def test_actual_tick_latency_and_direction_trials():
    pages = indexed()
    assert pages["wf_ticks"]["gated"]["values"] == pytest.approx([33.522979, 35.101292, 52.300625])
    assert pages["wf_ticks"]["wide"]["values"][1] == pytest.approx(29.36, abs=0.01)
    assert pages["reply_direction"]["wf_gated"]["values"] == [45 / 71, 24 / 71]
    assert pages["reply_direction"]["small"]["values"] == [46 / 71, 29 / 71]
