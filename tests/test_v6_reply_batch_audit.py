from copy import deepcopy

import numpy as np
import pytest
from test_v6_action_seed_score import fixture

from scripts import v6_reply_batch_audit as study


def grid():
    cfg = (
        study.data.CFG["decoding"]
        | study.data.CFG["backbone"]
        | study.data.CFG["training"]
        | {"stops": [7, 248044]}
    )
    ids = np.full((2, 5, 40), cfg["pad"], np.int32)
    ids[:, :, 0] = 1
    ids[:, :, 1] = 7
    values = {
        "generated": ids,
        "lengths": np.full((2, 5), 2, np.int32),
        "logp": -np.tile(np.arange(1, 10, dtype=np.float32), (5, 1)),
    }
    return cfg, values


def test_same_ranks_but_not_same_floats():
    cfg, v = grid()
    v["logp"][4, 0] += 0.00005
    assert study.repeated(v, cfg, [4, 5])["unequal_to_first"] == 1
    assert study.repeated(v, cfg, [4, 5])["comparisons"] == 16
    with pytest.raises(ValueError):
        study.decoded.validate_grid(v, cfg, True)


@pytest.mark.parametrize(
    "fault",
    [
        "shape",
        "target_order",
        "tie",
        "nonfinite",
        "generated",
        "length",
        "spread",
        "dtype",
        "wrong_scene",
    ],
)
def test_unstable_disabled_rows(fault):
    cfg, v = grid()
    sizes = [4, 5]
    if fault == "shape":
        v["logp"] = v["logp"][:, :8]
    elif fault == "target_order":
        v["logp"][:, 2] = v["logp"][:, 1] + 0.00001
        v["logp"][3, 2] -= 0.00004
    elif fault == "tie":
        v["logp"][:, 5] = v["logp"][:, 4]
        v["logp"][0, 5] -= 0.00001
    elif fault == "nonfinite":
        v["logp"][2, 2] = float("nan")
    elif fault == "generated":
        v["generated"][1, 2, 0] = 3
    elif fault == "length":
        v["lengths"][1, 2] = 3
    elif fault == "spread":
        v["logp"][3, 2] += 0.0011
    elif fault == "dtype":
        v["logp"] = v["logp"].astype(np.float64)
    else:
        sizes = [6, 3]
    with pytest.raises(ValueError):
        study.repeated(v, cfg, sizes)


def test_audit_has_no_effect_on_scores_or_outputs():
    panel, packet, (text, limited, _) = fixture()
    words = np.repeat(text[:, :1], 5, axis=1)
    lp = np.tile(-np.arange(1, 6, dtype=np.float32), (5, 1))
    lp[1, 1] += 0.00005
    grid = (words, limited, lp)
    baseline = study.decoded.metrics(panel, packet, grid)
    copy = deepcopy(baseline)
    audit = study.sensitivity(panel, packet, grid, baseline)
    assert audit["positions"] == 5 and audit["direction_differences"] > 0
    assert copy == baseline and lp[1, 1] != lp[0, 1]
    for key in ("free", "both", "free_direction", "same"):
        bad = deepcopy(baseline)
        bad["routes"]["gated"]["scripts"]["1"][key] += 1
        with pytest.raises(ValueError):
            study.sensitivity(panel, packet, grid, bad)


def test_split_filter_before_validation_and_no_extra_rows(tmp_path, monkeypatch):
    stream = tmp_path / "source"
    stream.write_text(
        '{"split":"test","pair_id":"p"}\n{"split":"val","pair_id":"q"}\n{"split":"val"}\n'
    )

    def check(rows):
        assert rows == [{"split": "val", "pair_id": "q"}]
        raise RuntimeError("val only")

    monkeypatch.setattr(study.data.corpus, "SOURCE", stream)
    monkeypatch.setattr(study.data.corpus, "form_panel", check)
    with pytest.raises(RuntimeError, match="val only"):
        study.validation_panel()
