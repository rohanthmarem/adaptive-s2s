import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import eval_v5_runtime as runtime
import train_causal_v5 as v5


def test_consensus_replay_only_sharpens_agreed_training_rows():
    agreed = dict(
        corpus="cremad",
        label="sad",
        label_idx=1,
        modal_human_label="sad",
        human_agree_acted=0.7,
    )
    rows = [agreed, dict(agreed, modal_human_label="neutral"), agreed]
    targets = np.array([[0.3, 0.7]] * 3)
    weights = v5.mix_consensus(rows, [0, 1], np.array([0.6, 0.4]), targets)
    np.testing.assert_allclose(weights, [0.8, 0.2])
    np.testing.assert_allclose(targets, [[0.15, 0.85], [0.3, 0.7], [0.3, 0.7]])


def test_tess_alias_kept_in_one_fold():
    rows = [
        dict(corpus="tess", speaker=s, fold=i)
        for i, s in enumerate(["tess_OAF", "tess_OA"])
    ]
    v5.group_speaker_folds(rows)
    assert rows[0] == rows[1]


def test_runtime_calibration_rejects_test_data():
    with pytest.raises(ValueError, match="fold 4"):
        runtime.fit_scores([dict(fold=-1, evidence="good", affect_probs={"sad": 1})])


def test_runtime_counts_abstentions_as_misses():
    rows = [
        dict(speaker="a", label=k, pred_tone=v)
        for k, v in [("sad", ""), ("neutral", "neutral"), ("neutral", "neutral")]
    ]
    result = runtime.summarize(rows)
    assert result["balanced_accuracy"] == 0.5
    assert result["abstain"] == 1
    assert result["speaker_hits"] == {"a": [2, 3]}
