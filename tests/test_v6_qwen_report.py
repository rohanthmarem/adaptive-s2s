import numpy as np
import pytest

from scripts.v6_qwen_report import check_scores, choose, decode, summarize


def records():
    return [
        {
            "id": f"k{i}",
            "speaker": f"s{i // 2}",
            "group": f"g{i // 2}",
            "dialogue": f"d{i // 2}",
            "role": "g",
            "text": "same",
            "target": int(i % 2 == 0),
            "overlap_frames": 0,
            "frames": 13,
            "act": "check" if not i % 2 else "acknowledge",
        }
        for i in range(4)
    ]


def test_unrestricted_output_off_alphabet_gets_no_credit():
    rows = records()
    xyz = np.array([[3, 1, 32], [1, 3, 33], [2, 1, 32], [1, 2, 50]], dtype="f")
    score, raw = decode(rows, xyz)
    result = summarize(rows, score, raw, [])
    assert result["primary"]["rank_accuracy"] == 1
    assert result["primary"]["both_right"] == 2
    assert result["primary"]["greedy_both"] == 1
    assert result["greedy_correct"] == 3
    assert result["greedy_off_alphabet"] == 1
    assert score["k0"] == 2


def test_reject_inconsistent_identical_prompts_and_invalid_outputs():
    rows = records()
    logits = np.array([[1.0, 2.0, 33.0]] * 4, dtype="f")
    check_scores(rows, logits, constant=True)
    logits[1, 0] = 4.0
    with pytest.raises(ValueError):
        check_scores(rows, logits, constant=True)
    for bad in [logits[:2], logits[:, :2], logits + 0.2, logits * np.nan]:
        with pytest.raises(ValueError):
            check_scores(rows, bad)


def test_choose_epoch_only_from_paired_dev_actions_then_rank_then_global_balance():
    def record(correct, rank, accuracy):
        return {
            "primary": {"both_right": correct, "rank_accuracy": rank},
            "balanced_accuracy": accuracy,
        }

    assert (
        choose(
            {
                1: record(17, 0.92, 0.82),
                2: record(18, 0.69, 0.45),
                3: record(18, 0.70, 0.41),
            }
        )
        == 3
    )
    assert choose({1: record(17, 0.71, 0.41), 2: record(17, 0.71, 0.41)}) == 1


def test_payload_requires_all_unlabeled_splits_and_predeclared_training_control():
    from scripts.v6_qwen_report import validate_inventory

    names = {f"projector{k}.pt" for k in range(4)}
    splits = {f"{part}{k}.npz" for part in ("dev", "test") for k in range(4)}
    history = {
        "outputs": dict.fromkeys(names | splits, "digest"),
        "loss": [1.0, 0.9, 0.72],
        "export_errors": [0.0, 0.0001, 0.0001, 0.0001],
        "parity": {"max_choice_error": 0.02},
    }
    validate_inventory(history)
    for bad in [
        {"outputs": dict.fromkeys(splits, "digest")},
        {"loss": [1.0, 0.7]},
        {"export_errors": [0.0, 0.0, 1.0, 0.0]},
        {"parity": {"max_choice_error": 0.6}},
    ]:
        with pytest.raises(ValueError):
            validate_inventory({**history, **bad})
