import numpy as np
import pytest
import torch

from scripts import v6_scope_lock as lock


def examples():
    logits = torch.full((3, 9), -2.0)
    logits[0, 1] = 1
    logits[0, 2] = 2
    logits[0, 8] = 4
    logits[1, 4] = 2
    logits[2, 1] = logits[2, 4] = 1
    return logits, [1, 2, 4]


def test_full_vocabulary_winner_and_restricted_choice_are_distinct():
    logits, labels = examples()
    result = lock.retain(logits, labels)
    assert set(result) == {"token", "abc", "vocabulary"}
    assert result["vocabulary"].tolist() == [9]
    assert result["token"].tolist() == [8, 4, 1]
    assert result["abc"].tolist() == [[1, 2, -2], [-2, -2, 2], [1, -2, 1]]
    lock.check(result, 3, labels)
    for scores in (logits.float() + np.nan, logits[:0], logits[0], logits.int()):
        with pytest.raises(ValueError):
            lock.retain(scores, labels)
    for choices in ([1, 1, 3], [1, 2, 9], [-1, 0, 1], [1, 4]):
        with pytest.raises(ValueError):
            lock.retain(logits, choices)


def test_cached_token_cannot_disagree_with_restricted_logits():
    logits, labels = examples()
    data = lock.retain(logits, labels)
    for update in (
        {"abc": data["abc"] + np.nan},
        {"abc": data["abc"].astype(np.float16)},
        {"token": np.array([2, 4, 4])},
        {"token": np.array([8, 4, -1])},
        {"token": np.array([9, 4, 1])},
        {"vocabulary": np.array([3])},
        {"gold": 0},
    ):
        with pytest.raises(ValueError):
            lock.check(data | update, 3, labels)
    with pytest.raises(ValueError):
        lock.check(data, 4, labels)


def test_batching_preserves_recording_order_and_last_partial_batch(monkeypatch):
    visited = []

    def step(model, ids, project, x):
        assert (model, project) == (7, 9) and not torch.is_grad_enabled()
        visited.append(len(ids))
        assert torch.equal(ids[:, 0], x[:, 0].long())
        return torch.nn.functional.one_hot(ids[:, 0], 16).float()

    monkeypatch.setattr(lock.job, "scores", step)
    ids = np.arange(15, dtype=np.int32).reshape(-1, 1)
    cue = np.repeat(ids, 5, axis=1).astype(np.float32) / 3
    ids = ids // 3
    data = lock.infer(7, 9, ids, cue, [1, 2, 4])
    assert visited == [12, 3]
    assert data["token"].tolist() == ids[:, 0].tolist()
    with pytest.raises(ValueError):
        lock.infer(7, 9, ids[:-1], cue, [1, 2, 4])


def test_only_text_receives_second_checkpoint():
    assert lock.condition("text") == "text"
    for arm in ("wide_delta", "muted", "shuffled", "wide_static", "swap", "reversed", "signal"):
        assert lock.condition(arm) == "salience"
    for other in ("gold", "oracle", "other", ""):
        with pytest.raises(ValueError):
            lock.condition(other)


def test_receipt_binds_array_shape_dtype_and_order():
    ids = np.arange(6, dtype=np.int32).reshape(2, 3)
    assert lock.identity(ids) == lock.identity(ids.copy(order="F"))
    assert (
        len({lock.identity(v) for v in (ids, ids[::-1], ids.view(np.float32), ids.reshape(3, 2))})
        == 4
    )
