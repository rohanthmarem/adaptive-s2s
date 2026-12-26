from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def spans(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_spans

    return v6_spans


def test_unlabeled_ami_targets_cannot_become_negatives(spans):
    row = dict(clean=True, ap_types=[], dsfl_hesit=None, uncertain=True, partial_agree=False)
    assert spans.annotation("ami_scenario", row) is None
    assert spans.annotation("ami_scenario", row | dict(dsfl_hesit=False)) == [-1] * 8 + [0]
    assert spans.annotation("ami_scenario", row | dict(ap_types=["UNC"])) == [-1] * 6 + [1, 0, -1]
    assert spans.annotation("ami_scenario", row | dict(clean=False, dsfl_hesit=True)) is None
    assert spans.annotation("sbc", dict(labels=[1] * 6)) == [1] * 6 + [-1] * 3


def test_no_ticks_after_annotated_end_or_zero_length(spans):
    assert spans.bounds(dict(start=2.4, end=2.55), 90) == (14, 30, 31)
    assert spans.bounds(dict(start=0.02, end=0.079), 90) is None
    assert spans.bounds(dict(start=0.02, end=0.16), 1) == (0, 0, 1)
    assert spans.bounds(dict(start=0, end=5.2), 90) is None


def test_span_history_and_padding_never_enter_pooling(spans, monkeypatch, tmp_path):
    rows = [
        ("a", "team1", np.ones((20, 42)), 3, [0] * 9),
        ("b", "team1", np.full((8, 42), -1), 1, [1] * 9),
    ]
    monkeypatch.setattr(spans, "checked_entries", lambda: [dict(split="train", source="sbc")])
    monkeypatch.setattr(spans, "examples", lambda rec: rows)
    spans.build(tmp_path, "train")
    batches = spans.Spans(tmp_path, "train")
    x, valid = batches.batch(np.array([1, 0]))
    assert valid.tolist() == [[False, True, False, False, False], [False, False, True, True, True]]
    assert (x[0, :8] == -1).all() and (x[0, 8:] == 0).all()
    from train_v6 import ConversationBatches

    archive = tmp_path / "auxiliary.npz"
    spans.pack(batches, archive)
    data = ConversationBatches(archive, "cpu", 3)
    assert data.mask.tolist() == valid[::-1].tolist()
    assert data.index_sha == batches.id
    batches.split = "test"
    with pytest.raises(ValueError, match="training partition"):
        spans.pack(batches, archive)
    (tmp_path / "train.f16").write_bytes(b"stale")
    with pytest.raises(ValueError, match="Mismatched"):
        spans.Spans(tmp_path, "train")


def test_scoring_one_annotated_team_does_not_imply_certain_transfer(spans):
    from types import SimpleNamespace

    from v6_probe import TASKS, evaluate

    labels = np.repeat([[0], [1]], len(TASKS), axis=1)
    held = SimpleNamespace(labels=labels, groups=np.array(["only", "only"]))
    row = evaluate(held, {"v5_specialized": labels, "inverted": 1 - labels}, 100)[TASKS[0]]
    assert row["groups"] == 1
    assert row["methods"]["inverted"]["auc"] == 0
    assert row["methods"]["inverted"]["delta_auc_95"] is None


def test_cluster_auc_matches_repeated_rows_with_tied_scores(spans):
    from sklearn.metrics import roc_auc_score
    from v6_probe import cluster_auc

    labels = np.array([1, 1, 0, 1, 0, 0])
    groups = np.array(["a", "b", "c", "c", "a", "b"])
    score = np.array([0.8, 0.4, 0.3, 0.8, 0.4, 0.6])
    weights = np.random.default_rng(20261226).multinomial(3, np.full(3, 1 / 3), 20)
    expected = []
    for row in weights:
        idx = np.repeat(np.arange(6), row[np.unique(groups, return_inverse=True)[1]])
        expected.append(roc_auc_score(labels[idx], score[idx]))
    np.testing.assert_allclose(cluster_auc(labels, score, groups, 20), expected)


def test_matching_linear_pool_keeps_only_target_span(spans):
    import torch
    from v6_probe import stats

    h = torch.tensor([[[5.0], [1.0], [3.0], [11.0]]])
    valid = torch.tensor([[False, True, True, False]])
    torch.testing.assert_close(stats(h, valid), torch.tensor([[2.0, 1.0]]))


def test_cue_training_updates_the_shared_encoder_but_not_the_emotion_classifier(spans, tmp_path):
    import torch
    from train_v6 import ConversationBatches

    from adaptive_s2s.streaming_affect import ConversationHead, EncoderConfig, StreamingAffect

    rng = np.random.default_rng(0)
    archive = tmp_path / "auxiliary.npz"
    fields = dict(ticks=[6, 2, 5], length=[4, 1, 2], frames=rng.integers(-25, 25, (52, 42), dtype=np.int8),
                  labels=np.array([[0] * 9, [1] * 9, [0] * 3 + [-1] * 6]), sha="abc")
    np.savez(archive, split="validation", **fields)
    with pytest.raises(ValueError, match="training split"):
        ConversationBatches(archive, "cpu", 17)
    np.savez(archive, split="train", **fields)
    data = ConversationBatches(archive, "cpu", 17)
    with torch.random.fork_rng():
        torch.manual_seed(17)
        model = StreamingAffect(EncoderConfig(width=32, layers=1))
        head = ConversationHead(32)
        loss = data.loss(model, head, 6)
        assert torch.isfinite(loss)
        loss.backward()
        assert head.readout[1].weight.grad.abs().sum() > 0
        assert model.frame[0].weight.grad.abs().sum() > 0
        assert model.head[1].weight.grad is None
