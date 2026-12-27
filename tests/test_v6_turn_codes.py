import numpy as np
import pytest

from adaptive_s2s.turn_codes import TurnCodec
from adaptive_s2s.utterance_tokens import ProductVocabulary
from scripts import v6_turn_codes as replay


def codec():
    return TurnCodec(
        ProductVocabulary(
            np.zeros(16, "f"),
            np.ones(16, "f"),
            np.arange(16),
            np.random.default_rng(53).normal(size=(8, 128, 2)).astype("f"),
        )
    )


def test_report_separates_changed_ids_from_changed_records():
    table = codec().table
    ids = np.zeros((3, 8, 8), "u1")
    source = table.decode(ids)
    exact = replay.compare(source, ids, ids, table)
    assert exact["index_agreement"] == exact["packet_agreement"] == 1.0
    assert np.isclose(exact["cosine"], 1.0)
    assert exact["reconstruction_error"] == 0.0
    changed = ids.copy()
    changed[1, 0] = 2
    altered = replay.compare(source, ids, changed, table)
    assert altered["packet_agreement"] == 2 / 3
    assert altered["index_agreement"] == (192 - 8) / 192
    assert 0 < altered["reconstruction_error"]
    assert altered["cosine"] < 1
    with pytest.raises(ValueError):
        replay.compare(source, ids, changed[:1], table)


def test_packing_a_corrupt_vocabulary_is_rejected(tmp_path):
    table = codec().table
    path = tmp_path / "FEMALE.npz"
    np.savez(path, **table.state())
    receipt = {"vocabularies": {"FEMALE": replay.ps.digest(path)}}
    assert replay.reader("FEMALE", receipt, tmp_path).identity == codec().identity
    transposed = table.state()
    transposed["permutation"] = transposed["permutation"][::-1]
    np.savez(path, **transposed)
    with pytest.raises(ValueError):
        replay.reader("FEMALE", receipt, tmp_path)


def test_replay_runs_both_orders_and_hides_clipped_samples():
    flow = []

    class Stream:
        def push(self, block):
            flow.append(len(block))

        def finish(self):
            return b"a" * 64

    data = np.arange(1284, dtype="f")
    assert replay.measure(Stream(), data, 512)[0] == b"a" * 64
    assert flow == [512, 512, 260]
    assert replay.chunks(0) == [512, 1280] and replay.chunks(1) == [1280, 512]


def test_consistency_failure_is_counted_instead_of_ignored():
    one, two = codec().pack(np.ones((8, 8), "u1")), codec().pack(np.zeros((8, 8), "u1"))
    assert replay.stability([one, two], [one, one], codec()) == {
        "trials": 2,
        "unchanged": 1,
        "matching_ids": 64,
        "total_ids": 128,
    }
    with pytest.raises(ValueError):
        replay.stability([one], [one, two], codec())
    with pytest.raises(ValueError):
        replay.stability([one], [two[:40]], codec())
