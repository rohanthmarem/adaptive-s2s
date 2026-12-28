import numpy as np
import pytest

from scripts import v6_chunk_probe as probe
from scripts.v6_cache import save


def test_bound_to_original_cut_order():
    base = list(probe.schedule("adapted_fused", probe.reference_splits()))
    assert [(m["mode"], m["repeat"]) for _, m, _ in base] == [
        (mode, i) for mode in probe.study.DESIGN["surrey"]["protocols"] for i in range(3)
    ]
    assert len({p for p, _, _ in base}) == 12
    for _, m, cuts in base:
        assert {i for t in cuts for i in t[2]} == set(range(480))
        assert m["cut"] == probe.surrey.split_id(cuts)
        assert m["arm"] == "adapted_fused"


def test_blocks_reordered_actors_or_missing_repeats():
    values = probe.reference_splits()
    altered = {k: list(v) for k, v in values.items()}
    altered["unseen"] = altered["unseen"][:-1]
    with pytest.raises(ValueError):
        list(probe.schedule("adapted", altered))
    changed = {k: list(v) for k, v in values.items()}
    changed["unseen"][-1] = "0" * 64
    with pytest.raises(ValueError):
        list(probe.schedule("adapted", changed))
    with pytest.raises(ValueError):
        list(probe.schedule("other", values))


def test_frozen_binding_rejects_replaced_archive_or_marker(tmp_path):
    x = np.arange(12, dtype=np.float64).reshape(3, 4)
    path = tmp_path / "pilot.npz"
    save(path, {"case": "control"}, {"states": x})
    info = probe.record(path)
    assert probe.bound(path, info) == path
    manifest = path.with_suffix(".json")
    raw = manifest.read_bytes()
    manifest.write_bytes(raw + b" ")
    with pytest.raises(ValueError):
        probe.bound(path, info)
    manifest.write_bytes(raw)
    path.write_bytes(path.read_bytes() + b"junk")
    with pytest.raises(ValueError):
        probe.bound(path, info)


def test_rejects_unbound_and_linked_inputs(tmp_path):
    path = tmp_path / "local.npz"
    with pytest.raises(ValueError):
        probe.record(path)
    save(path, {"tag": "s"}, {"x": np.ones(2)})
    alias = tmp_path / "other.npz"
    alias.symlink_to(path)
    alias.with_suffix(".json").symlink_to(path.with_suffix(".json"))
    with pytest.raises(ValueError):
        probe.record(alias)


def test_refuses_partial_polish_and_missing_speaker_axis():
    lengths = np.ones(5, dtype=np.int64)
    pooled = np.zeros((5, 1536), dtype=np.float64)
    assert probe.polish_matrix("adapted", pooled, lengths, 5) is pooled
    for arm, v, n in [
        ("adapted", pooled.astype("f4"), lengths),
        ("converted_fused", pooled, lengths),
        ("other", pooled, lengths),
        ("adapted", pooled, lengths[:-1]),
        ("adapted", pooled, np.array([1, 2, 3, 1, 0])),
    ]:
        with pytest.raises(ValueError):
            probe.polish_matrix(arm, v, n, 5)
