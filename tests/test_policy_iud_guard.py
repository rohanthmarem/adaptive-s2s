import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from policy_iud import SOURCE, TREE, save
from policy_iud import blocks
from policy_iud.audio import AUDIO
from policy_iud.audit import match
from policy_iud.capture import segment
from policy_iud.options import CHOICES, KEY, REQUESTS, TRAIN
from policy_iud.run import MIB, blind, protected, reason, slot, worker


def test_guard_blocks_early_model_load_and_uses_stricter_preflight_than_live():
    sample = SimpleNamespace(pressure=1, available=8.5, free=800)
    assert reason(sample, 0, 0, 70., False) is None
    assert reason(sample, 1, 0, 70., False) == "swap_growth"
    sample.available = 7.4
    assert reason(sample, 0, 0, 70., False) == "headroom"
    assert reason(sample, 8, 0, 70., True) is None
    assert reason(sample, 8.01, 0, 70., True) == "swap_growth"
    assert reason(sample, 0, 2016 * MIB, 70., True) == "memory_cap"
    assert reason(sample, 0, 0, 3., True) == "deadline"
    sample.pressure = 2
    assert reason(sample, 0, 0, 70., True) == "pressure"
    sample.pressure, sample.free = 1, 799
    assert reason(sample, 0, 0, 70., True) == "headroom"
    with pytest.raises(SystemExit, match="Outside approved"):
        slot("2000-01-01T01:00:00Z", "2000-01-01T02:00:00Z")
    with pytest.raises(SystemExit, match="supervised"):
        worker("asr")


def test_preseal_workers_block_held_labels_and_source_names_even_for_raw_open():
    for path in (KEY, TREE, SOURCE / "author" / "answer.txt", SOURCE / "wav" / ".." / "answer"):
        assert protected(path)
        with pytest.raises(PermissionError):
            blind("open", (str(path).encode(), "r", 0))
    for path in (AUDIO / "hash.wav", CHOICES, REQUESTS, TRAIN, 2):
        assert not protected(path)
        blind("open", (path, "r", 0))


def test_checkpoint_cannot_be_reused_across_recordings_source_versions_or_changed_arrays(tmp_path, monkeypatch):
    lock = tmp_path / "protocol.json"
    save(lock, {"version": 1})
    monkeypatch.setattr(blocks, "LOCK", lock)
    monkeypatch.setattr(blocks, "OUT", tmp_path)
    batch = ({"id": "sample", "digest": "pcm"},)
    arrays = {"ticks": np.asarray([2])}
    blocks.store("v5", 0, batch, arrays)
    assert blocks.ready("v5", 0, batch)
    blocks.store("v5", 0, batch, arrays)
    with pytest.raises(ValueError, match="replace"):
        blocks.store("v5", 0, batch, {"ticks": np.asarray([3])})
    with pytest.raises(ValueError, match="order"):
        blocks.ready("v5", 0, ({"id": "other"},))
    changed = tmp_path / "other.json"
    save(changed, {"version": 2})
    monkeypatch.setattr(blocks, "LOCK", changed)
    with pytest.raises(ValueError, match="order"):
        blocks.ready("v5", 0, batch)
    monkeypatch.setattr(blocks, "LOCK", lock)
    blocks.block_path("v5", 0).write_bytes(b"damaged")
    with pytest.raises(ValueError, match="Changed"):
        blocks.ready("v5", 0, batch)


def test_unequal_clips_split_at_the_exact_encoder_clock():
    values = np.arange(20).reshape(10, 2)
    first, second = segment(values, np.asarray([2, 3]), 2)
    assert first.shape == (4, 2)
    assert second[0].tolist() == [8, 9]
    with pytest.raises(ValueError):
        segment(values, np.asarray([2, 4]), 2)
    with pytest.raises(ValueError):
        segment(values, np.asarray([-1, 6]), 2)


def test_postscore_metadata_diagnostic_retains_ambiguous_or_conflicting_roles():
    entry = {
        "words": ["a", "key"], "entities": [[1, 2]],
        "options": [{"roles": [[1, 0]]}, {"roles": [[-1, 1]]}],
    }
    assert match(entry, 0, b"a 0\nkey 1") == "intended_only"
    assert match(entry, 1, b"a 0\nkey 1") == "opposite_only"
    assert match(entry, 1, b"a 0\nkey 0") == "neither"
    assert match(entry, 1, b"a 0\nbeet 1") == "words_differ"
    entry["options"][1]["roles"][0] = [1, 1]
    assert match(entry, 1, b"a 0\nkey 1") == "indistinguishable"
