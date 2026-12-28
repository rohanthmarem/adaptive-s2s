import numpy as np
import pytest
import torch

from adaptive_s2s.affect_runtime import BridgeTicks
from scripts import v6_listener_reply_data as data
from scripts.v6_cache import save


def reference(ticks=(7, 4)):
    x = np.zeros((len(ticks), 2, 324), np.float32)
    for row, n in zip(x, ticks, strict=True):
        for i in range((n + 3) // 4):
            row[i, :320] = np.arange(320, dtype=np.float32) * 0.0001
            row[i, -4:] = [min(n, 4 * (i + 1)) * 0.08, min(4, n - 4 * i) * 0.08, 0.11, 0.22]
    return x


def cues(x):
    values = np.zeros((*x.shape[:2], 12), np.float32)
    values[:, :, -4:] = x[:, :, -4:]
    active = x[:, :, -3] > 0
    values[active, :8] = np.arange(8, dtype=np.float32) - 3.5
    return values


def raw(x):
    y = np.zeros((*x.shape[:2], 1092), np.float32)
    y[:, :, :320] = x[:, :, :320]
    y[:, :, -4:] = x[:, :, -4:]
    return y


@pytest.mark.parametrize("arm", ["compact", "converted", "anchor", "raw"])
def test_check_requires_exact_clock_and_aligned_features(arm):
    ref = reference()
    x = raw(ref) if arm == "raw" else cues(ref)
    assert data.check(arm, x, ref) == 0
    for bad in (x[:1], x.astype(float), x[:, :, :-1], x * np.nan):
        with pytest.raises(ValueError):
            data.check(arm, bad, ref)
    for col in (-4, -3, -2, -1, 0):
        bad = x.copy()
        bad[0, 0, col] += 0.05
        with pytest.raises(ValueError):
            data.check(arm, bad, ref)
    bad = x.copy()
    bad[1, 1, 0] = 0.1
    with pytest.raises(ValueError):
        data.check(arm, bad, ref)


def test_only_permitted_roundoff_can_be_canonicalized():
    ref = reference()
    got = raw(ref[:1])
    got[0, 0, 1091] += 0.00001
    got[0, 0, 128] += 0.0002
    fixed, gap = data.aligned("raw", got, ref[0])
    assert fixed.shape == (2, 1092)
    assert 0 < gap < 0.00004
    assert np.array_equal(fixed[:, -4:], ref[0, :, -4:])
    assert data.check("raw", fixed[None], ref[:1]) > 0
    got[0, 0, -2] += 0.001
    with pytest.raises(ValueError):
        data.aligned("raw", got, ref[0])
    for bad in (got[0], got[:, :1], got[:, :, 1:]):
        with pytest.raises(ValueError):
            data.aligned("raw", bad, ref[0])


def test_padding_does_not_create_new_audio_tokens():
    x = reference()
    got = cues(x)[1:, :1]
    fixed, error = data.aligned("compact", got, x[1])
    assert error == 0
    assert not fixed[1].any()
    with pytest.raises(ValueError):
        data.aligned("compact", got, x[0])


def test_metadata_pins_only_declared_arms():
    assert set(data.BRANCHES) == {"adapted", "converted"}
    assert data.head_keys("adapted") == ("compact", "anchor", "raw")
    assert data.head_keys("converted") == ("converted",)
    assert data.design()["primary"] == "compact"
    for invalid in ("test", "raw", "../foo"):
        with pytest.raises(ValueError):
            data.head_keys(invalid)
    with pytest.raises(ValueError):
        data.path("held", "compact")
    with pytest.raises(ValueError):
        data.path("train", "random")


def test_shard_replay_denies_changes_before_new_compute(tmp_path):
    path = tmp_path / "one.npz"
    marker = {"source": "AAA", "start": 0}
    x = reference()
    expected = {"converted": cues(x), "clock": np.zeros(1, np.float32)}
    save(path, marker, expected)
    got = data.shard(path, marker, "converted", x, False)
    np.testing.assert_array_equal(got["converted"], expected["converted"])
    with pytest.raises(ValueError):
        data.shard(path, marker | {"source": "BBB"}, "converted", x, True)
    assert data.shard(tmp_path / "new.npz", marker, "converted", x, True) is None
    with pytest.raises(ValueError):
        data.shard(tmp_path / "new.npz", marker, "converted", x, False)
    with pytest.raises(ValueError):
        data.shard(path, marker, "adapted", x, True)
    path.write_bytes(path.read_bytes() + b"unexpected")
    with pytest.raises(ValueError):
        data.shard(path, marker, "converted", x, True)


def test_replayed_turn_uses_real_tick_counts_and_raw_features():
    class Example:
        def push(self, wav):
            assert wav.shape == (7 * 1280,)

        def bridge_ticks(self):
            return BridgeTicks(
                torch.arange(8).float().expand(7, -1) - 3.5,
                torch.full((7,), 0.11),
                torch.full((7,), 0.22),
            )

        def anchor_ticks(self):
            return self.bridge_ticks()

        def raw_ticks(self):
            raw = torch.zeros(7, 1088)
            raw[:, :320] = torch.arange(320).float() * 0.0001
            return BridgeTicks(raw, torch.full((7,), 0.11), torch.full((7,), 0.22))

    class Model:
        def stream(self):
            return Example()

    ref = reference()[0]
    x = np.zeros(7 * 1280, np.float32)
    fields, error = data.extract(Model(), "adapted", x, ref)
    assert set(fields) == {"raw", "compact", "anchor"}
    assert error < 1e-6
    assert fields["raw"].shape == (2, 1092)
    np.testing.assert_array_equal(fields["anchor"], fields["compact"])
    np.testing.assert_allclose(fields["raw"][:, :320], ref[:, :320], atol=1e-7)
    other, _ = data.extract(Model(), "converted", x, ref)
    assert set(other) == {"converted"}
