from types import SimpleNamespace

import numpy as np
import pytest

from scripts import v6_crosswave_portable as cf


def group():
    ticks = np.array([1, 2, 1], dtype=np.int64)

    def read(i):
        x = np.full(int(ticks[i]) * 1280, i + 1, np.float32) / 4
        return x, cf.audio.array_hash(x)

    return SimpleNamespace(
        names=["a", "b", "c"], read=read, ranks={0: 0, 2: 1}, ticks=ticks
    )


def synthetic(pcm, ticks, model):
    return np.full((int(ticks[0]) * 4, 512), pcm[0][0], np.float16)


def cached():
    return [np.full((4, 512), x, np.float16) for x in (0.25, 0.75)]


def test_published_block_is_only_ordered_anonymous_features(monkeypatch, tmp_path):
    monkeypatch.setattr(cf.inputs, "convolve", synthetic)
    rec = group()
    built = cf.block(tmp_path, (0, 0, 0, 3), rec, None, {}, cached(), False)
    assert built["ticks"] == 4 and built["hi"] == 3
    with np.load(cf.disk.packet(tmp_path, 0)) as pack:
        assert set(pack.files) == {"lengths", "frames"}
        assert pack["lengths"].tolist() == [4, 8, 4]
        np.testing.assert_array_equal(
            pack["frames"][:, 7], np.repeat([0.25, 0.5, 0.75], [4, 8, 4])
        )
    assert cf.block(tmp_path, (0, 0, 0, 3), rec, None, {}, None, True) == built
    assert cf.block(tmp_path, (0, 0, 0, 3), rec, None, {}, cached(), False) == built
    rec.names.reverse()
    with pytest.raises(ValueError):
        cf.block(tmp_path, (0, 0, 0, 3), rec, None, {}, cached(), False)


def test_independent_replay_detects_bad_training_reuse(monkeypatch, tmp_path):
    monkeypatch.setattr(cf.inputs, "convolve", synthetic)
    faulty = cached()
    faulty[1][0, 0] += 0.25
    cf.block(tmp_path, (0, 0, 0, 3), group(), None, {}, faulty, False)
    with pytest.raises(ValueError):
        cf.block(tmp_path, (0, 0, 0, 3), group(), None, {}, None, True)


def test_replay_tracks_whole_file_even_if_visible_ticks_unchanged(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(cf.inputs, "convolve", synthetic)
    rec = group()
    cf.block(tmp_path, (0, 1, 64, 66), rec, None, {}, cached(), False)
    source = rec.read
    rec.read = lambda i: (source(i)[0], "e" * 64)
    with pytest.raises(ValueError):
        cf.block(tmp_path, (0, 1, 64, 66), rec, None, {}, None, True)


@pytest.mark.parametrize(
    "bad", ["nan", "overfull", "partial", "short", "long", "zero", "extra"]
)
def test_rejects_inconsistent_pcm_or_packets(monkeypatch, tmp_path, bad):
    rec = group()
    if bad == "zero":
        rec.ticks[0] = 0
    if bad == "long":
        rec.ticks[0] = 257
    source = rec.read

    def read(i):
        x, h = source(i)
        if bad == "nan":
            x.fill(float("nan"))
        if bad == "overfull":
            x.fill(2)
        return x[:-1] if bad == "partial" else x, h

    rec.read = read

    def changed(*args):
        y = synthetic(*args)
        return (
            y[:-1]
            if bad == "short"
            else np.pad(y, ((0, 1), (0, 0)))
            if bad == "extra"
            else y
        )

    monkeypatch.setattr(cf.inputs, "convolve", changed)
    with pytest.raises(ValueError):
        cf.block(tmp_path, (0, 0, 0, 3), rec, None, {}, None, False)


def test_training_cache_validates_each_shard_and_order(monkeypatch, tmp_path):
    monkeypatch.setattr(cf.inputs, "packet", lambda name: tmp_path / name)
    monkeypatch.setattr(cf.inputs, "groups", lambda ticks: iter([(0, 2), (2, 3)]))
    paths = []
    files = {}
    for i, ticks in enumerate(([1, 2], [3])):
        p = tmp_path / f"features_{i:03}.npz"
        count = np.array(ticks, dtype=np.int64) * 4
        frame = np.repeat(np.arange(i * 2, i * 2 + len(ticks)), count)
        np.savez(
            p,
            frames=np.broadcast_to(frame[:, None], (len(frame), 512)).astype("f2"),
            lengths=count,
        )
        paths.append(p)
        files[p.name] = cf.digest(p)
    bank = cf.Reuse([1, 2, 3], files)
    for j in (0, 1, 2, 0, 2):
        assert bank[j].shape == ((j + 1) * 4, 512)
        assert (bank[j] == j).all()
    with pytest.raises(IndexError):
        bank[-1]
    paths[0].write_bytes(b"invalid")
    with pytest.raises(ValueError):
        bank[1]


def test_held_split_requires_committed_fit(monkeypatch, tmp_path):
    monkeypatch.setattr(cf, "FIT", tmp_path / "absent.json")
    monkeypatch.setattr(cf, "prerequisites", lambda: ({}, {}))
    with pytest.raises(ValueError, match="fit"):
        cf.design("italian")
    with pytest.raises(ValueError):
        cf.receipt("../extra")


def test_replay_rejects_same_interpreter(monkeypatch):
    monkeypatch.setattr(cf, "BUILT", {"development"})
    with pytest.raises(ValueError, match="fresh"):
        cf.process("development", 1, True)


def test_fresh_process_roundtrip_with_two_groups(tmp_path, monkeypatch):
    from contextlib import nullcontext

    split = "italian"
    plan = {
        "ordering": {"groups": {split: [3, 3]}, "step": 2},
        "reuse": {"rows": 0},
        "feature": {"worker_frame_limit": 1024},
    }
    stub = tmp_path / "proof.json"

    def recordings(*args):
        rec = group()
        rec.ranks = {}
        return nullcontext([rec, rec])

    monkeypatch.setattr(cf, "design", lambda *a, **kw: (plan, {"split": split}))
    monkeypatch.setattr(cf, "receipt", lambda _: stub)
    monkeypatch.setattr(cf, "committed", lambda p: cf.json.loads(p.read_bytes()))
    monkeypatch.setattr(cf, "ROOT", tmp_path)
    monkeypatch.setattr(cf, "BUILT", set())
    monkeypatch.setattr(cf.audio, "recordings", recordings)
    monkeypatch.setattr(cf.apple, "load", lambda: None)
    monkeypatch.setattr(cf.inputs, "convolve", synthetic)
    assert cf.process(split, 10, False)
    assert not stub.exists()
    cf.BUILT.clear()
    assert cf.process(split, 10, True)
    packs = cf.segments(split)
    assert len(packs) == 4
    assert [p[1]["lo"] for p in packs] == [0, 2, 3, 5]
    assert sum(p[1]["ticks"] for p in packs) == 8
    packs[0][0].write_bytes(b"changed")
    with pytest.raises(ValueError):
        cf.frozen(split)


def test_seal_requires_every_reused_clip_and_fixed_corpus_ticks():
    plan = {
        "ordering": {"groups": {"development": [7106, 5568]}, "step": 64},
        "feature": {"worker_frame_limit": 1024},
        "reuse": {"rows": 5778},
    }
    parts = [
        {
            "lo": a,
            "hi": b,
            "group": g,
            "ticks": 32 * (b - a),
            "sha": "b" * 64,
            "local": "c" * 64,
        }
        for g, _, a, b in cf.disk.layout(plan["ordering"], "development")
    ]
    for j in range(7):
        parts[j]["ticks"] += 8900
    parts[7]["ticks"] += 468136 - sum(b["ticks"] for b in parts)
    stamp = {"split": "development"}
    seal = {
        "inputs": stamp,
        "rows": 12674,
        "ticks": 468136,
        "reused": 5778,
        "blocks": parts,
    }
    cf.validate(seal, stamp, plan)
    with pytest.raises(ValueError):
        cf.validate(seal | {"reused": 0}, stamp, plan)
    parts[0]["ticks"] -= 1
    with pytest.raises(ValueError):
        cf.validate(seal | {"ticks": 468135}, stamp, plan)
