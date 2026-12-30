import io
import wave

import numpy as np
import pytest

from scripts import v6_acts_source as a


def wav(samples, rate=16000, width=4):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as f:
        f.setnchannels(1 if samples.ndim == 1 else samples.shape[1])
        f.setsampwidth(width)
        f.setframerate(rate)
        f.writeframes(samples.astype(f"<i{width}").tobytes())
    return stream.getvalue()


def name(kind, tag, p, c):
    return f"{a.DIRECTORY}/{kind}/{a.ACTS[c]}/{p}/{p % 10}{c}{tag}.{a.EXT[kind]}"


def panel(*actors):
    return [
        name(kind, u, p, c)
        for kind in a.EXT
        for u in actors
        for p in range(1, 11)
        for c in a.ACTS
    ]


def test_require_each_format_and_every_delivery():
    x = panel("F001", "M001", "M002")
    x.remove(name("image", "M001", 3, "Q"))
    x.remove(name("Wave", "M002", 1, "E"))
    full, cells = a.inventory(x)
    assert full == ["F001"]
    assert len(cells) == 89
    assert cells[name("Wave", "F001", 10, "Q")] == ("F001", 10, "Q")
    assert a.inventory(reversed(x)) == (full, cells)


def test_reject_clashing_cell_and_noncanonical_wave():
    n = name("Wave", "F001", 1, "S")
    for bad in [
        n.replace("/1/", "/10/"),
        n.replace("1SF", "1EF"),
        n.replace("001", "01"),
        n.replace("1SF", "01SF"),
        n.replace("Wave", "../Wave"),
        n.upper(),
        n,
    ]:
        with pytest.raises(ValueError):
            a.inventory([*panel("F001"), bad])


def test_companion_alias_does_not_relabel():
    names = panel("F001", "F002")
    ix = names.index(name("Matrix", "F002", 2, "E"))
    names[ix] = names[ix].replace("F002", "F002a")
    assert a.inventory(names)[0] == ["F001"]


def test_order_opaque_and_disjoint():
    keys, cells = a.inventory(panel("F001", "F002", "M001"))
    rows = a.selection(keys, cells, 2)
    assert len(rows) == 2 * 18 + 12
    assert len({x.row_id for x in rows}) == 48
    assert [x.row_id for x in rows] == sorted(x.row_id for x in rows)
    assert sum(x.split == "train" for x in rows) == 36
    assert all((x.actor < 2) == (x.phrase <= 6) for x in rows)
    assert all(len(x.row_id) == 32 for x in rows)


@pytest.mark.parametrize("rate,channels", [(16000, 1), (16000, 2), (48000, 1)])
def test_valid_and_short(rate, channels):
    n = rate * 96 // 100
    u = np.full((n + 30, channels), 2**30, dtype="<i4")
    if channels == 2:
        u[:, 0] = 0
    c = a.decode(wav(u, rate))
    assert c.native == (rate == 16000 and channels == 1)
    assert c.samples.dtype == np.float32 and c.samples.shape == (15360,)
    np.testing.assert_allclose(c.samples[22:], 0.5 / channels, atol=1e-6)
    assert a.decode(wav(u[: n - 1], rate)).samples is None
    assert a.decode(wav(u[:n], rate)).samples is not None


def test_sample_cut_and_each_tick_causal():
    x = np.random.default_rng(8).integers(-(2**30), 2**30, 48000)
    base = a.decode(wav(x, 48000))
    for k in (1280, 5120, 10240, 15360):
        changed = x.copy()
        changed[k * 3 :] *= -1
        c = a.decode(wav(changed, 48000))
        assert base.pcm != c.pcm
        np.testing.assert_array_equal(base.samples[:k], c.samples[:k])


def test_anti_alias():
    t = np.arange(48000) / 48000
    amplitudes = [
        np.std(a.decode(wav(np.sin(2 * np.pi * f * t) * (2**30), 48000)).samples[40:])
        for f in [1000, 14000]
    ]
    assert amplitudes[0] > 0.34 and amplitudes[1] < 0.002


def test_bad_format_refused():
    for raw in [
        wav(np.ones(16000), 8000),
        wav(np.ones(16000), width=2),
        wav(np.ones((48000, 2)), 48000),
        wav(np.ones(16000))[:-6],
    ]:
        with pytest.raises(ValueError):
            a.decode(raw)


def test_reject_collisions():
    x = np.arange(16000, dtype="<i4")
    pairs = [wav(x), wav(x + 1)]
    seen = a.Unique()
    for raw in pairs:
        seen.add(raw, a.decode(raw))
    with pytest.raises(ValueError, match="WAV"):
        seen.add(pairs[0], a.decode(pairs[0]))
    tail = wav(np.concatenate((x, [1, 2])))
    with pytest.raises(ValueError, match="prefix"):
        seen.add(tail, a.decode(tail))


def test_whole_group_veto():
    group = np.repeat([1, 2, 3], 3)
    include = np.array([True, False, True, True, True, True, True, True, False])
    order = np.array([8, 5, 1, 3, 2, 7, 0, 6, 4])
    valid = a.whole(group[order], include[order])
    assert np.array_equal(valid, group[order] == 2)
    with pytest.raises(ValueError):
        a.whole(group[:-1], include[:-1])


def test_convert_orders_scrambled_members_and_removes_invalid_triplet(tmp_path):
    rows = [
        a.Cell(str(i), i // 3, 1, i % 3, "train", bytes([i]) * 32) for i in range(6)
    ]
    data = [wav(np.full(10000 if i == 4 else 16000, 2**27 * (i + 1))) for i in range(6)]
    dest = tmp_path / "ticks"
    valid, native, headers = a.convert(
        rows, ((x.name, y) for x, y in reversed(list(zip(rows, data)))), dest
    )
    assert valid.tolist() == [True] * 3 + [False] * 3
    assert native.all()
    buf = np.fromfile(dest, "<f4").reshape(6, 15360)
    assert buf[:, 0].tolist() == [1 / 16, 2 / 16, 3 / 16, 0, 0, 0]
    assert not buf[3:].any()
    assert headers == {"PCM32LE": [[16000, 1, 6]], "below_960ms": 1}
    with pytest.raises(FileExistsError):
        a.convert(rows, [], dest)
    with pytest.raises(ValueError, match="Incomplete conversion"):
        a.convert(rows, [], tmp_path / "incomplete")


def test_native_triplet_and_metadata_isolation(tmp_path):
    rows = [a.Cell(str(i), 111, 3, i, "train", bytes([i]) * 32) for i in range(3)]
    data = [
        wav(np.full((16000, 2 if i == 1 else 1), 2**27 * (i + 1))) for i in range(3)
    ]
    valid, native, _ = a.convert(
        rows, ((x.name, y) for x, y in zip(rows, data)), tmp_path / "pack"
    )
    assert not native.any() and valid.all()
    meta = a.tables(rows, valid, native)
    assert meta["id"].shape == (3, 32) and meta["id"].dtype == np.uint8
    assert meta["actor"].dtype == np.int32 and meta["phrase"].tolist() == [3] * 3
    assert meta["act"].dtype == np.uint8 and meta["act"].tolist() == [0, 1, 2]
