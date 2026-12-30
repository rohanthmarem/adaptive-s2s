from dataclasses import replace

import numpy as np
import pytest

from scripts import v6_acts_clean as c
from scripts import v6_acts_source as wave


def cells():
    return [
        wave.Cell(
            str(i),
            i // 6,
            i // 3 % 2 + 1,
            i % 3,
            "train" if i < 12 else "held",
            wave.sha(bytes([i])),
        )
        for i in range(18)
    ]


def panel():
    return {key: [wave.sha(bytes([i])) for i in range(18)] for key in c.KEYS}


def test_both_sides_and_all_lines_of_aliased_actors_are_excluded():
    domains = panel()
    domains["PCM"][13] = domains["PCM"][3]
    allowed, stats = c.mask(cells(), domains)
    assert allowed.tolist() == [False] * 6 + [True] * 6 + [False] * 6
    assert stats["cross_split_groups"] == {"PCM": 1, "WAV": 0, "prefix": 0}
    assert stats["actors_cross_key"] == 2


def test_triplet_only_within_key_and_no_keep_first():
    d = panel()
    d["WAV"][1] = d["WAV"][2] = d["WAV"][0]
    d["prefix"][7] = d["prefix"][10]
    d["prefix"][15] = d["prefix"][16] = None
    ok, stats = c.mask(cells(), d)
    assert (
        ok.tolist() == [False] * 3 + [True] * 3 + [False] * 6 + [True] * 3 + [False] * 3
    )
    assert stats["rows_in_repeated_groups"] == {"WAV": 3, "prefix": 2, "PCM": 0}
    assert stats["actors_cross_key"] == 0
    assert stats["short"] == 2
    perm = np.random.default_rng(38).permutation(18)
    mask, other = c.mask(
        [cells()[i] for i in perm], {k: [v[i] for i in perm] for k, v in d.items()}
    )
    assert other == stats and np.array_equal(mask, ok[perm])


def test_malformed_signatures_fail():
    for field, value in [("PCM", None), ("WAV", b"bad"), ("prefix", float("nan"))]:
        d = panel()
        d[field][0] = value
        with pytest.raises(ValueError):
            c.mask(cells(), d)
    with pytest.raises(ValueError):
        c.mask(cells(), {})
    with pytest.raises(ValueError):
        c.mask(cells()[:-1], panel())
    rows = cells()
    rows[0] = replace(rows[0], act=2)
    with pytest.raises(ValueError):
        c.mask(rows, panel())


def test_output_suppression_includes_every_unused_sample(tmp_path):
    rows = cells()
    data = {
        row.name: np.full(wave.SAMPLES, (i + 1) / 32, dtype="<f4")
        for i, row in enumerate(rows)
    }
    data["6"] = data["7"]

    def audio(raw):
        v = data[raw.decode()]
        return wave.Audio(16000, 1, wave.sha(raw), v if raw != b"2" else None)

    output = tmp_path / "mono.f32"
    ok, native, stats, headers = c.convert(
        rows, ((x.name, x.name.encode()) for x in reversed(rows)), output, decode=audio
    )
    assert ok.tolist() == [False] * 3 + [True] * 3 + [False] * 3 + [True] * 9
    assert native.all()
    assert stats["groups"]["prefix"] == 1 and stats["short"] == 1
    assert headers == {"PCM32LE": [[16000, 1, 18]], "below_960ms": 1}
    pcm = np.fromfile(output, "<f4").reshape(18, -1)
    assert not pcm[~ok].any()
    assert np.array_equal(pcm[ok], np.stack(list(data.values()))[ok])
    with pytest.raises(ValueError):
        c.convert(rows, [], tmp_path / "truncated", decode=audio)


def test_binding_rejects_any_prior_drift(monkeypatch):
    import json

    def read(p):
        value = json.loads(p.read_bytes())
        if p == c.VETO:
            value["scored"] = True
        return value

    monkeypatch.setattr(c, "committed", read)
    with pytest.raises(ValueError):
        c.binding()


def test_sealed_tamper(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "HOME", tmp_path)
    monkeypatch.setattr(c, "binding", lambda: {"a": 8})
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    p = inputs / "actor.npy"
    p.write_bytes(b"1234")
    report = {"files": wave.digests(inputs), "binding": {"a": 8}, "study": "P54C"}
    monkeypatch.setattr(c, "committed", lambda _: report)
    assert c.sealed() == report
    p.write_bytes(b"123")
    with pytest.raises(ValueError):
        c.sealed()
