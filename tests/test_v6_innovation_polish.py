import copy
import hashlib
import io

import numpy as np
import pytest
import soundfile as sf

from scripts import v6_innovation_polish as pl


def wave(i=0, samples=5300, sr=24000):
    buf = io.BytesIO()
    sf.write(buf, np.random.default_rng(i).normal(0, 0.08, samples), sr, format="wav")
    return buf.getvalue()


def entries():
    return [
        {
            "file_id": f"S{i}_{m}_{j}",
            "speaker_id": f"S{i}",
            "normalized_text": t,
            "emotion": m,
            "audio": {"path": "do_not_load", "bytes": wave(4 * i + 2 * j + k)},
        }
        for i in range(3)
        for j, t in enumerate(("tak", "nie"))
        for k, m in enumerate(("fear", "neutral"))
    ]


def panel():
    return {"n": 12, "speakers": 3, "labels": {"fear": 6, "neutral": 6}}


def test_ordered_pcm_and_metadata_are_bound_independently_of_text_storage():
    x = entries()
    waves, rows, proof = pl.collect(iter(x), panel())
    assert len(waves) == 12
    assert all(len(w) == 3533 for w in waves)
    assert np.array_equal(rows[:4], [[0, 1, 0], [0, 1, 1], [0, 0, 0], [0, 0, 1]])
    assert proof["speakers"] == 3 and proof["pairs"] == 6 and proof["clips"] == 12
    assert proof["ticks"] == 24
    assert proof["distinct_texts"] == 2
    assert proof["by_speaker_label"] == [[2, 2], [2, 2], [2, 2]]
    assert "neutral" not in str(proof) and "tak" not in str(proof)
    assert pl.collect(iter(x), panel())[2] == proof
    reverse = pl.collect(reversed(x), panel())
    assert reverse[2]["pcm"] != proof["pcm"] and reverse[2]["rows"] != proof["rows"]
    assert np.array_equal(reverse[1], rows[::-1])
    x[0]["audio"]["bytes"] = wave(543)
    changed = pl.collect(iter(x), panel())[2]
    assert changed["pcm"] != proof["pcm"] and changed["rows"] == proof["rows"]


@pytest.mark.parametrize(
    "bad",
    [
        "empty",
        "same_pcm",
        "same_id",
        "label",
        "speaker",
        "text",
        "coverage",
        "rows",
        "tiny",
        "stereo",
        "path",
        "unknown",
    ],
)
def test_stop_without_exclusions(bad):
    x = copy.deepcopy(entries())
    a = x[0]
    if bad == "empty":
        x = []
    elif bad == "same_pcm":
        a["audio"] = x[-1]["audio"]
    elif bad == "same_id":
        a["file_id"] = x[2]["file_id"]
    elif bad == "label":
        a["file_id"] = "S0_neutral_0"
    elif bad == "speaker":
        a["speaker_id"] = "S1"
    elif bad == "text":
        a["normalized_text"] = "  "
    elif bad == "coverage":
        x[1]["emotion"] = "fear"
        x[1]["file_id"] = "S0_fear_2"
    elif bad == "rows":
        x.pop()
    elif bad == "tiny":
        a["audio"]["bytes"] = wave(900, 120)
    elif bad == "stereo":
        a["audio"]["bytes"] = wave(900, (5200, 2))
    elif bad == "path":
        a["audio"]["bytes"] = None
    elif bad == "unknown":
        a["emotion"] = "missing"
    with pytest.raises(ValueError):
        pl.collect(iter(x), panel())


def test_source_pinned_only_by_size_and_hash_and_regular_file(tmp_path):
    p = tmp_path / "archive.parquet"
    p.write_bytes(b"abc")
    spec = {"size": 3, "sha": hashlib.sha256(b"abc").hexdigest()}
    pl.verify_file(p, spec)
    for other in (spec | {"size": 5}, spec | {"sha": "9" * 64}):
        with pytest.raises(ValueError):
            pl.verify_file(p, other)
    q = tmp_path / "alias"
    q.symlink_to(p)
    with pytest.raises(ValueError):
        pl.verify_file(q, spec)


def test_parquet_blocks_preserve_supplied_order_and_check_each_hash(monkeypatch, tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    paths = []
    source = entries()
    for i, chunk in enumerate((source[:7], source[7:])):
        path = tmp_path / f"shard_{i}.parquet"
        pq.write_table(pa.Table.from_pylist(chunk), path, row_group_size=2)
        paths.append(
            (
                path,
                {"size": path.stat().st_size, "sha": hashlib.sha256(path.read_bytes()).hexdigest()},
            )
        )
    monkeypatch.setattr(pl, "sources", lambda _: iter(paths))
    assert pl.collect(pl.items(panel()), panel())[2] == pl.collect(source, panel())[2]
    paths[1][0].write_bytes(b"other")
    with pytest.raises(ValueError):
        list(pl.items(panel()))
