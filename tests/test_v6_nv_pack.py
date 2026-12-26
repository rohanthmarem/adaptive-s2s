import io
import sqlite3

import numpy as np
import pytest
import soundfile as sf

from scripts import v6_nv_pack as pack
from scripts.v6_nv_index import align, excerpt, records


def test_features_cover_only_complete_ticks_in_source_order(tmp_path):
    db = sqlite3.connect(":memory:")
    records(db)
    for doc, samples, rate in (("001", 16401, 16000), ("002", 88200, 44100)):
        fp = io.BytesIO()
        sf.write(fp, np.sin(np.arange(samples) / 22) * 0.2, rate, format="FLAC")
        key = f"MSP-PODCAST_{doc}"
        assert excerpt(db, f"Scaling_10/{key}/{key}_12.flac", fp.getvalue(), {key: "cc-by"}, set())
        assert align(db, {"Document": key, "Part Number": "12", "total time": samples / rate, "Valence": 0.3,
                          "Arousal": 0.7, "Dominance": 0.5, "NUM_SPKS": "1"})
    rows = db.execute(pack.QUERY.replace("where phase=?", "where 1=1")).fetchall()
    meta = {"source": "abc"}
    path = tmp_path / "shard.npz"

    def extract(x):
        return [np.ones((len(x) // 320, 42), np.float32)]

    record = pack.chunk(db, rows, extract, path, meta)
    assert record["clips"] == 2 and record["ticks"] == 37
    with np.load(path) as data:
        np.testing.assert_array_equal(data["ticks"], [12, 25])
        np.testing.assert_allclose(data["values"], [[0.3, 0.7, 0.5]] * 2)
        assert data["x"].shape == (148, 42)
        assert data["x"].dtype == np.float16
        assert "audio" not in data.files
    assert record == pack.chunk(db, rows, None, path, meta)
    db.execute("update audio set flac=?", (b"changed",))
    with pytest.raises(ValueError, match="audio digest"):
        pack.chunk(db, rows, extract, path, {"source": "different"})
