import io
import sqlite3

import pytest

from scripts.v6_nv_index import align, assign, excerpt, records


def test_split_holds_one_recording_together():
    assert assign("MSP-PODCAST_1234") == assign("MSP-PODCAST_1234")
    assert {assign(f"MSP-PODCAST_{x:04}") for x in range(256)} == {"train", "dev", "hold"}


def test_exact_label_join_excludes_unrelated_metadata():
    db = sqlite3.connect(":memory:")
    records(db)
    assert excerpt(db, "./Test/other.flac", b"ignore", {}, set()) is False
    assert excerpt(db, "Scaling_10/MSP-PODCAST_03/MSP-PODCAST_03_4.flac", b"ignore", {}, set()) is False
    with pytest.raises(ValueError, match="path"):
        excerpt(db, "Scaling_10/MSP-PODCAST_03/MSP-PODCAST_04_4.flac", b"noise", {}, set())
    import numpy as np
    import soundfile as sf

    dst = io.BytesIO()
    sf.write(dst, np.zeros(32000), 16000, format="FLAC")
    name = "Scaling_10/MSP-PODCAST_03/MSP-PODCAST_03_4.flac"
    assert excerpt(db, name, dst.getvalue(), {"MSP-PODCAST_03": "cc-by"}, {"MSP-PODCAST_03_4"})
    row = {"Document": "MSP-PODCAST_03", "Part Number": "4", "total time": "2.0", "Valence": "0.2",
           "Arousal": "0.7", "Dominance": "0.4", "text": "unused", "Neutral": "nan", "NUM_SPKS": "1"}
    assert not align(db, dict(row, Document="MSP-PODCAST_04"))
    with pytest.raises(ValueError, match="duration"):
        align(db, {**row, "total time": "2.8"})
    with pytest.raises(ValueError, match="finite"):
        align(db, dict(row, Valence="NaN"))
    assert align(db, row)
    assert db.execute("select v, a, d, seen from clips").fetchone() == (0.2, 0.7, 0.4, 1)
    with pytest.raises(ValueError, match="Duplicate"):
        align(db, row)
