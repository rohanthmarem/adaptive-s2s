from __future__ import annotations

from pathlib import Path

from adaptive_s2s import causal_prosody as cp


def test_default_causal_model_prefers_rank_and_excludes_unranked_v5(tmp_path: Path, monkeypatch) -> None:
    assert cp.DEFAULT_CAUSAL_MODEL == Path("out/causal_prosody_v5_rank/student.pt")
    assert Path("out/causal_prosody_v5/student.pt") not in cp.FALLBACK_CAUSAL_MODELS

    loaded: list[Path] = []

    def fake_load(path: Path = cp.DEFAULT_CAUSAL_MODEL):
        loaded.append(Path(path))
        return object(), cp.ProsodyQuantiles(), "fake"

    monkeypatch.setattr(cp, "load_causal_student", fake_load)
    monkeypatch.chdir(tmp_path)

    v5_path = Path("out/causal_prosody_v5/student.pt")
    v5_path.parent.mkdir(parents=True, exist_ok=True)
    v5_path.write_bytes(b"v5")

    analyzer_no_auto_v5 = cp.CausalProsodyAnalyzer.from_checkpoint()
    assert analyzer_no_auto_v5.student is None
    assert loaded == []

    analyzer_explicit_v5 = cp.CausalProsodyAnalyzer.from_checkpoint(v5_path)
    assert analyzer_explicit_v5.student is not None
    assert loaded == [v5_path]

    v4_path = Path("out/causal_prosody_v4/student.pt")
    v4_path.parent.mkdir(parents=True, exist_ok=True)
    v4_path.write_bytes(b"v4")

    loaded.clear()
    analyzer_default = cp.CausalProsodyAnalyzer.from_checkpoint()
    assert analyzer_default.student is not None
    assert loaded == [v4_path]

    cp.DEFAULT_CAUSAL_MODEL.parent.mkdir(parents=True)
    cp.DEFAULT_CAUSAL_MODEL.write_bytes(b"rank")
    loaded.clear()
    cp.CausalProsodyAnalyzer.from_checkpoint()
    assert loaded == [cp.DEFAULT_CAUSAL_MODEL]
