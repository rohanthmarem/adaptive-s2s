from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import train_causal_v5 as v5


def test_safe_corrcoef_returns_none_for_constant_or_nonfinite() -> None:
    assert v5._safe_corrcoef(np.array([0.0, 1.0, 2.0]), np.array([0.5, 0.5, 0.5])) is None
    assert v5._safe_corrcoef(np.array([0.5, 0.5, 0.5]), np.array([0.0, 1.0, 2.0])) is None
    assert v5._safe_corrcoef(np.array([0.0, np.nan, 2.0]), np.array([0.0, 1.0, 2.0])) is None
    assert v5._safe_corrcoef(np.array([0.0, 1.0, 2.0]), np.array([0.0, np.inf, 2.0])) is None
    assert v5._safe_corrcoef(np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 2.0])) == 1.0


def test_load_oof_fold_normalizes_legacy_nan_summary_atomically(tmp_path: Path) -> None:
    oof_dir = tmp_path / "oof_folds"
    oof_dir.mkdir(parents=True, exist_ok=True)
    (oof_dir / "fold_1.jsonl").write_text(json.dumps({"id": "a"}) + "\n" + json.dumps({"id": "b"}) + "\n")
    summary_path = oof_dir / "fold_1_summary.json"
    summary_path.write_text(
        '{\n  "fold": 1,\n  "n_oof": 2,\n  "val_suite": {\n    "meld_cal": {\n      "valence_r": NaN,\n      "arousal_r": Infinity\n    }\n  }\n}\n'
    )

    loaded = v5._load_oof_fold_if_complete(oof_dir, 1, 2)
    assert loaded is not None
    cues, summary = loaded
    assert len(cues) == 2
    assert summary["val_suite"]["meld_cal"]["valence_r"] is None
    assert summary["val_suite"]["meld_cal"]["arousal_r"] is None

    rewritten = summary_path.read_text()
    assert "NaN" not in rewritten
    assert "Infinity" not in rewritten
    assert json.loads(rewritten)["val_suite"]["meld_cal"]["valence_r"] is None
    assert sorted(p.name for p in oof_dir.iterdir()) == ["fold_1.jsonl", "fold_1_summary.json"]
