from pathlib import Path

import numpy as np


def test_rank_mix_cannot_select_on_test_directions(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v6_ranking import fusion

    labels = np.array(["B", "A", "B", "A", "B", "A"])
    old = np.array([-1, 1, 1, -1, -3, 3], np.float32)
    new = np.array([-2, 2, -3, 3, 1, -1], np.float32)
    train, valid = np.array([0, 1]), np.array([2, 3])
    _, before = fusion(old, new, labels, train, valid)
    new[4:] *= -2000
    labels[4:] = ["A", "B"]
    _, after = fusion(old, new, labels, train, valid)
    assert before == after
    assert before["validation_auc"] == 1.0
