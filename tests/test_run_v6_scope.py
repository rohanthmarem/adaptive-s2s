from pathlib import Path

import pytest

from scripts import run_v6_scope as runner


def test_block_unregistered_assets_or_crossovers():
    plan = runner.spec()
    files = runner.assets()
    assert set(files) == {
        "plan.json",
        "train.npz",
        "dev.npz",
        "inputs.json",
        "v6_scope_gpu.py",
        "inkling_duplex/word_bridge.py",
        "inkling_duplex/reply_lora.py",
    }
    assert len(plan["pins"]) >= 10
    assert all("speaker" not in str(x) and ".wav" not in str(x) for x in files.values())
    with pytest.raises(ValueError):
        runner.source(files | {"eval.npz": Path("bad")})
    with pytest.raises(ValueError):
        runner.source(files | {"train.npz": files["dev.npz"]})
    with pytest.raises(ValueError):
        runner.folder("../x")
    with pytest.raises(ValueError):
        runner.folder("f" * 31)
    with pytest.raises(ValueError):
        runner.check_words({"train": (("only", "a", "b"),), "dev": (("only", "a", "y"),)})


def test_model_choice_requires_both_arms_and_earliest_dev_minimum():
    cfg = runner.spec()
    row = {
        "train_loss": [2.0, 1.0, 0.8, 0.6],
        "dev_loss": [1.0, 0.8, 0.8, 1.0],
        "epoch": 2,
        "coverage": 96,
        "activity": [{"minimum": 1, "last": 0} for _ in range(4)],
        "steps": 768,
        "reload_error": 0.0,
        "greedy_correct": 400,
        "choice_correct": 450,
        "invalid": 22,
    }
    for arm in cfg["train"]["arms"]:
        runner.check_fit(row, arm, cfg)
    for bad in (
        {"epoch": 3},
        {"steps": 192},
        {"coverage": 95},
        {"activity": []},
        {"activity": [{"minimum": 193, "last": 96}] * 4},
        {"activity": [{"minimum": 0, "last": 96}] * 4},
        {"activity": [{"minimum": 1, "last": 97}] * 4},
        {"reload_error": 2.0},
        {"epoch": 0},
        {"invalid": -1},
        {"dev_loss": [1.0, 0.9, float("nan"), 1.0]},
    ):
        with pytest.raises(ValueError):
            runner.check_fit(row | bad, "salience", cfg)
