import copy
import json

import pytest

from scripts import run_v6_width_paper as study
from scripts.v6_cache import digest


def artifact(directory, job, shape):
    directory.mkdir()
    bundle = {
        "job": job,
        "outputs": {},
        "device": "cuda",
        "gpu": "Tesla T4",
        "torch": "2.14",
    }
    for name, width in shape.items():
        path = directory / (name + ".json")
        path.write_text(
            json.dumps(
                {
                    "job": job,
                    "arm": name,
                    "width": width,
                    "steps": 90,
                    "scores": [{"test": name}],
                }
            )
        )
        bundle["outputs"][name] = digest(path)
    return bundle


def records(root):
    older = artifact(
        root / "old",
        "a" * 32,
        {"emotion2vec_base": 768, "frozen12": 384, "joint": 384, "v5": 144},
    )
    new = artifact(
        root / "new", "b" * 32, {"wide": 768, "continued": 384, "joint": 384}
    )
    return (root / "old", older), (root / "new", new)


def test_only_allowed_reference_arms_and_new_predictions_are_joined(tmp_path):
    previous, current = records(tmp_path)
    out = tmp_path / "join"
    merged = study.join(out, previous, current)
    assert set(merged["outputs"]) == {
        "emotion2vec_base",
        "frozen12",
        "joint",
        "wide",
        "continued",
    }
    assert json.loads((out / "joint.json").read_bytes())["job"] == "b" * 32
    assert not (out / "v5.json").exists()


@pytest.mark.parametrize(
    "field", ["missing", "device", "stale", "shape", "order", "actor_drift"]
)
def test_unmatched_paper_records_are_rejected(tmp_path, field):
    previous, current = records(tmp_path)
    folder, receipt = current
    arm = "joint" if field == "actor_drift" else "wide"
    source = folder / (arm + ".json")
    data = json.loads(source.read_bytes())
    if field == "missing":
        del receipt["outputs"]["continued"]
    if field == "device":
        receipt["gpu"] = "different CUDA"
    if field == "stale":
        source.write_text("bad")
    if field in {"order", "shape", "actor_drift"}:
        if field == "shape":
            data["width"] = 384
        elif field == "order":
            data["arm"] = "continued"
        else:
            data["scores"][0]["test"] = "different"
        source.write_text(json.dumps(data))
        receipt["outputs"][arm] = digest(source)
    with pytest.raises(ValueError):
        study.join(tmp_path / "join", previous, current)


def test_control_scores_reproduce_across_both_splits():
    row = {
        "models": {
            name: {"WA": 0.75, "seeds": [{"WA": 0.75}]} for name in study.CONTROLS
        }
    }
    existing = {k: row for k in ("clip", "speaker")}
    fresh = copy.deepcopy(existing)
    study.replicated(existing, fresh)
    fresh["clip"]["models"]["joint"]["seeds"][0]["WA"] = 0.74
    with pytest.raises(ValueError):
        study.replicated(existing, fresh)
