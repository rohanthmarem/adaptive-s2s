import json
from pathlib import Path

import pytest

from scripts.v6_cache import digest
from scripts.v6_paper_lineage import proof
from scripts.v6_paper_pairs import contrasts

ROOT = Path("experiments/encoder_v6")


def read(name):
    return json.loads((ROOT / f"{name}.json").read_bytes())


def stub(path, variant):
    growth = variant.startswith("grow")
    base = "depth_ssl_protocol" if growth else "distill_protocol"
    design = read(base)
    path.mkdir()
    shape = {"grow18": 18, "grow12": 12}.get(variant, 9)
    log = {
        "config": {"layers": shape, "width": 384 if growth else 320, "dropout": .16, "features": 42},
        "base_initialization": design["parent_sha" if growth else "initial"],
        "index_sha": design["index_sha"], "loss": [[0.2]] * 6, "lag_ticks": 2,
        "lr": .00015, "unit_weight": .1, "seed": 17, "codes_per_stream": 256, "batch": 128,
        "masked_fraction": 0.0, "relation_weight": 0.0,
    }
    if variant == "guided232":
        log["alignment"] = {"recipe": design, "teacher": design["target"]}
    record = {"design": digest(ROOT / f"{base}.json")}
    if growth:
        record.update(name=variant, layers=shape, initial_error=0,
                      optimized=[2, 5, 8, 11, 14, 17] if shape == 18 else list(range(6, 12)))
    else:
        record["run"] = variant
    stamp = path / ("depth.json" if growth else "continuation.json")
    stamp.write_text(json.dumps(record))
    (path / "pretraining.json").write_text(json.dumps(log))
    (path / "pretrained.pt").write_bytes(b"locked")
    (path / "units.pt").write_bytes(b"units")
    complete(path)
    return log


def complete(path):
    data = {p.name: digest(p) for p in path.iterdir() if p.name != "complete.json"}
    (path / "complete.json").write_text(json.dumps({"job": "fake", "outputs": data}))


@pytest.mark.parametrize("run", ["guided232", "resume232", "grow12", "grow18"])
def test_require_clean_parent_and_matching_receipt(tmp_path, run):
    path = tmp_path / run
    log = stub(path, run)
    assert proof(path, log) == digest(path / "pretrained.pt")
    with pytest.raises(ValueError):
        proof(path, log | {"index_sha": "changed"})
    (path / "pretrained.pt").write_bytes(b"changed")
    with pytest.raises(ValueError):
        proof(path, log)
    log["base_initialization"] = "other"
    (path / "pretraining.json").write_text(json.dumps(log))
    complete(path)
    with pytest.raises(ValueError):
        proof(path, log)


def test_reject_teacher_contamination_and_invalid_expansion(tmp_path):
    guided = tmp_path / "guided232"
    log = stub(guided, "guided232")
    log["alignment"]["teacher"] = "unrelated"
    (guided / "pretraining.json").write_text(json.dumps(log))
    complete(guided)
    with pytest.raises(ValueError):
        proof(guided, log)
    grow = tmp_path / "grow18"
    state = stub(grow, "grow18")
    stamp = grow / "depth.json"
    bad = json.loads(stamp.read_bytes())
    bad["optimized"] = list(range(6))
    stamp.write_text(json.dumps(bad))
    complete(grow)
    with pytest.raises(ValueError):
        proof(grow, state)
    with pytest.raises(ValueError):
        proof(tmp_path / "anything", state)


def test_preregistered_depth_change_compares_equal_training_first():
    pairs = contrasts(read("scale_followup"), read("distill_protocol"), read("depth_ssl_protocol"))
    assert pairs["grow18_pretrained"] == ("grow18_pretrained", "grow12_pretrained")
    assert pairs["grow12_pretrained"][1] == "scale232_pretrained"
    assert pairs["grow18_vs_initial"][1] == "scale232_pretrained"

def test_paper_uses_only_the_received_checkpoint(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v6_paper import require_independent

    path = tmp_path / "resume232"
    log = stub(path, path.name)
    checkpoint = {"config": log["config"], "pretraining": log, "epoch": len(log["loss"]), "seed": 17}
    src = path / "pretrained.json"
    assert require_independent(checkpoint, src) == "conversation_pretraining"
    with pytest.raises(ValueError):
        require_independent(checkpoint, path / "different.json")
    for mutation in ({"epoch": 5}, {"seed": 29}, {"pruning": {}}, {"model": "tuned"}, {"config": {}}):
        with pytest.raises(ValueError):
            require_independent(checkpoint | mutation, src)
