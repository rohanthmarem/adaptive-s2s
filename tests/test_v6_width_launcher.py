import json

import pytest

from scripts import run_v6_nv_width as launch
from scripts.v6_cache import digest


@pytest.mark.parametrize("gpu", ["L4", "G4", "A100", "T4"])
def test_width_accelerator_keeps_paired_payload_and_releases(
    tmp_path, monkeypatch, gpu
):
    program = tmp_path / launch.PROGRAM
    program.write_text("pass\n")
    results = tmp_path / "runs"
    commands = []
    monkeypatch.setattr(launch, "RUNS", results)
    monkeypatch.setattr(
        launch,
        "prepare",
        lambda job, requested: (
            {program.name: program},
            {
                "job": job,
                "accelerator": requested,
                "files": {program.name: digest(program)},
            },
        ),
    )
    monkeypatch.setattr(launch.remote, "execute", commands.append)
    monkeypatch.setattr(launch, "verify", lambda *args: {"outputs": {}})
    launch.launch(tmp_path, False, gpu)
    (cmd,) = commands
    assert cmd[cmd.index("--account") + 1] == "auto"
    assert cmd[cmd.index("--gpu") + 1] == gpu
    assert "--keep" not in cmd and "--download-on-fail" in cmd
    request = json.loads((results / cmd[-1] / "request.json").read_bytes())
    assert request["accelerator"] == gpu
    assert request["files"] == {program.name: digest(program)}


def test_width_disallows_unspecified_gpu(tmp_path):
    with pytest.raises(ValueError, match="accelerator"):
        launch.launch(tmp_path, True, "other")


def test_fallback_is_bound_to_original_trial_and_native_accelerator():
    from scripts.v6_nv_precision import resources

    t4 = resources("T4", launch.DESIGN)
    assert t4["amp"] == "fp16" and t4["cold_evaluation"]
    assert t4["activation_recompute_ticks"] == 3200
    assert t4["minimum_gib"] == 14
    l4 = resources("L4", launch.DESIGN)
    assert l4["amp"] == "bf16" and not l4["cold_evaluation"]
    assert l4["activation_recompute_ticks"] == 9600
    assert l4["minimum_gib"] == 21
    with pytest.raises(ValueError, match="bound"):
        resources("T4", launch.DESIGN.with_name("nv_extended.json"))
