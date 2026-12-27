import json

import pytest

from scripts import run_v6_nv_width as launch
from scripts.v6_cache import digest


@pytest.mark.parametrize("gpu", ["L4", "G4", "A100"])
def test_width_accelerator_keeps_paired_payload_and_releases(tmp_path, monkeypatch, gpu):
    program = tmp_path / launch.PROGRAM
    program.write_text("pass\n")
    results = tmp_path / "runs"
    commands = []
    monkeypatch.setattr(launch, "RUNS", results)
    monkeypatch.setattr(
        launch,
        "prepare",
        lambda job: (
            {program.name: program},
            {"job": job, "files": {program.name: digest(program)}},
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
    assert request["files"] == {program.name: digest(program)}


def test_width_disallows_gpu_without_native_bf16(tmp_path):
    with pytest.raises(ValueError, match="accelerator"):
        launch.launch(tmp_path, True, "T4")
