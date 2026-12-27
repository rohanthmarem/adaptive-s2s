import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import v6_frozen_job as job
from scripts.v6_cache import digest


def exercise(tmp_path):
    files = tmp_path / "files"
    files.mkdir()
    program = files / "trainer.py"
    program.write_text(
        "from pathlib import Path\n"
        "import sys\n"
        "assert __name__=='__main__'\n"
        "print(Path(__file__).name, *sys.argv[1:])\n"
    )
    weights = files / "params.bin"
    weights.write_bytes(b"local fixture")
    sources = {program.name: program, "fake/a.bin": weights}
    signature = {
        "trainer": digest(program),
        "files": {k: digest(v) for k, v in sources.items()},
        "study": "random",
    }
    return program, sources, signature


def test_trainer_receives_real_path_with_hash_bound_arguments_and_staged_sources(tmp_path):
    program, sources, manifest = exercise(tmp_path)
    folder = tmp_path / "stage"
    folder.mkdir()
    target = tmp_path / "out"
    command = job.stage(
        folder, target, "trial", "a" * 32, program, sources, manifest, "5.27.1", 4500
    )
    assert command[:5] == ["colab-pool", "run", "--account", "auto", "--gpu"]
    assert command[command.index("--gpu") + 1] == "T4"
    assert command.count("--upload") == 3
    assert "--download-on-fail" in command
    assert command[command.index("--timeout") + 1] == "4500"
    assert json.loads((target / "source.json").read_bytes()) == manifest
    assert (folder / "fake/a.bin").read_bytes() == b"local fixture"
    opts = command.index("--")
    entry = Path(command[opts - 1])
    assert entry != program
    assert entry.name not in [command[i + 2] for i, x in enumerate(command) if x == "--upload"]
    sim = tmp_path / "cell"
    sim.mkdir()
    for idx, token in enumerate(command):
        if token == "--upload":
            origin, destination = command[idx + 1].split(":", 1)
            dest = sim / Path(destination).relative_to("/content")
            if Path(origin).is_dir():
                shutil.copytree(origin, dest)
            else:
                shutil.copyfile(origin, dest)
    assert (sim / "trainer.py").is_file() and not (sim / entry.name).exists()
    args = [sys.executable, "-c", entry.read_text(), *command[opts + 1 :]]
    out = subprocess.check_output(args, cwd=sim, text=True)
    assert out.split() == [
        "trainer.py",
        "--job",
        "a" * 32,
        "--study",
        "random",
        "--source",
        digest(target / "source.json"),
    ]
    (sim / "trainer.py").write_text("raise RuntimeError('trainer ran')")
    fail = subprocess.run(args, cwd=sim, capture_output=True, text=True, check=False)
    assert (
        fail.returncode
        and "Changed notebook source" in fail.stderr
        and "trainer ran" not in fail.stderr
    )


@pytest.mark.parametrize(
    "fault", ["trainer", "data", "name", "study", "manifest", "third_party", "traversal"]
)
def test_reject_untrusted_or_extra_payload(tmp_path, fault):
    program, sources, manifest = exercise(tmp_path)
    if fault == "trainer":
        program.write_text("raise RuntimeError('stale')")
    elif fault == "data":
        sources["fake/a.bin"].write_bytes(b"bad")
    elif fault == "name":
        manifest["trainer"] = "d" * 64
    elif fault == "study":
        manifest["study"] = "../../bad"
    elif fault == "manifest":
        sources["source.json"] = program
        manifest["files"]["source.json"] = digest(program)
    elif fault == "third_party":
        sources["audio.wav"] = program
    else:
        sources["../file"] = program
        manifest["files"]["../file"] = digest(program)
    directory = tmp_path / "stage"
    directory.mkdir()
    with pytest.raises(ValueError):
        job.stage(
            directory, tmp_path / "run", "one", "b" * 32, program, sources, manifest, "5.27.1", 4500
        )
    assert not (tmp_path / "run" / "source.json").exists()
