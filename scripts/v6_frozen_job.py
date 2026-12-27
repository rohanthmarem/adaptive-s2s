import re
import shutil
from pathlib import Path

from scripts import v6_prosem as ps
from scripts.run_v6_colab import MAX_PART, notebook_entry


def stage(folder, target, prefix, job, trainer, sources, signature, version, timeout):
    study = signature["study"]
    if (
        not re.fullmatch("[a-f0-9]{32}", job)
        or not re.fullmatch("[a-z_]+", study)
        or not re.fullmatch("[a-z]+", prefix)
        or not re.fullmatch(r"\d+\.\d+\.\d+", version)
        or not 0 < timeout <= 39600
        or sources.get(trainer.name) != trainer
        or signature["trainer"] != signature["files"].get(trainer.name)
        or set(sources) != set(signature["files"])
        or any(folder.iterdir())
    ):
        raise ValueError("Unexpected notebook training request")
    for remote, path in sources.items():
        key = Path(remote)
        if (
            not key.parts
            or key.is_absolute()
            or key.as_posix() != remote
            or ".." in key.parts
            or key.parts[0] in {"source.json", "colab_entry.py", "results"}
            or path.is_symlink()
            or not path.is_file()
            or path.stat().st_size > MAX_PART
        ):
            raise ValueError("Unregistered training asset")
        local = folder / key
        local.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, local)
        if ps.digest(local) != signature["files"][remote]:
            raise ValueError("Upload changed during staging")
    target.mkdir(parents=True, exist_ok=False)
    ps.write_json(target / "source.json", signature)
    shutil.copyfile(target / "source.json", folder / "source.json")
    command = [
        "colab-pool",
        "run",
        "--account",
        "auto",
        "--gpu",
        "T4",
        "--session",
        prefix + "-" + job[:8],
        "--pip",
        "transformers==" + version,
    ]
    for item in sorted(folder.iterdir()):
        command.extend(["--upload", f"{item}:/content/{item.name}"])
    entry = notebook_entry(folder, folder / trainer.name)
    return command + [
        "--download",
        f"/content/results:{target}",
        "--download-on-fail",
        "--timeout",
        str(timeout),
        str(entry),
        "--",
        "--job",
        job,
        "--study",
        study,
        "--source",
        ps.digest(target / "source.json"),
    ]
