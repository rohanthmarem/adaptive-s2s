import json
import os
import re
import shutil
import subprocess
from pathlib import Path

from scripts.run_v6_colab import notebook_entry, uploads
from scripts.v6_cache import digest


def assemble(
    temp, target, prefix, program, files, plan, *, gpu="T4", timeout=3600, packages=()
):
    job = plan["job"]
    if not re.fullmatch("[a-f0-9]{32}", job) or program not in files:
        raise ValueError("Invalid job or missing executable")
    if (
        plan["files"] != {k: digest(p) for k, p in files.items()}
        or "request.json" in files
    ):
        raise ValueError("Inconsistent sources")
    if gpu not in {"L4", "T4", "G4", "A100"} or not 0 < timeout <= 39600:
        raise ValueError("Unsupported GPU request")
    target.mkdir(parents=True, exist_ok=False)
    req = target / "request.json"
    req.write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n")
    entry = notebook_entry(temp, files[program])
    inputs = {}
    for name, path in (files | {"request.json": req}).items():
        if Path(name).is_absolute() or ".." in Path(name).parts or not path.is_file():
            raise ValueError("Invalid source path")
        if "/" in name:
            dest = temp / name
            dest.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(path, dest)
            area = Path(name).parts[0]
            if area in inputs and inputs[area] != temp / area:
                raise ValueError("Conflicting directory upload")
            inputs[area] = temp / area
        else:
            for local, remote in uploads(path, name, temp):
                if remote in inputs:
                    raise ValueError("Duplicate upload")
                inputs[remote] = local
    args = [
        "colab-pool",
        "run",
        "--account",
        "auto",
        "--gpu",
        gpu,
        "--session",
        prefix + "-" + job[:8],
    ]
    if packages:
        args.extend(["--pip", " ".join(packages)])
    for name, local in inputs.items():
        args.extend(["--upload", f"{local}:/content/{name}"])
    return args + [
        "--download",
        f"/content/results:{target}",
        "--download-on-fail",
        "--timeout",
        str(timeout),
        str(entry),
        "--",
        "--job",
        job,
    ]


def execute(cmd):
    env = os.environ | {
        "PYTHONUNBUFFERED": "1",
        "COLAB_CLI_ASSIGN_RETRIES": "0",
        "COLAB_CLI_REQUEST_TIMEOUT": "120",
    }
    subprocess.run(cmd, check=True, env=env)
