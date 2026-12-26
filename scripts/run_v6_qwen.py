import json
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

from scripts.maptask_download import ROOT, checksum
from scripts.run_v6_colab import verify_download
from scripts.v6_qwen_prepare import DEST, PLAN, PLAN_PATH


def launch():
    with tempfile.TemporaryDirectory() as folder:
        submit(Path(folder))


def submit(folder):
    job = uuid.uuid4().hex
    target = DEST / "studies" / job
    target.mkdir(parents=True)
    manifest = json.loads((DEST / "inputs.json").read_bytes())
    command = [
        "colab-pool",
        "run",
        "--account",
        "auto",
        "--gpu",
        "T4",
        "--session",
        f"v6-qwen-{job[:8]}",
        "--pip",
        "transformers==" + PLAN["transformers"],
    ]
    uploads = {
        "adaptive_s2s/audio_hnet.py": ROOT / "src/adaptive_s2s/audio_hnet.py",
        "inkling_duplex/qwen_audio_bridge.py": ROOT
        / "src/inkling_duplex/qwen_audio_bridge.py",
        "qwen_plan.json": PLAN_PATH,
        "inputs.json": DEST / "inputs.json",
    }
    for part in PLAN["splits"]:
        local = DEST / f"{part}.npz"
        if checksum(local) != manifest["inputs"][part]["packed"]:
            raise ValueError("Stale inputs")
        uploads[local.name] = local
    for remote, local in uploads.items():
        if "/" in remote:
            packaged = folder / remote
            packaged.parent.mkdir(exist_ok=True)
            shutil.copyfile(local, packaged)
            local = packaged.parent
            remote = local.name
        command.extend(["--upload", f"{local}:/content/{remote}"])
    trainer = ROOT / "scripts/v6_qwen_gpu.py"
    command.extend(
        [
            "--download",
            f"/content/results:{target}",
            "--download-on-fail",
            "--timeout",
            "1350",
            str(trainer),
            "--",
            "--job",
            job,
        ]
    )
    receipt = {
        name: checksum(file)
        for name, file in {**uploads, trainer.name: trainer}.items()
    }
    (target / "source.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("study", job, flush=True)
    subprocess.run(command, check=True)
    verify_download(target, job)
    print("verified", job, flush=True)


if __name__ == "__main__":
    launch()
