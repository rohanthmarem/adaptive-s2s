import argparse
import json
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

from scripts.maptask_download import ROOT, checksum
from scripts.run_v6_colab import verify_download
from scripts.v6_dialogue_pack import DEST, LOCK, OPTIONS, PLAN, PROTOCOL, WARM
from scripts.v6_qwen_prepare import PLAN_PATH


def sources():
    manifest = json.loads((DEST / "inputs.json").read_bytes())
    include = {
        "adaptive_s2s/audio_hnet.py": ROOT / "src/adaptive_s2s/audio_hnet.py",
        "inkling_duplex/qwen_audio_bridge.py": ROOT / "src/inkling_duplex/qwen_audio_bridge.py",
        "v6_qwen_gpu.py": ROOT / "scripts/v6_qwen_gpu.py",
        "qwen_plan.json": PLAN_PATH,
        "dialogue_protocol.json": PROTOCOL,
        "initial.pt": WARM,
        "inputs.json": DEST / "inputs.json",
    }
    if (checksum(WARM) != manifest["projector"] or manifest["projector"] != LOCK["receipt"]["outputs"][WARM.name]
            or checksum(PROTOCOL) != manifest["protocol"] or OPTIONS["splits"] != ["train", "dev"]
            or checksum(PLAN_PATH) != LOCK["inputs"]["protocol"] or set(manifest["inputs"]) != {"train", "dev"}
            or checksum(include["v6_qwen_gpu.py"]) != OPTIONS["reference_code"]):
        raise ValueError("Unrecognized warm start, code or split")
    for part in OPTIONS["splits"]:
        source = DEST / f"{part}.npz"
        if manifest["inputs"][part]["packed"] != checksum(source):
            raise ValueError("Modified data pack")
        include[source.name] = source
    return include


def run(folder, preview=False):
    files = sources()
    trainer = ROOT / "scripts/v6_dialogue_gpu.py"
    receipt = {k: checksum(v) for k, v in {**files, trainer.name: trainer}.items()}
    if preview:
        print(*sorted(receipt), sep="\n")
        print("MB", round(sum(f.stat().st_size for f in files.values()) / 1e6, 1))
        return
    job = uuid.uuid4().hex
    target = DEST / "studies" / job
    target.mkdir(parents=True)
    command = ["colab-pool", "run", "--account", "auto", "--gpu", "T4",
               "--session", "v6-open-" + job[:8], "--pip", "transformers==" + PLAN["transformers"]]
    for name, source in files.items():
        if "/" in name:
            packaged = folder / name
            packaged.parent.mkdir()
            shutil.copyfile(source, packaged)
            name, source = packaged.parent.name, packaged.parent
        command.extend(["--upload", f"{source}:/content/{name}"])
    command.extend(["--download", f"/content/results:{target}", "--download-on-fail",
                    "--timeout", "1350", str(trainer), "--", "--job", job])
    (target / "source.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("study", job, flush=True)
    subprocess.run(command, check=True)
    verify_download(target, job)
    print("verified", job, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--preview", action="store_true")
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        run(Path(temp), args.preview)
