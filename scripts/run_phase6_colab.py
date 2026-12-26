from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

COLAB_PIP_PACKAGES = "transformers>=5,<6 accelerate bitsandbytes peft soundfile soxr praat-parselmouth"


def build_colab_run_command(
    *,
    account: str,
    gpu: str,
    manifest: Path,
    audio_root: Path,
    v6_checkpoint: Path,
    local_out: Path,
    arm: str = "paired",
    chunker: str = "uniform",
    quant: str = "4bit",
    stage1_steps: int = 100,
    stage2_steps: int = 200,
    allow_single_split: bool = False,
    eval_after: bool = True,
) -> list[str]:
    remote_out = f"/content/out_phase6/{arm}_{chunker}"
    remote_args = [
        "--manifest",
        "/content/manifest.jsonl",
        "--v6-checkpoint",
        "/content/v6_checkpoint.pt",
        "--out",
        remote_out,
        "--arm",
        arm,
        "--chunker",
        chunker,
        "--quant",
        quant,
        "--stage1-steps",
        str(stage1_steps),
        "--stage2-steps",
        str(stage2_steps),
    ]
    if allow_single_split:
        remote_args.append("--allow-single-split")
    if eval_after:
        remote_args.append("--eval-after")

    return [
        "colab-pool",
        "run",
        "--account",
        account,
        "--gpu",
        gpu,
        "--upload",
        "src:/content/src",
        "--upload",
        "scripts:/content/scripts",
        "--upload",
        f"{manifest}:/content/manifest.jsonl",
        "--upload",
        f"{audio_root}:/content/{audio_root.as_posix()}",
        "--upload",
        f"{v6_checkpoint}:/content/v6_checkpoint.pt",
        "--pip",
        COLAB_PIP_PACKAGES,
        "--env",
        "HF_HUB_ENABLE_HF_TRANSFER=1",
        "--env",
        "PYTHONPATH=/content/src:/content/scripts",
        "--download",
        f"{remote_out}:{local_out / f'{arm}_{chunker}'}",
        "--download-on-fail",
        "scripts/train_qwen35_audio.py",
        "--",
        *remote_args,
    ]


def check_colab_account_free(account: str = "vm") -> tuple[bool, dict[str, Any]]:
    proc = subprocess.run(
        ["colab-pool", "status", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return False, {"error": proc.stderr.strip() or proc.stdout.strip()}
    data = json.loads(proc.stdout)
    accounts = data.get("accounts") or []
    for item in accounts:
        if item.get("name") == account:
            return bool(item.get("free")) and item.get("status") == "ready", item
    return False, data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, default=Path("data/phase6_wiring"))
    parser.add_argument("--v6-checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("out/phase6/colab"))
    parser.add_argument("--account", default="vm")
    parser.add_argument("--gpu", choices=("L4", "A100", "H100"), default="L4")
    parser.add_argument("--arm", choices=("paired", "text_only", "random_shuffled"), default="paired")
    parser.add_argument("--chunker", choices=("uniform", "hnet"), default="uniform")
    parser.add_argument("--quant", choices=("4bit", "bf16"), default="4bit")
    parser.add_argument("--stage1-steps", type=int, default=100)
    parser.add_argument("--stage2-steps", type=int, default=200)
    parser.add_argument("--allow-single-split", action="store_true")
    parser.add_argument("--no-eval-after", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cmd = build_colab_run_command(
        account=args.account,
        gpu=args.gpu,
        manifest=args.manifest,
        audio_root=args.audio_root,
        v6_checkpoint=args.v6_checkpoint,
        local_out=args.out,
        arm=args.arm,
        chunker=args.chunker,
        quant=args.quant,
        stage1_steps=args.stage1_steps,
        stage2_steps=args.stage2_steps,
        allow_single_split=args.allow_single_split,
        eval_after=not args.no_eval_after,
    )
    if args.dry_run:
        print(json.dumps({"command": cmd}, indent=2))
        return

    if not args.force:
        is_free, info = check_colab_account_free(args.account)
        if not is_free:
            print(json.dumps({"blocked": True, "reason": "Colab account not FREE", "info": info}, indent=2))
            sys.exit(2)

    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
