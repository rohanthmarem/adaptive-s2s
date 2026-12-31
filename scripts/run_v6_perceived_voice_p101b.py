from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

from scripts import v6_tar_job as tar_job
from scripts.v6_cache import digest

STOP_RECORD = Path("experiments/encoder_v6/perceived_voice_stop.json")
TRANSPORT_RECORD = Path("experiments/encoder_v6/perceived_voice_p101b_transport.json")
SESSION_PREFIX = "perceivedvoice"


def load_stage():
    import torch

    from scripts import run_v6_perceived_voice as stage

    torch.set_num_threads(1)
    return stage


def verify_p101_pins(stop_path=STOP_RECORD, transport_path=TRANSPORT_RECORD):
    stop_file = Path(stop_path)
    transport_file = Path(transport_path)
    stop = json.loads(stop_file.read_bytes())
    transport = json.loads(transport_file.read_bytes())
    if stop.get("study") != "P101" or not isinstance(stop.get("source"), dict):
        raise ValueError("Invalid P101 stop record")
    if (
        transport.get("amendment") != "P101B"
        or transport.get("scope") != "transport_only"
        or transport.get("study") != "P101"
        or transport.get("stop_record") != stop_file.as_posix()
        or transport.get("stop_sha256") != digest(stop_file)
        or transport.get("max_tar_bytes") != tar_job.MAX_TAR_BYTES
        or transport.get("heartbeat_every_archives") != tar_job.HEARTBEAT_EVERY_ARCHIVES
        or transport.get("heartbeat_every_seconds") != tar_job.HEARTBEAT_EVERY_SECONDS
        or not all(
            transport.get(flag) is True
            for flag in (
                "scientific_protocol_unchanged",
                "model_unchanged",
                "splits_unchanged",
                "seeds_unchanged",
            )
        )
    ):
        raise ValueError("Invalid P101B transport amendment metadata")
    pinned = dict(stop["source"])
    unchanged = transport.get("unchanged_pins", {})
    if not isinstance(unchanged, dict) or not set(pinned).issubset(unchanged):
        raise ValueError("P101B transport pins do not cover P101 stop pins")
    for rel_path, expected_sha in (pinned | unchanged).items():
        if rel_path in pinned and unchanged.get(rel_path) != pinned[rel_path]:
            raise ValueError(f"Mismatched P101 pin for {rel_path}")
        source_path = Path(rel_path)
        if not source_path.is_file() or digest(source_path) != expected_sha:
            raise ValueError(f"Pinned P101 source changed: {rel_path}")
    inputs = json.loads(Path("experiments/encoder_v6/perceived_voice_inputs.json").read_bytes())
    gpu_path = Path("scripts/v6_perceived_voice_gpu.py")
    if inputs["pins"].get(gpu_path.as_posix()) != digest(gpu_path):
        raise ValueError("Pinned P101 GPU worker changed")
    return stop, transport


def is_account_ready_free(item):
    return (
        isinstance(item, dict)
        and item.get("status") == "ready"
        and item.get("free") is True
        and item.get("active_assignments") == 0
        and len(item.get("sessions") or []) == 0
    )


def select_free_account(requested="auto", *, runner=subprocess.run):
    proc = runner(
        ["colab-pool", "status", "--json"],
        capture_output=True,
        text=True,
        check=True,
        env=tar_job.colab_env(),
    )
    payload = json.loads(proc.stdout)
    accounts = payload.get("accounts")
    if not isinstance(accounts, list) or not accounts:
        raise RuntimeError("No Colab accounts reported by colab-pool status")
    if requested != "auto":
        for item in accounts:
            if item.get("name") == requested:
                if not is_account_ready_free(item):
                    raise RuntimeError(
                        f"Account {requested!r} is not ready/free with 0 active assignments"
                    )
                return requested, item
        raise RuntimeError(f"Unknown Colab account: {requested!r}")
    candidates = [item for item in accounts if is_account_ready_free(item)]
    if not candidates:
        raise RuntimeError("No ready, free Colab account with 0 active assignments")
    candidates.sort(
        key=lambda item: (
            -(item.get("balance_cu") if item.get("balance_cu") is not None else 0.0),
            item["name"],
        )
    )
    chosen = candidates[0]
    return chosen["name"], chosen


def preview(
    *,
    stage=None,
    max_tar_bytes=tar_job.MAX_TAR_BYTES,
    stop_path=STOP_RECORD,
    transport_path=TRANSPORT_RECORD,
):
    verify_p101_pins(stop_path=stop_path, transport_path=transport_path)
    mod = load_stage() if stage is None else stage
    mod.design()
    job = uuid.uuid4().hex
    req, files = mod.bundle(job)
    with tempfile.TemporaryDirectory() as tmp:
        temp = Path(tmp).resolve()
        pack_dir = temp / "pack"
        unpack_dir = temp / "unpack"
        unpack_dir.mkdir()
        manifest, entry_path = tar_job.pack_bundle(
            pack_dir,
            files,
            req,
            mod.PROGRAM,
            max_tar_bytes=max_tar_bytes,
        )
        max_archive = max(item["bytes"] for item in manifest["archives"])
        if max_archive > max_tar_bytes or max_archive > tar_job.MAX_TAR_BYTES:
            raise ValueError("Packed archive exceeds max_tar_bytes")
        shutil.copyfile(pack_dir / "tar_manifest.json", unpack_dir / "tar_manifest.json")
        for archive in manifest["archives"]:
            shutil.copyfile(pack_dir / archive["name"], unpack_dir / archive["name"])
        manifest_sha = digest(pack_dir / "tar_manifest.json")
        unpacked_manifest, unpacked_req = tar_job.unpack_and_verify(
            unpack_dir,
            expected_manifest_sha=manifest_sha,
        )
        if unpacked_manifest != manifest or unpacked_req != req:
            raise ValueError("Round-trip preview verification mismatch")
        if any(unpack_dir.glob("*.tar")):
            raise ValueError("Archive not deleted after verified extraction")
        summary = {
            "job": job,
            "archives": len(manifest["archives"]),
            "max_archive_bytes": max_archive,
            "total_archive_bytes": manifest["total_archive_bytes"],
            "total_file_bytes": manifest["total_file_bytes"],
            "files": len(manifest["files"]),
            "entry_sha256": digest(entry_path),
            "roundtrip": "verified",
        }
        print(
            "perceivedvoice-p101b preview",
            job,
            f"archives={summary['archives']}",
            f"max_bytes={summary['max_archive_bytes']}",
            f"total_archive_bytes={summary['total_archive_bytes']}",
            f"total_file_bytes={summary['total_file_bytes']}",
            f"files={summary['files']}",
            "roundtrip=verified",
            flush=True,
        )
        return summary


def launch(
    *,
    account="auto",
    stage=None,
    max_tar_bytes=tar_job.MAX_TAR_BYTES,
    stop_path=STOP_RECORD,
    transport_path=TRANSPORT_RECORD,
    runner=subprocess.run,
):
    _, transport = verify_p101_pins(stop_path=stop_path, transport_path=transport_path)
    mod = load_stage() if stage is None else stage
    if mod.FIT.exists():
        raise ValueError("Completed training already sealed")
    cfg = mod.design()
    chosen_account, _ = select_free_account(account, runner=runner)
    job = uuid.uuid4().hex
    req, files = mod.bundle(job)
    target = mod.ROOT / job
    target.mkdir(parents=True, exist_ok=False)
    request_file = target / "request.json"
    request_file.write_text(
        json.dumps(req, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    with tempfile.TemporaryDirectory() as tmp:
        pack_dir = Path(tmp).resolve() / "pack"
        manifest, entry_path = tar_job.pack_bundle(
            pack_dir,
            files,
            req,
            mod.PROGRAM,
            request_path=request_file,
            max_tar_bytes=max_tar_bytes,
        )
        shutil.copyfile(pack_dir / "tar_manifest.json", target / "tar_manifest.json")
        print(
            "perceivedvoice-p101b launch",
            job,
            chosen_account,
            f"archives={len(manifest['archives'])}",
            f"max_bytes={max(item['bytes'] for item in manifest['archives'])}",
            f"total_archive_bytes={manifest['total_archive_bytes']}",
            flush=True,
        )
        run_info = tar_job.launch_with_heartbeat(
            account=chosen_account,
            session=f"{SESSION_PREFIX}-{job[:8]}",
            gpu=cfg["training"]["device"],
            bundle_dir=pack_dir,
            manifest=manifest,
            entry_path=entry_path,
            target=target,
            timeout=cfg["training"]["timeout"],
            heartbeat_every_archives=transport["heartbeat_every_archives"],
            heartbeat_every_seconds=transport["heartbeat_every_seconds"],
            runner=runner,
        )
    recorded = mod.record(job)
    print("returned", job, recorded["training"]["seconds"], flush=True)
    return {
        "job": job,
        "account": chosen_account,
        "target": str(target),
        "run": run_info,
        "seconds": recorded["training"]["seconds"],
    }


def main(argv=None):
    cli = argparse.ArgumentParser()
    task = cli.add_mutually_exclusive_group(required=True)
    task.add_argument("--preview", action="store_true")
    task.add_argument("--launch", action="store_true")
    task.add_argument("--freeze")
    task.add_argument("--verify", action="store_true")
    cli.add_argument("--account", default="auto")
    cli.add_argument("--max-tar-bytes", type=int, default=tar_job.MAX_TAR_BYTES)
    args = cli.parse_args(argv)
    if args.preview:
        preview(max_tar_bytes=args.max_tar_bytes)
    elif args.launch:
        launch(account=args.account, max_tar_bytes=args.max_tar_bytes)
    elif args.freeze:
        mod = load_stage()
        result = mod.record(args.freeze)
        mod.write_once(mod.FIT, result)
        print(result["training"]["training"])
    else:
        mod = load_stage()
        print(mod.frozen(), digest(mod.FIT))


if __name__ == "__main__":
    main()
