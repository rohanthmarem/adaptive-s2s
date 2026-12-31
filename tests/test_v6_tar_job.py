from __future__ import annotations

import hashlib
import io
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import run_v6_perceived_voice_p101b as launcher
from scripts import v6_tar_job as tar_job
from scripts.v6_cache import digest


def make_synthetic_study(root, shard_count=6, shard_bytes=8192):
    src = root / "src_inputs"
    (src / "scripts").mkdir(parents=True)
    (src / "adaptive_s2s").mkdir(parents=True)
    program_path = src / "v6_perceived_voice_gpu.py"
    program_path.write_text(
        "import argparse, json\n"
        "from pathlib import Path\n"
        "cli = argparse.ArgumentParser()\n"
        "cli.add_argument('--job', required=True)\n"
        "args = cli.parse_args()\n"
        "out = Path.cwd() / 'results'\n"
        "out.mkdir(exist_ok=True)\n"
        "(out / 'receipt.json').write_text(json.dumps({'job': args.job, 'ok': True}))\n",
        encoding="utf-8",
    )
    (src / "scripts" / "v6_chunk_gpu.py").write_text("VALUE = 1\n", encoding="utf-8")
    (src / "scripts" / "v6_deep_voice_gpu.py").write_text("VALUE = 2\n", encoding="utf-8")
    (src / "adaptive_s2s" / "perceived_voice.py").write_text("VALUE = 3\n", encoding="utf-8")
    (src / "plan.json").write_text('{"study": "P101"}\n', encoding="utf-8")
    (src / "orders.npz").write_bytes(b"ORDERS" * 200)
    (src / "prefix.pt").write_bytes(b"PREFIX" * 300)
    files = {
        "v6_perceived_voice_gpu.py": program_path,
        "scripts/v6_chunk_gpu.py": src / "scripts" / "v6_chunk_gpu.py",
        "scripts/v6_deep_voice_gpu.py": src / "scripts" / "v6_deep_voice_gpu.py",
        "adaptive_s2s/perceived_voice.py": src / "adaptive_s2s" / "perceived_voice.py",
        "plan.json": src / "plan.json",
        "orders.npz": src / "orders.npz",
        "prefix.pt": src / "prefix.pt",
    }
    shards = []
    for i in range(shard_count):
        name = f"features_{i:03d}.npz"
        shard_path = src / name
        shard_path.write_bytes(bytes([(i * 37 + j) % 251 for j in range(shard_bytes)]))
        files[name] = shard_path
        shards.append(name)
    job = "a" * 32
    plan = {
        "job": job,
        "n": 5778,
        "frames": 779792,
        "files": {k: digest(v) for k, v in files.items()},
        "shards": shards,
    }
    return job, plan, files


def test_deterministic_tar_packing_and_size_split_and_dir_support():
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp).resolve()
        _, plan, files = make_synthetic_study(base, shard_count=6, shard_bytes=8192)
        pack_a = base / "pack_a"
        pack_b = base / "pack_b"
        manifest_a, entry_a = tar_job.pack_bundle(
            pack_a,
            files,
            plan,
            "v6_perceived_voice_gpu.py",
            max_tar_bytes=20_480,
        )
        reversed_files = dict(reversed(list(files.items())))
        manifest_b, entry_b = tar_job.pack_bundle(
            pack_b,
            reversed_files,
            plan,
            "v6_perceived_voice_gpu.py",
            max_tar_bytes=20_480,
        )
        assert manifest_a == manifest_b
        assert entry_a.read_bytes() == entry_b.read_bytes()
        archive_names = [item["name"] for item in manifest_a["archives"]]
        assert archive_names[0] == "assets.tar"
        assert archive_names[1:] == ["shards_00.tar", "shards_01.tar", "shards_02.tar"]
        for item in manifest_a["archives"]:
            tar_path = pack_a / item["name"]
            assert tar_path.stat().st_size == item["bytes"]
            assert item["bytes"] <= 20_480
            assert digest(tar_path) == digest(pack_b / item["name"])
            with tarfile.open(tar_path, "r:") as tf:
                members = tf.getmembers()
                assert [m.name for m in members] == sorted(m.name for m in members)
                assert all(m.mtime == 0 and m.uid == 0 and m.gid == 0 for m in members)
        dir_inputs = {
            "v6_perceived_voice_gpu.py": files["v6_perceived_voice_gpu.py"],
            "scripts": files["scripts/v6_chunk_gpu.py"].parent,
            "adaptive_s2s": files["adaptive_s2s/perceived_voice.py"].parent,
            "plan.json": files["plan.json"],
            "orders.npz": files["orders.npz"],
            "prefix.pt": files["prefix.pt"],
            **{k: files[k] for k in plan["shards"]},
        }
        pack_dir_mode = base / "pack_dir"
        manifest_dir, _ = tar_job.pack_bundle(
            pack_dir_mode,
            dir_inputs,
            plan,
            "v6_perceived_voice_gpu.py",
            max_tar_bytes=20_480,
        )
        assert manifest_dir == manifest_a


def test_single_file_exceeding_max_tar_bytes_is_rejected():
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp).resolve()
        _, plan, files = make_synthetic_study(base, shard_count=1, shard_bytes=16_384)
        with pytest.raises(ValueError, match="Single file exceeds max_tar_bytes"):
            tar_job.pack_bundle(
                base / "pack",
                files,
                plan,
                "v6_perceived_voice_gpu.py",
                max_tar_bytes=10_240,
            )


def test_roundtrip_unpack_verifies_shas_deletes_tars_and_runs_entry():
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp).resolve()
        job, plan, files = make_synthetic_study(base, shard_count=4, shard_bytes=6000)
        pack_dir = base / "pack"
        manifest, entry_path = tar_job.pack_bundle(
            pack_dir,
            files,
            plan,
            "v6_perceived_voice_gpu.py",
            max_tar_bytes=20_480,
        )
        remote_dir = base / "remote"
        shutil.copytree(pack_dir, remote_dir)
        subprocess.run(
            [sys.executable, str(remote_dir / entry_path.name)],
            cwd=str(remote_dir),
            check=True,
        )
        assert list(remote_dir.glob("*.tar")) == []
        for rel_path, expected_sha in plan["files"].items():
            assert digest(remote_dir / rel_path) == expected_sha
        receipt = json.loads((remote_dir / "results" / "receipt.json").read_bytes())
        assert receipt == {"job": job, "ok": True}
        unpack_dir = base / "unpack_fn"
        shutil.copytree(pack_dir, unpack_dir)
        unpacked_manifest, unpacked_req = tar_job.unpack_and_verify(
            unpack_dir,
            expected_manifest_sha=digest(pack_dir / "tar_manifest.json"),
        )
        assert unpacked_manifest == manifest
        assert unpacked_req == plan
        assert list(unpack_dir.glob("*.tar")) == []


def rewrite_manifest_for_tar(remote_dir, tar_name, members=None):
    manifest_path = remote_dir / "tar_manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    tar_path = remote_dir / tar_name
    for item in manifest["archives"]:
        if item["name"] == tar_name:
            item["sha256"] = digest(tar_path)
            item["bytes"] = tar_path.stat().st_size
            if members is not None:
                item["members"] = members
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


@pytest.mark.parametrize(
    "kind",
    [
        "traversal",
        "absolute",
        "symlink",
        "hardlink",
        "extra_member",
        "tampered_tar",
        "tampered_member",
    ],
)
def test_unsafe_or_tampered_archives_are_rejected(kind):
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp).resolve()
        _, plan, files = make_synthetic_study(base, shard_count=2, shard_bytes=4096)
        pack_dir = base / "pack"
        tar_job.pack_bundle(
            pack_dir,
            files,
            plan,
            "v6_perceived_voice_gpu.py",
            max_tar_bytes=30_720,
        )
        remote_dir = base / "remote"
        shutil.copytree(pack_dir, remote_dir)
        target_tar = remote_dir / "shards_00.tar"
        if kind == "tampered_tar":
            raw = bytearray(target_tar.read_bytes())
            raw[600] ^= 0xFF
            target_tar.write_bytes(bytes(raw))
        elif kind == "tampered_member":
            with tarfile.open(target_tar, "w", format=tarfile.USTAR_FORMAT) as tf:
                for rel in ("features_000.npz", "features_001.npz"):
                    payload = b"X" * 4096 if rel == "features_000.npz" else files[rel].read_bytes()
                    info = tar_job.tar_member_info(rel, len(payload))
                    tf.addfile(info, io.BytesIO(payload))
            rewrite_manifest_for_tar(remote_dir, "shards_00.tar")
        elif kind == "extra_member":
            with tarfile.open(target_tar, "w", format=tarfile.USTAR_FORMAT) as tf:
                for rel in ("features_000.npz", "features_001.npz"):
                    payload = files[rel].read_bytes()
                    tf.addfile(tar_job.tar_member_info(rel, len(payload)), io.BytesIO(payload))
                extra = b"sneaky"
                tf.addfile(tar_job.tar_member_info("sneaky.txt", len(extra)), io.BytesIO(extra))
            rewrite_manifest_for_tar(remote_dir, "shards_00.tar")
        elif kind == "traversal":
            with tarfile.open(target_tar, "w", format=tarfile.USTAR_FORMAT) as tf:
                payload = b"evil"
                tf.addfile(tar_job.tar_member_info("../evil.txt", len(payload)), io.BytesIO(payload))
            rewrite_manifest_for_tar(remote_dir, "shards_00.tar")
        elif kind == "absolute":
            with tarfile.open(target_tar, "w", format=tarfile.USTAR_FORMAT) as tf:
                payload = b"evil"
                tf.addfile(tar_job.tar_member_info("/tmp/evil.txt", len(payload)), io.BytesIO(payload))
            rewrite_manifest_for_tar(remote_dir, "shards_00.tar")
        elif kind == "symlink":
            with tarfile.open(target_tar, "w", format=tarfile.USTAR_FORMAT) as tf:
                link = tarfile.TarInfo(name="features_000.npz")
                link.type = tarfile.SYMTYPE
                link.linkname = "/etc/passwd"
                tf.addfile(link)
            rewrite_manifest_for_tar(remote_dir, "shards_00.tar")
        elif kind == "hardlink":
            with tarfile.open(target_tar, "w", format=tarfile.USTAR_FORMAT) as tf:
                link = tarfile.TarInfo(name="features_000.npz")
                link.type = tarfile.LNKTYPE
                link.linkname = "plan.json"
                tf.addfile(link)
            rewrite_manifest_for_tar(remote_dir, "shards_00.tar")
        with pytest.raises(ValueError):
            tar_job.unpack_and_verify(remote_dir)
        assert not (base / "evil.txt").exists()


def test_heartbeat_cadence_by_count_and_time_and_clean_release():
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp).resolve()
        _, plan, files = make_synthetic_study(base, shard_count=8, shard_bytes=8192)
        pack_dir = base / "pack"
        manifest, entry_path = tar_job.pack_bundle(
            pack_dir,
            files,
            plan,
            "v6_perceived_voice_gpu.py",
            max_tar_bytes=20_480,
        )
        assert len(manifest["archives"]) == 5
        target = base / "target"
        target.mkdir()
        receipt_bytes = b'{"ok": true}\n'
        receipt_sha = hashlib.sha256(receipt_bytes).hexdigest()
        commands = []
        times = iter([0.0, 10.0, 20.0, 30.0, 40.0, 250.0, 251.0])

        def fake_runner(cmd, **kwargs):
            commands.append((list(cmd), kwargs.get("input")))
            if cmd[:4] == ["colab-pool", "use", "mac", "exec"]:
                code = kwargs.get("input") or ""
                if tar_job.RESULTS_SENTINEL in code:
                    inv = {"receipt.json": {"sha256": receipt_sha, "bytes": len(receipt_bytes)}}
                    return subprocess.CompletedProcess(
                        cmd,
                        0,
                        stdout=tar_job.RESULTS_SENTINEL + json.dumps(inv) + "\n",
                        stderr="",
                    )
            if cmd[:4] == ["colab-pool", "use", "mac", "download"]:
                Path(cmd[-1]).write_bytes(receipt_bytes)
            if cmd[:2] == ["colab-pool", "sessions"]:
                payload = [{"name": "mac", "status": "ready", "active_assignments": 0, "sessions": []}]
                return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        info = tar_job.launch_with_heartbeat(
            account="mac",
            session="perceivedvoice-aaaaaaaa",
            gpu="T4",
            bundle_dir=pack_dir,
            manifest=manifest,
            entry_path=entry_path,
            target=target,
            timeout=7200,
            heartbeat_every_archives=4,
            heartbeat_every_seconds=180,
            runner=fake_runner,
            clock=lambda: next(times),
        )
        assert info["uploaded_archives"] == 5
        assert info["heartbeats"] == 2
        assert (target / "receipt.json").read_bytes() == receipt_bytes
        keepalives = [
            i
            for i, (cmd, stdin) in enumerate(commands)
            if cmd[:4] == ["colab-pool", "use", "mac", "exec"] and stdin == tar_job.KEEPALIVE_CODE
        ]
        uploads = [
            i
            for i, (cmd, _) in enumerate(commands)
            if cmd[:4] == ["colab-pool", "use", "mac", "upload"] and cmd[-1].endswith(".tar")
        ]
        assert len(keepalives) == 2
        assert uploads[3] < keepalives[0] < uploads[4]
        assert uploads[4] < keepalives[1]
        assert commands[-2][0] == ["colab-pool", "stop", "-a", "mac", "-s", "perceivedvoice-aaaaaaaa"]
        assert commands[-1][0] == ["colab-pool", "sessions", "-a", "mac", "--json"]
        release = json.loads((target / "release.json").read_bytes())
        assert release["leaked"] is False
        assert release["active_assignments"] == 0


def test_guaranteed_finally_stop_on_upload_failure():
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp).resolve()
        _, plan, files = make_synthetic_study(base, shard_count=4, shard_bytes=8192)
        pack_dir = base / "pack"
        manifest, entry_path = tar_job.pack_bundle(
            pack_dir,
            files,
            plan,
            "v6_perceived_voice_gpu.py",
            max_tar_bytes=20_480,
        )
        target = base / "target"
        target.mkdir()
        seen = []
        upload_count = 0

        def failing_runner(cmd, **kwargs):
            nonlocal upload_count
            seen.append(list(cmd))
            if cmd[:4] == ["colab-pool", "use", "mac", "upload"]:
                upload_count += 1
                if upload_count == 4:
                    raise subprocess.CalledProcessError(1, cmd)
            if cmd[:2] == ["colab-pool", "sessions"]:
                payload = [{"name": "mac", "status": "ready", "active_assignments": 0, "sessions": []}]
                return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with pytest.raises(subprocess.CalledProcessError):
            tar_job.launch_with_heartbeat(
                account="mac",
                session="perceivedvoice-bbbbbbbb",
                gpu="T4",
                bundle_dir=pack_dir,
                manifest=manifest,
                entry_path=entry_path,
                target=target,
                runner=failing_runner,
                clock=lambda: 0.0,
            )
        assert ["colab-pool", "stop", "-a", "mac", "-s", "perceivedvoice-bbbbbbbb"] in seen
        assert ["colab-pool", "sessions", "-a", "mac", "--json"] in seen
        release = json.loads((target / "release.json").read_bytes())
        assert release["stop_returncode"] == 0
        assert release["leaked"] is False


def test_p101b_pins_and_preview_parity_and_account_selection():
    stop, transport = launcher.verify_p101_pins()
    assert stop["study"] == "P101"
    assert transport["max_tar_bytes"] == 40_000_000
    assert transport["heartbeat_every_archives"] == 4
    assert transport["heartbeat_every_seconds"] == 180

    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp).resolve()
        _, plan, files = make_synthetic_study(base, shard_count=6, shard_bytes=8192)
        fake_stage = SimpleNamespace(
            PROGRAM="v6_perceived_voice_gpu.py",
            FIT=base / "perceived_voice_adapters.json",
            ROOT=base / "out",
            design=lambda: {"training": {"device": "T4", "timeout": 7200}},
            bundle=lambda job: (plan | {"job": job}, files),
        )
        summary = launcher.preview(stage=fake_stage, max_tar_bytes=20_480)
        assert summary["archives"] == 4
        assert summary["max_archive_bytes"] <= 20_480
        assert summary["files"] == len(files) + 1
        assert summary["roundtrip"] == "verified"

    status_payload = {
        "accounts": [
            {
                "name": "vm",
                "status": "ready",
                "free": False,
                "balance_cu": 200.0,
                "active_assignments": 1,
                "sessions": [{"name": "busy-1"}],
            },
            {
                "name": "mac",
                "status": "ready",
                "free": True,
                "balance_cu": 120.0,
                "active_assignments": 0,
                "sessions": [],
            },
        ]
    }
    chosen, _ = launcher.select_free_account(
        "auto",
        runner=lambda cmd, **kwargs: subprocess.CompletedProcess(
            cmd, 0, stdout=json.dumps(status_payload), stderr=""
        ),
    )
    assert chosen == "mac"
    with pytest.raises(RuntimeError, match="not ready/free"):
        launcher.select_free_account(
            "vm",
            runner=lambda cmd, **kwargs: subprocess.CompletedProcess(
                cmd, 0, stdout=json.dumps(status_payload), stderr=""
            ),
        )


def test_colab_entry_rejects_tampered_manifest_and_launch_records_request_and_release():
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp).resolve()
        _, plan, files = make_synthetic_study(base, shard_count=4, shard_bytes=6000)
        pack_dir = base / "pack"
        _, entry_path = tar_job.pack_bundle(
            pack_dir,
            files,
            plan,
            "v6_perceived_voice_gpu.py",
            max_tar_bytes=20_480,
        )
        tampered = base / "tampered"
        shutil.copytree(pack_dir, tampered)
        manifest_file = tampered / "tar_manifest.json"
        manifest_file.write_text(manifest_file.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, str(tampered / entry_path.name)],
            cwd=str(tampered),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode != 0
        assert "tar_manifest.json SHA256 mismatch" in proc.stderr

        receipt_bytes = b'{"seconds": 12.5}\n'
        receipt_sha = hashlib.sha256(receipt_bytes).hexdigest()
        status_payload = {
            "accounts": [
                {
                    "name": "mac",
                    "status": "ready",
                    "free": True,
                    "balance_cu": 120.0,
                    "active_assignments": 0,
                    "sessions": [],
                }
            ]
        }

        def launch_runner(cmd, **kwargs):
            if cmd[:3] == ["colab-pool", "status", "--json"]:
                return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(status_payload), stderr="")
            if cmd[:4] == ["colab-pool", "use", "mac", "exec"]:
                code = kwargs.get("input") or ""
                if tar_job.RESULTS_SENTINEL in code:
                    inv = {"receipt.json": {"sha256": receipt_sha, "bytes": len(receipt_bytes)}}
                    return subprocess.CompletedProcess(
                        cmd,
                        0,
                        stdout=tar_job.RESULTS_SENTINEL + json.dumps(inv) + "\n",
                        stderr="",
                    )
            if cmd[:4] == ["colab-pool", "use", "mac", "download"]:
                Path(cmd[-1]).write_bytes(receipt_bytes)
            if cmd[:2] == ["colab-pool", "sessions"]:
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    stdout=json.dumps(status_payload["accounts"]),
                    stderr="",
                )
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        recorded_jobs = []
        fake_stage = SimpleNamespace(
            PROGRAM="v6_perceived_voice_gpu.py",
            FIT=base / "perceived_voice_adapters.json",
            ROOT=base / "out",
            design=lambda: {"training": {"device": "T4", "timeout": 7200}},
            bundle=lambda job: (plan | {"job": job}, files),
            record=lambda job: recorded_jobs.append(job) or {"training": {"seconds": 12.5}},
        )
        res = launcher.launch(
            account="auto",
            stage=fake_stage,
            max_tar_bytes=20_480,
            runner=launch_runner,
        )
        target = Path(res["target"])
        assert recorded_jobs == [res["job"]]
        assert json.loads((target / "request.json").read_bytes())["job"] == res["job"]
        assert (target / "receipt.json").read_bytes() == receipt_bytes
        release = json.loads((target / "release.json").read_bytes())
        assert release["account"] == "mac"
        assert release["leaked"] is False
        assert release["active_assignments"] == 0


def test_session_leak_raises_and_writes_release_json():
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp).resolve()
        _, plan, files = make_synthetic_study(base, shard_count=2, shard_bytes=4096)
        pack_dir = base / "pack"
        manifest, entry_path = tar_job.pack_bundle(
            pack_dir,
            files,
            plan,
            "v6_perceived_voice_gpu.py",
            max_tar_bytes=30_720,
        )
        target = base / "target"
        target.mkdir()
        receipt_bytes = b'{"ok": true}\n'
        receipt_sha = hashlib.sha256(receipt_bytes).hexdigest()

        def leaky_runner(cmd, **kwargs):
            if cmd[:4] == ["colab-pool", "use", "mac", "exec"]:
                code = kwargs.get("input") or ""
                if tar_job.RESULTS_SENTINEL in code:
                    inv = {"receipt.json": {"sha256": receipt_sha, "bytes": len(receipt_bytes)}}
                    return subprocess.CompletedProcess(
                        cmd,
                        0,
                        stdout=tar_job.RESULTS_SENTINEL + json.dumps(inv) + "\n",
                        stderr="",
                    )
            if cmd[:4] == ["colab-pool", "use", "mac", "download"]:
                Path(cmd[-1]).write_bytes(receipt_bytes)
            if cmd[:2] == ["colab-pool", "sessions"]:
                payload = [
                    {
                        "name": "mac",
                        "status": "ready",
                        "active_assignments": 1,
                        "sessions": [{"name": "perceivedvoice-cccccccc"}],
                    }
                ]
                return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with pytest.raises(RuntimeError, match="session leak"):
            tar_job.launch_with_heartbeat(
                account="mac",
                session="perceivedvoice-cccccccc",
                gpu="T4",
                bundle_dir=pack_dir,
                manifest=manifest,
                entry_path=entry_path,
                target=target,
                runner=leaky_runner,
                clock=lambda: 0.0,
            )
        release = json.loads((target / "release.json").read_bytes())
        assert release["leaked"] is True
        assert release["active_assignments"] == 1
