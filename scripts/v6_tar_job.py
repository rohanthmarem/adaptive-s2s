from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tarfile
import time
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from scripts.v6_cache import digest

MAX_TAR_BYTES = 40_000_000
HEARTBEAT_EVERY_ARCHIVES = 4
HEARTBEAT_EVERY_SECONDS = 180
KEEPALIVE_CODE = "print('keepalive', flush=True)\n"
REMOTE_ROOT = "/content"
RESULTS_SENTINEL = "P101B_RESULTS_JSON:"
RESERVED_NAMES = frozenset({"tar_manifest.json", "colab_entry.py"})
VALID_GPUS = frozenset({"L4", "T4", "G4", "A100"})
SHA256_RE = re.compile(r"[a-f0-9]{64}")
JOB_RE = re.compile(r"[a-f0-9]{32}")
SHARD_RE = re.compile(r"features_\d+\.npz")


def normalize_rel_path(name):
    if (
        not isinstance(name, str)
        or not name
        or "\x00" in name
        or "\\" in name
        or name.startswith("/")
    ):
        raise ValueError(f"Unsafe relative path: {name!r}")
    parts = PurePosixPath(name).parts
    if not parts or any(part in ("", ".", "..", "/") for part in parts):
        raise ValueError(f"Unsafe relative path: {name!r}")
    canonical = "/".join(parts)
    if canonical != name:
        raise ValueError(f"Non-canonical relative path: {name!r}")
    return canonical


def collect_inputs(files):
    collected = {}
    for raw_name, raw_path in sorted(files.items(), key=lambda item: item[0]):
        rel_root = normalize_rel_path(raw_name)
        path = Path(raw_path)
        if path.is_symlink():
            raise ValueError(f"Symlink input rejected: {path}")
        if path.is_dir():
            for child in sorted(path.rglob("*"), key=lambda p: p.as_posix()):
                if child.is_symlink():
                    raise ValueError(f"Symlink input rejected: {child}")
                if child.is_dir():
                    continue
                if not child.is_file():
                    raise ValueError(f"Non-regular input rejected: {child}")
                rel_child = normalize_rel_path(
                    (PurePosixPath(rel_root) / child.relative_to(path).as_posix()).as_posix()
                )
                if rel_child in RESERVED_NAMES or rel_child in collected:
                    raise ValueError(f"Reserved or duplicate input: {rel_child}")
                collected[rel_child] = child.resolve()
        elif path.is_file():
            if rel_root in RESERVED_NAMES or rel_root in collected:
                raise ValueError(f"Reserved or duplicate input: {rel_root}")
            collected[rel_root] = path.resolve()
        else:
            raise ValueError(f"Missing or non-regular input: {path}")
    return dict(sorted(collected.items()))


def tar_member_info(rel_path, size):
    info = tarfile.TarInfo(name=rel_path)
    info.size = size
    info.mtime = 0
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    info.mode = 0o644
    info.type = tarfile.REGTYPE
    return info


def entry_tar_bytes(rel_path, size):
    header = len(tar_member_info(rel_path, size).tobuf(tarfile.USTAR_FORMAT))
    padded_data = ((size + 511) // 512) * 512
    return header + padded_data


def archive_padded_size(body_bytes):
    raw = body_bytes + 1024
    return ((raw + tarfile.RECORDSIZE - 1) // tarfile.RECORDSIZE) * tarfile.RECORDSIZE


def plan_groups(items, max_tar_bytes):
    if max_tar_bytes < tarfile.RECORDSIZE or max_tar_bytes > MAX_TAR_BYTES:
        raise ValueError(f"Invalid max_tar_bytes: {max_tar_bytes}")
    groups = []
    current = []
    body = 0
    for rel_path, path, size in items:
        needed = entry_tar_bytes(rel_path, size)
        if archive_padded_size(needed) > max_tar_bytes:
            raise ValueError(f"Single file exceeds max_tar_bytes: {rel_path}")
        if current and archive_padded_size(body + needed) > max_tar_bytes:
            groups.append(current)
            current = []
            body = 0
        current.append((rel_path, path, size))
        body += needed
    if current:
        groups.append(current)
    return groups


def write_tar(tar_path, items, max_tar_bytes):
    with tarfile.open(tar_path, "w", format=tarfile.USTAR_FORMAT) as archive:
        for rel_path, path, size in items:
            info = tar_member_info(rel_path, size)
            with path.open("rb") as stream:
                archive.addfile(info, stream)
    actual_size = tar_path.stat().st_size
    if actual_size > max_tar_bytes:
        tar_path.unlink(missing_ok=True)
        raise ValueError(f"Archive {tar_path.name} exceeded {max_tar_bytes} bytes: {actual_size}")
    return {
        "name": tar_path.name,
        "sha256": digest(tar_path),
        "bytes": actual_size,
        "members": [rel_path for rel_path, _, _ in items],
    }


def render_colab_entry(manifest_sha):
    return (
        "import hashlib\n"
        "import json\n"
        "import os\n"
        "import subprocess\n"
        "import sys\n"
        "import tarfile\n"
        "from pathlib import Path, PurePosixPath\n\n"
        f"MANIFEST_SHA = {manifest_sha!r}\n\n"
        "def sha256_file(path):\n"
        "    with path.open('rb') as stream:\n"
        "        return hashlib.file_digest(stream, 'sha256').hexdigest()\n\n"
        "def check_rel_path(name):\n"
        "    if not isinstance(name, str) or not name or '\\x00' in name or '\\\\' in name or name.startswith('/'):\n"
        "        raise ValueError(f'Unsafe member path: {name!r}')\n"
        "    parts = PurePosixPath(name).parts\n"
        "    if not parts or any(part in ('', '.', '..', '/') for part in parts):\n"
        "        raise ValueError(f'Unsafe member path: {name!r}')\n"
        "    if '/'.join(parts) != name:\n"
        "        raise ValueError(f'Non-canonical member path: {name!r}')\n"
        "    return name\n\n"
        "def safe_target(base, rel_path):\n"
        "    cur = base\n"
        "    for part in PurePosixPath(rel_path).parts[:-1]:\n"
        "        cur = cur / part\n"
        "        if cur.exists() and cur.is_symlink():\n"
        "            raise ValueError(f'Symlink parent rejected: {cur}')\n"
        "    dest = (base / rel_path).resolve()\n"
        "    if not dest.is_relative_to(base) or dest == base:\n"
        "        raise ValueError(f'Path escapes root: {rel_path}')\n"
        "    if dest.exists() and dest.is_symlink():\n"
        "        raise ValueError(f'Symlink target rejected: {dest}')\n"
        "    return dest\n\n"
        "def unpack_all(root):\n"
        "    base = Path(root).resolve()\n"
        "    manifest_path = base / 'tar_manifest.json'\n"
        "    if not manifest_path.is_file() or manifest_path.is_symlink():\n"
        "        raise ValueError('Missing tar_manifest.json')\n"
        "    if sha256_file(manifest_path) != MANIFEST_SHA:\n"
        "        raise ValueError('tar_manifest.json SHA256 mismatch')\n"
        "    manifest = json.loads(manifest_path.read_bytes())\n"
        "    archives = manifest['archives']\n"
        "    expected_files = manifest['files']\n"
        "    max_bytes = manifest['max_tar_bytes']\n"
        "    seen_members = set()\n"
        "    for entry in archives:\n"
        "        name = entry['name']\n"
        "        if Path(name).name != name or not name.endswith('.tar'):\n"
        "            raise ValueError(f'Invalid archive name: {name!r}')\n"
        "        tar_path = base / name\n"
        "        if not tar_path.is_file() or tar_path.is_symlink():\n"
        "            raise ValueError(f'Missing archive: {name}')\n"
        "        actual_size = tar_path.stat().st_size\n"
        "        if actual_size != entry['bytes'] or actual_size > max_bytes:\n"
        "            raise ValueError(f'Archive size mismatch: {name}')\n"
        "        if sha256_file(tar_path) != entry['sha256']:\n"
        "            raise ValueError(f'Archive SHA256 mismatch: {name}')\n"
        "        for rel in entry['members']:\n"
        "            check_rel_path(rel)\n"
        "            if rel in seen_members or rel not in expected_files:\n"
        "                raise ValueError(f'Invalid manifest member: {rel}')\n"
        "            seen_members.add(rel)\n"
        "    if seen_members != set(expected_files):\n"
        "        raise ValueError('Archive member inventory mismatch')\n"
        "    for entry in archives:\n"
        "        tar_path = base / entry['name']\n"
        "        expected_order = list(entry['members'])\n"
        "        expected_set = set(expected_order)\n"
        "        with tarfile.open(tar_path, 'r:') as tf:\n"
        "            members = tf.getmembers()\n"
        "            names = []\n"
        "            for member in members:\n"
        "                if (\n"
        "                    not member.isreg()\n"
        "                    or member.issym()\n"
        "                    or member.islnk()\n"
        "                    or member.isdev()\n"
        "                    or member.isfifo()\n"
        "                    or member.isdir()\n"
        "                ):\n"
        "                    raise ValueError(f'Rejected non-regular tar member: {member.name!r}')\n"
        "                rel = check_rel_path(member.name)\n"
        "                if rel not in expected_set:\n"
        "                    raise ValueError(f'Unexpected tar member: {rel}')\n"
        "                names.append(rel)\n"
        "            if len(names) != len(expected_order) or set(names) != expected_set:\n"
        "                raise ValueError(f'Member set mismatch in {entry[\"name\"]}')\n"
        "            for member in members:\n"
        "                rel = member.name\n"
        "                meta = expected_files[rel]\n"
        "                dest = safe_target(base, rel)\n"
        "                dest.parent.mkdir(parents=True, exist_ok=True)\n"
        "                src = tf.extractfile(member)\n"
        "                if src is None:\n"
        "                    raise ValueError(f'Unreadable tar member: {rel}')\n"
        "                hasher = hashlib.sha256()\n"
        "                written = 0\n"
        "                with src, dest.open('wb') as dst:\n"
        "                    while chunk := src.read(1048576):\n"
        "                        dst.write(chunk)\n"
        "                        hasher.update(chunk)\n"
        "                        written += len(chunk)\n"
        "                if written != meta['bytes'] or hasher.hexdigest() != meta['sha256']:\n"
        "                    raise ValueError(f'Extracted file mismatch: {rel}')\n"
        "        tar_path.unlink()\n"
        "    for rel, meta in expected_files.items():\n"
        "        dest = safe_target(base, rel)\n"
        "        if not dest.is_file() or dest.stat().st_size != meta['bytes']:\n"
        "            raise ValueError(f'Post-extract size mismatch: {rel}')\n"
        "        if sha256_file(dest) != meta['sha256']:\n"
        "            raise ValueError(f'Post-extract SHA256 mismatch: {rel}')\n"
        "    req = json.loads((base / 'request.json').read_bytes())\n"
        "    if req['job'] != manifest['job']:\n"
        "        raise ValueError('Job mismatch in request.json')\n"
        "    for rel, expected_sha in req['files'].items():\n"
        "        if rel not in expected_files or expected_files[rel]['sha256'] != expected_sha:\n"
        "            raise ValueError(f'Request manifest mismatch: {rel}')\n"
        "        if sha256_file(base / rel) != expected_sha:\n"
        "            raise ValueError(f'Request file SHA256 mismatch: {rel}')\n"
        "    return manifest, req\n\n"
        "def run_program(root, manifest, req):\n"
        "    base = Path(root).resolve()\n"
        "    program = manifest['program']\n"
        "    if program not in req['files']:\n"
        "        raise ValueError('Program missing from request.json')\n"
        "    program_path = safe_target(base, program)\n"
        "    if sha256_file(program_path) != req['files'][program]:\n"
        "        raise ValueError('Program SHA256 mismatch')\n"
        "    cmd = [sys.executable, '-u', str(program_path), '--job', manifest['job']]\n"
        "    env = os.environ | {'PYTHONUNBUFFERED': '1', 'PYTHONPATH': str(base)}\n"
        "    if getattr(sys.stdout, 'pub_thread', None) is not None:\n"
        "        with subprocess.Popen(\n"
        "            cmd,\n"
        "            cwd=str(base),\n"
        "            env=env,\n"
        "            stdout=subprocess.PIPE,\n"
        "            stderr=subprocess.STDOUT,\n"
        "            text=True,\n"
        "            bufsize=1,\n"
        "        ) as proc:\n"
        "            if proc.stdout is not None:\n"
        "                for line in proc.stdout:\n"
        "                    sys.stdout.write(line)\n"
        "                    sys.stdout.flush()\n"
        "            rc = proc.wait()\n"
        "        if rc != 0:\n"
        "            raise subprocess.CalledProcessError(rc, cmd)\n"
        "        return\n"
        "    subprocess.run(cmd, cwd=str(base), env=env, check=True)\n\n"
        "def main():\n"
        "    root = Path.cwd().resolve()\n"
        "    manifest, req = unpack_all(root)\n"
        "    run_program(root, manifest, req)\n\n"
        "if __name__ == '__main__':\n"
        "    main()\n"
    )


def pack_bundle(
    bundle_dir,
    files,
    plan,
    program,
    *,
    request_path=None,
    max_tar_bytes=MAX_TAR_BYTES,
):
    job = plan.get("job", "")
    if not isinstance(job, str) or not JOB_RE.fullmatch(job):
        raise ValueError("Invalid job identifier")
    if "request.json" in files:
        raise ValueError("request.json must be generated from plan")
    if max_tar_bytes < tarfile.RECORDSIZE or max_tar_bytes > MAX_TAR_BYTES:
        raise ValueError(f"max_tar_bytes must be within [{tarfile.RECORDSIZE}, {MAX_TAR_BYTES}]")
    bundle_root = Path(bundle_dir).resolve()
    bundle_root.mkdir(parents=True, exist_ok=True)
    req_text = json.dumps(plan, indent=2, allow_nan=False) + "\n"
    temp_req = None
    if request_path is not None:
        req_file = Path(request_path).resolve()
        if req_file.read_text(encoding="utf-8") != req_text:
            raise ValueError("Existing request.json does not match plan")
    else:
        temp_req = bundle_root / ".request_stage.json"
        temp_req.write_text(req_text, encoding="utf-8")
        req_file = temp_req
    try:
        collected = collect_inputs(files | {"request.json": req_file})
        if program not in collected:
            raise ValueError(f"Missing program in bundle inputs: {program}")
        for rel_path, expected_sha in plan["files"].items():
            if rel_path not in collected:
                raise ValueError(f"Missing pinned input: {rel_path}")
            if digest(collected[rel_path]) != expected_sha:
                raise ValueError(f"Input SHA256 mismatch for {rel_path}")
        shard_names = set(plan.get("shards") or ())
        if not shard_names:
            shard_names = {rel for rel in collected if SHARD_RE.fullmatch(rel)}
        asset_items = []
        shard_items = []
        file_meta = {}
        for rel_path, path in collected.items():
            size = path.stat().st_size
            file_sha = digest(path)
            entry = (rel_path, path, size)
            if rel_path in shard_names:
                shard_items.append(entry)
            else:
                asset_items.append(entry)
            file_meta[rel_path] = {"sha256": file_sha, "bytes": size}
        archives = []
        asset_groups = plan_groups(asset_items, max_tar_bytes)
        for index, group in enumerate(asset_groups):
            tar_name = "assets.tar" if len(asset_groups) == 1 else f"assets_{index:02d}.tar"
            info = write_tar(bundle_root / tar_name, group, max_tar_bytes)
            archives.append(info)
            for rel_path in info["members"]:
                file_meta[rel_path]["archive"] = tar_name
        shard_groups = plan_groups(shard_items, max_tar_bytes)
        for index, group in enumerate(shard_groups):
            tar_name = f"shards_{index:02d}.tar"
            info = write_tar(bundle_root / tar_name, group, max_tar_bytes)
            archives.append(info)
            for rel_path in info["members"]:
                file_meta[rel_path]["archive"] = tar_name
        manifest = {
            "version": 1,
            "job": job,
            "program": program,
            "max_tar_bytes": max_tar_bytes,
            "total_archive_bytes": sum(item["bytes"] for item in archives),
            "total_file_bytes": sum(item["bytes"] for item in file_meta.values()),
            "archives": archives,
            "files": dict(sorted(file_meta.items())),
        }
        manifest_path = bundle_root / "tar_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        entry_path = bundle_root / "colab_entry.py"
        entry_path.write_text(render_colab_entry(digest(manifest_path)), encoding="utf-8")
        return manifest, entry_path
    finally:
        if temp_req is not None:
            temp_req.unlink(missing_ok=True)


def _safe_extract_target(base, rel_path):
    cur = base
    for part in PurePosixPath(rel_path).parts[:-1]:
        cur = cur / part
        if cur.exists() and cur.is_symlink():
            raise ValueError(f"Symlink parent rejected: {cur}")
    dest = (base / rel_path).resolve()
    if not dest.is_relative_to(base) or dest == base:
        raise ValueError(f"Path escapes root: {rel_path}")
    if dest.exists() and dest.is_symlink():
        raise ValueError(f"Symlink target rejected: {dest}")
    return dest


def unpack_and_verify(root, *, expected_manifest_sha=None):
    base = Path(root).resolve()
    manifest_path = base / "tar_manifest.json"
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise ValueError("Missing tar_manifest.json")
    if expected_manifest_sha is not None and digest(manifest_path) != expected_manifest_sha:
        raise ValueError("tar_manifest.json SHA256 mismatch")
    manifest = json.loads(manifest_path.read_bytes())
    archives = manifest["archives"]
    expected_files = manifest["files"]
    max_bytes = manifest["max_tar_bytes"]
    seen_members = set()
    for entry in archives:
        name = entry["name"]
        if Path(name).name != name or not name.endswith(".tar"):
            raise ValueError(f"Invalid archive name: {name!r}")
        tar_path = base / name
        if not tar_path.is_file() or tar_path.is_symlink():
            raise ValueError(f"Missing archive: {name}")
        actual_size = tar_path.stat().st_size
        if actual_size != entry["bytes"] or actual_size > max_bytes:
            raise ValueError(f"Archive size mismatch: {name}")
        if digest(tar_path) != entry["sha256"]:
            raise ValueError(f"Archive SHA256 mismatch: {name}")
        for rel in entry["members"]:
            normalize_rel_path(rel)
            if rel in seen_members or rel not in expected_files:
                raise ValueError(f"Invalid manifest member: {rel}")
            seen_members.add(rel)
    if seen_members != set(expected_files):
        raise ValueError("Archive member inventory mismatch")
    for entry in archives:
        tar_path = base / entry["name"]
        expected_order = list(entry["members"])
        expected_set = set(expected_order)
        with tarfile.open(tar_path, "r:") as archive:
            members = archive.getmembers()
            names = []
            for member in members:
                if (
                    not member.isreg()
                    or member.issym()
                    or member.islnk()
                    or member.isdev()
                    or member.isfifo()
                    or member.isdir()
                ):
                    raise ValueError(f"Rejected non-regular tar member: {member.name!r}")
                rel = normalize_rel_path(member.name)
                if rel not in expected_set:
                    raise ValueError(f"Unexpected tar member: {rel}")
                names.append(rel)
            if len(names) != len(expected_order) or set(names) != expected_set:
                raise ValueError(f"Member set mismatch in {entry['name']}")
            for member in members:
                rel = member.name
                meta = expected_files[rel]
                dest = _safe_extract_target(base, rel)
                dest.parent.mkdir(parents=True, exist_ok=True)
                src = archive.extractfile(member)
                if src is None:
                    raise ValueError(f"Unreadable tar member: {rel}")
                hasher = hashlib.sha256()
                written = 0
                with src, dest.open("wb") as dst:
                    while chunk := src.read(1048576):
                        dst.write(chunk)
                        hasher.update(chunk)
                        written += len(chunk)
                if written != meta["bytes"] or hasher.hexdigest() != meta["sha256"]:
                    raise ValueError(f"Extracted file mismatch: {rel}")
        tar_path.unlink()
    for rel, meta in expected_files.items():
        dest = _safe_extract_target(base, rel)
        if not dest.is_file() or dest.stat().st_size != meta["bytes"]:
            raise ValueError(f"Post-extract size mismatch: {rel}")
        if digest(dest) != meta["sha256"]:
            raise ValueError(f"Post-extract SHA256 mismatch: {rel}")
    req = json.loads((base / "request.json").read_bytes())
    if req["job"] != manifest["job"]:
        raise ValueError("Job mismatch in request.json")
    for rel, expected_sha in req["files"].items():
        if rel not in expected_files or expected_files[rel]["sha256"] != expected_sha:
            raise ValueError(f"Request manifest mismatch: {rel}")
        if digest(base / rel) != expected_sha:
            raise ValueError(f"Request file SHA256 mismatch: {rel}")
    return manifest, req


def remote_results_probe_code(remote_dir=f"{REMOTE_ROOT}/results"):
    return (
        "import hashlib, json\n"
        "from pathlib import Path\n"
        f"root = Path({remote_dir!r})\n"
        "if not root.is_dir():\n"
        "    raise FileNotFoundError(f'Missing results dir: {root}')\n"
        "items = {}\n"
        "for path in sorted(root.iterdir(), key=lambda p: p.name):\n"
        "    if path.is_symlink() or not path.is_file():\n"
        "        raise ValueError(f'Unexpected result entry: {path.name}')\n"
        "    with path.open('rb') as stream:\n"
        "        sha = hashlib.file_digest(stream, 'sha256').hexdigest()\n"
        "    items[path.name] = {'sha256': sha, 'bytes': path.stat().st_size}\n"
        f"print({RESULTS_SENTINEL!r} + json.dumps(items, sort_keys=True), flush=True)\n"
    )


def parse_results_inventory(stdout):
    found = None
    for line in stdout.splitlines():
        if line.startswith(RESULTS_SENTINEL):
            found = json.loads(line[len(RESULTS_SENTINEL) :])
    if not isinstance(found, dict) or not found:
        raise ValueError("Missing remote results inventory")
    for name, meta in found.items():
        if (
            not isinstance(name, str)
            or Path(name).name != name
            or name in {".", "..", "request.json", "release.json"}
            or not isinstance(meta, dict)
            or not SHA256_RE.fullmatch(str(meta.get("sha256", "")))
            or type(meta.get("bytes")) is not int
            or meta["bytes"] < 0
        ):
            raise ValueError(f"Invalid remote result metadata: {name!r}")
    return found


def colab_env():
    return os.environ | {
        "PYTHONUNBUFFERED": "1",
        "COLAB_CLI_ASSIGN_RETRIES": "0",
        "COLAB_CLI_REQUEST_TIMEOUT": "120",
    }


def release_session(account, session, *, env, target=None, runner=subprocess.run):
    stop_proc = runner(
        ["colab-pool", "stop", "-a", account, "-s", session],
        check=False,
        env=env,
    )
    sessions_proc = runner(
        ["colab-pool", "sessions", "-a", account, "--json"],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    remaining_sessions = []
    active_assignments = None
    sessions_parsed = False
    if sessions_proc.returncode == 0 and sessions_proc.stdout:
        try:
            statuses = json.loads(sessions_proc.stdout)
        except json.JSONDecodeError:
            statuses = []
        if isinstance(statuses, list):
            for item in statuses:
                if isinstance(item, dict) and item.get("name") == account:
                    remaining_sessions = list(item.get("sessions") or [])
                    active_assignments = item.get("active_assignments")
                    sessions_parsed = True
                    break
    leaked = (
        not sessions_parsed
        or any(s.get("name") == session for s in remaining_sessions)
        or active_assignments != 0
    )
    record = {
        "account": account,
        "session": session,
        "stop_returncode": stop_proc.returncode,
        "sessions_returncode": sessions_proc.returncode,
        "active_assignments": active_assignments,
        "remaining_sessions": remaining_sessions,
        "leaked": leaked,
        "released_utc": datetime.now(UTC).isoformat(),
    }
    if target is not None:
        target_dir = Path(target)
        if target_dir.is_dir():
            (target_dir / "release.json").write_text(
                json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8",
            )
    return record


def download_results(account, session, target, *, env, runner=subprocess.run):
    target_dir = Path(target).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    probe = runner(
        ["colab-pool", "use", account, "exec", "-s", session, "--timeout", "120"],
        input=remote_results_probe_code(),
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    inventory = parse_results_inventory(probe.stdout)
    for name, meta in sorted(inventory.items()):
        dest = target_dir / name
        runner(
            [
                "colab-pool",
                "use",
                account,
                "download",
                "-s",
                session,
                f"{REMOTE_ROOT}/results/{name}",
                str(dest),
            ],
            check=True,
            env=env,
        )
        if not dest.is_file() or dest.stat().st_size != meta["bytes"]:
            raise ValueError(f"Downloaded result size mismatch: {name}")
        if digest(dest) != meta["sha256"]:
            raise ValueError(f"Downloaded result SHA256 mismatch: {name}")
    return inventory


def launch_with_heartbeat(
    *,
    account,
    session,
    gpu,
    bundle_dir,
    manifest,
    entry_path,
    target,
    timeout=7200,
    heartbeat_every_archives=HEARTBEAT_EVERY_ARCHIVES,
    heartbeat_every_seconds=HEARTBEAT_EVERY_SECONDS,
    runner=subprocess.run,
    clock=time.monotonic,
):
    if not account or account == "auto":
        raise ValueError("launch_with_heartbeat requires a resolved concrete account")
    if gpu not in VALID_GPUS or not 0 < timeout <= 39600:
        raise ValueError("Unsupported GPU or timeout request")
    if heartbeat_every_archives < 1 or heartbeat_every_seconds <= 0:
        raise ValueError("Invalid heartbeat cadence")
    bundle_root = Path(bundle_dir).resolve()
    manifest_path = bundle_root / "tar_manifest.json"
    entry_file = Path(entry_path).resolve()
    target_dir = Path(target).resolve()
    env = colab_env()
    heartbeats = 0
    uploaded_archives = 0
    failed = False
    release = None
    try:
        runner(
            ["colab-pool", "use", account, "new", "-s", session, "--gpu", gpu],
            check=True,
            env=env,
        )
        runner(
            [
                "colab-pool",
                "use",
                account,
                "upload",
                "-s",
                session,
                str(manifest_path),
                f"{REMOTE_ROOT}/tar_manifest.json",
            ],
            check=True,
            env=env,
        )
        runner(
            [
                "colab-pool",
                "use",
                account,
                "upload",
                "-s",
                session,
                str(entry_file),
                f"{REMOTE_ROOT}/colab_entry.py",
            ],
            check=True,
            env=env,
        )
        last_heartbeat = clock()
        since_heartbeat = 0
        for archive in manifest["archives"]:
            tar_name = archive["name"]
            local_tar = bundle_root / tar_name
            runner(
                [
                    "colab-pool",
                    "use",
                    account,
                    "upload",
                    "-s",
                    session,
                    str(local_tar),
                    f"{REMOTE_ROOT}/{tar_name}",
                ],
                check=True,
                env=env,
            )
            uploaded_archives += 1
            since_heartbeat += 1
            if (
                since_heartbeat >= heartbeat_every_archives
                or clock() - last_heartbeat >= heartbeat_every_seconds
            ):
                runner(
                    [
                        "colab-pool",
                        "use",
                        account,
                        "exec",
                        "-s",
                        session,
                        "--timeout",
                        "60",
                    ],
                    input=KEEPALIVE_CODE,
                    text=True,
                    check=True,
                    env=env,
                )
                heartbeats += 1
                since_heartbeat = 0
                last_heartbeat = clock()
        runner(
            [
                "colab-pool",
                "use",
                account,
                "exec",
                "-s",
                session,
                "-f",
                str(entry_file),
                "--timeout",
                str(timeout),
            ],
            check=True,
            env=env,
        )
        downloaded = download_results(
            account,
            session,
            target_dir,
            env=env,
            runner=runner,
        )
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
        failed = True
        raise
    finally:
        release = release_session(
            account,
            session,
            env=env,
            target=target_dir,
            runner=runner,
        )
    if not failed and release["leaked"]:
        raise RuntimeError(f"Colab session leak detected on {account}: {session}")
    return {
        "account": account,
        "session": session,
        "uploaded_archives": uploaded_archives,
        "heartbeats": heartbeats,
        "downloaded": downloaded,
        "release": release,
    }
