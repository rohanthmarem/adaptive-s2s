from __future__ import annotations

import hashlib
import struct
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import PurePosixPath

from reasoning_direct_groups import project, review_packet
from reasoning_direct_store import (
    committed, digest, implementation, parse, protocol, read, require, save, save_bytes, sha,
)

MANIFEST = "real_audio_bench_manifest.jsonl"
FIELDS = ("audio_path", "reader", "source_id", "question")
LIMIT = 6 * 1024**2


def download(url, limit):
    start = time.monotonic()
    req = urllib.request.Request(url, headers={"User-Agent": "adaptive-speech-research/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=12) as response:
            links = response.getheader("Link", "")
            require(response.status == 200 and 'rel="next"' not in links, "Incomplete tree or response")
            data = response.read(limit + 1)
            require(0 < len(data) <= limit and time.monotonic() - start < 30, "Download bound exceeded")
            return data
    except (urllib.error.URLError, OSError, TimeoutError):
        raise RuntimeError("Pinned public dataset request failed") from None


def tree_index(rows, spec):
    files = {}
    for row in rows:
        if row["type"] != "file":
            continue
        path = row["path"]
        require(path not in files and path == str(PurePosixPath(path)) and not path.startswith("/")
                and ".." not in PurePosixPath(path).parts, "Unsafe tree path")
        if path == MANIFEST or path.lower().endswith(".wav"):
            require(0 < row["size"] <= LIMIT, "Out-of-range source size")
            files[path] = {
                "size": row["size"], "hash": row.get("lfs", {}).get("oid", row["oid"]),
                "hash_type": "sha256" if row.get("lfs") else "git_blob",
            }
    require(MANIFEST in files and len(files) == spec["published_wavs"] + 1, "Incomplete pinned tree")
    require(sum(meta["size"] for meta in files.values()) < 88_000_000, "Source footprint changed")
    return files


def file_bytes(spec, path, meta, local):
    remote = f"https://huggingface.co/datasets/{spec['id']}/resolve/{spec['revision']}/"
    require(not local.is_symlink(), "Unexpected link in study cache")
    if local.exists():
        require(local.stat().st_size == meta["size"], "Truncated source cache")
        raw = local.read_bytes()
    else:
        raw = download(remote + urllib.parse.quote(path, safe="/"), meta["size"])
    require(len(raw) == meta["size"], "Truncated source data")
    check = sha(raw)
    if meta["hash_type"] == "git_blob":
        check = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw, usedforsecurity=False).hexdigest()
    require(check == meta["hash"], "Pinned source content mismatch")
    save_bytes(local, raw)
    return raw


def whitelist(raw):
    rows = []
    for line in raw.decode("utf-8-sig").splitlines():
        if line.strip():
            item = parse(line)
            rows.append({k: item[k] for k in FIELDS})
    return rows


def questions(study):
    spec = protocol()["source"]
    local = study.local("tree")
    if not local.exists():
        url = f"https://huggingface.co/api/datasets/{spec['id']}/tree/{spec['revision']}?recursive=true&limit=1000"
        listing = parse(download(url, 1024**2))
        save(local, tree_index(listing, spec))
    tree = read(local)
    raw = file_bytes(spec, MANIFEST, tree[MANIFEST], study.root / "escrow" / MANIFEST)
    rows = project(whitelist(raw), set(tree) - {MANIFEST})
    packet = review_packet(rows)
    require(len(packet) == len(rows) == spec["published_wavs"], "Published record count changed")
    require(len({r["reader"] for r in rows}) == spec["readers"], "Unexpected reader count")
    save(study.local("review"), packet)
    save(study.local("audit_template"), {
        "packet_sha256": digest(packet), "reviewed": 0, "merge": [], "uncertain": [],
    })
    summary = {
        "source": spec["id"], "revision": spec["revision"], "license": spec["license"],
        "manifest_sha256": sha(raw), "tree_sha256": digest(tree), "packet_sha256": digest(packet),
        "rows": len(rows), "readers": spec["readers"], "unresolvable_paths": sum(not r["path_ok"] for r in rows),
        "code": implementation("data", "groups"),
    }
    study.seal("questions", rows, summary, ())
    print(summary)


def wave_summary(raw):
    require(raw[:4] == b"RIFF" and raw[8:12] == b"WAVE" and len(raw) <= LIMIT, "Expected RIFF/WAVE")
    require(struct.unpack_from("<I", raw, 4)[0] == len(raw) - 8, "Incomplete RIFF")
    pieces = {}
    pos = 12
    while pos < len(raw):
        require(pos + 8 <= len(raw), "Malformed WAVE chunk header")
        key, size = struct.unpack_from("<4sI", raw, pos)
        pos += 8
        require(pos + size <= len(raw), "Truncated WAVE chunk")
        if key in (b"fmt ", b"data"):
            require(key not in pieces, "Ambiguous WAVE layout")
            pieces[key] = raw[pos:pos + size]
        pos += size + size % 2
    fmt, pcm = pieces[b"fmt "], pieces[b"data"]
    kind, channels, hz, rate, frame, bits = struct.unpack_from("<HHIIHH", fmt)
    if kind == 65534:
        require(len(fmt) >= 40, "Missing WAVE extensible format")
        kind = struct.unpack_from("<H", fmt, 24)[0]
    require(kind in (1, 3) and channels in (1, 2) and bits in (8, 16, 24, 32, 64)
            and frame * 8 == channels * bits and rate == hz * frame and 8000 <= hz <= 96000
            and len(pcm) % frame == 0 and 0 < len(pcm) <= rate * 60, "Unexpected WAV shape")
    return {
        "file_sha256": sha(raw), "bytes": len(raw), "frames": len(pcm) // frame, "hz": hz,
        "channels": channels, "bits": bits, "encoding": kind,
        "pcm_sha256": sha(struct.pack("<HHIH", kind, channels, hz, bits) + pcm),
    }


def audio_path(study, key):
    require(len(key) == 64 and all(c in "0123456789abcdef" for c in key), "Invalid clip ID")
    return study.root / "audio" / (key + ".wav")


def audio(study):
    spec = protocol()["source"]
    committed(study.public("groups"))
    grouped = study.load("groups", ("questions",))
    meta = {r["id"]: r for r in study.load("questions", ())}
    tree = read(study.local("tree"))
    require(digest(tree) == study.report("questions")["aggregate"]["tree_sha256"], "Tree drift")
    payload = sum(tree[meta[r["id"]]["path"]]["size"] for r in grouped if not r["exclude"])
    require(payload + tree[MANIFEST]["size"] + 1024**2 <= 87_100_000, "Selected payload over allowance")
    selected = []
    for row in grouped:
        if row["exclude"]:
            continue
        key = row["id"]
        require(row["fold"] in ("pilot", "dev", "blind"), "Unexpected reserve request")
        path = meta[key]["path"]
        raw = file_bytes(spec, path, tree[path], audio_path(study, key))
        selected.append(row | wave_summary(raw))
    counts = Counter(r["pcm_sha256"] for r in selected)
    for r in selected:
        if counts[r["pcm_sha256"]] > 1:
            r["exclude"] = "shared_pcm"
    summary = {
        "selected": len(selected), "valid": Counter(r["fold"] for r in selected if not r["exclude"]),
        "total_bytes": sum(r["bytes"] for r in selected), "unique_pcm": len(counts),
        "duplicates_excluded": sum(bool(r["exclude"]) for r in selected),
        "duration_s": round(sum(r["frames"] / r["hz"] for r in selected), 3),
        "rate_counts": Counter(str(r["hz"]) for r in selected),
        "code": implementation("data"),
    }
    study.seal("audio", selected, summary, ("groups",))
    print(summary)


def clips(study, phase):
    study.admit(phase)
    rows = study.load("audio", ("groups",))
    return [r for r in rows if not r["exclude"] and (r["fold"] == "blind") == (phase == "blind")]
