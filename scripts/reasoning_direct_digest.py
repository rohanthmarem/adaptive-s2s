from __future__ import annotations

import fcntl
import hashlib
import mmap
import os
import resource
import stat
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from guard_spoken_reasoning import usage
from reasoning_direct_native import BINARY_SHA, stable
from reasoning_direct_store import frozen, protocol, require

BUFFER_BYTES = 256 * 1024
CHECKPOINT_BYTES = 512 * 2**20
DARWIN_F_RDAHEAD = 45


@dataclass(frozen=True)
class Asset:
    name: str
    path: Path
    sha256: str
    alias: Path | None = None


@dataclass(frozen=True)
class Identity:
    device: int
    inode: int
    size: int
    modified_ns: int
    changed_ns: int


def pinned_assets():
    from build_decode_native import BINARY, LIBRARIES
    from inkling_decode import ADAPTER, Q2, RELEASE, SERVER

    spec = protocol()["inference"]
    frozen("scripts/decode_native.cpp", "scripts/decode_native_gate.hpp", "scripts/benchmark_decode_native.py")
    require(RELEASE == spec["llama_cpp"], "Native release changed")
    return (
        Asset("executable", BINARY, BINARY_SHA),
        *(Asset(name, SERVER.parent / f"lib{name}.1.dylib", digest, SERVER.parent / f"lib{name}.dylib")
          for name, digest in LIBRARIES.items()),
        Asset("adapter", ADAPTER, spec["lora_sha256"]),
        Asset("model", Q2, spec["model_sha256"]),
    )


def identity(info):
    require(stat.S_ISREG(info.st_mode), "Expected a regular asset")
    return Identity(info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def check_path(asset, expected):
    require(identity(asset.path.stat()) == expected, f"Changed file for {asset.name}")
    if asset.alias is not None:
        require(identity(asset.alias.stat()) == expected, f"Changed library alias for {asset.name}")


def uncached(fd):
    require(sys.platform == "darwin" and hasattr(fcntl, "F_NOCACHE"), "Darwin descriptor controls required")
    fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
    fcntl.fcntl(fd, getattr(fcntl, "F_RDAHEAD", DARWIN_F_RDAHEAD), 0)


def verify_asset(asset, buffer, sample):
    expected = identity(asset.path.stat())
    if asset.alias is not None:
        require(asset.path.samefile(asset.alias), f"Changed library alias for {asset.name}")
    total, checkpoint = 0, CHECKPOINT_BYTES
    digest = hashlib.sha256()
    with asset.path.open("rb", buffering=0) as stream:
        fd = stream.fileno()
        require(identity(os.fstat(fd)) == expected, f"Replaced {asset.name} before reading")
        uncached(fd)
        while True:
            size = stream.readinto(buffer)
            require(type(size) is int and 0 <= size <= len(buffer), "Invalid read length")
            if not size:
                break
            total += size
            require(total <= expected.size, f"Unexpected growth of {asset.name}")
            with buffer[:size] as chunk:
                digest.update(chunk)
            if total >= checkpoint and total < expected.size:
                sample(asset.name, total)
                checkpoint += CHECKPOINT_BYTES
        require(total == expected.size and identity(os.fstat(fd)) == expected, f"Unstable read of {asset.name}")
    require(digest.hexdigest() == asset.sha256, f"SHA256 mismatch for {asset.name}")
    check_path(asset, expected)
    sample(asset.name, total)
    return expected


def verify_assets(assets, sample):
    with mmap.mmap(-1, BUFFER_BYTES) as scratch, memoryview(scratch) as buffer:
        return tuple(verify_asset(asset, buffer, sample) for asset in assets)


def footprint(watch):
    vm = watch.memory.stats
    unit = resource.getpagesize() / 2**20
    return {
        "free_inactive_mib": (vm.free + vm.inactive) * unit,
        "file_backed_mib": (vm.remaining[5] & 0xFFFFFFFF) * unit,
        "active_mib": vm.active * unit,
        "wired_mib": vm.wired * unit,
        "self_rss_mib": usage(os.getpid()).resident_bytes / 2**20,
        "self_peak_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
    }


def verified_paths(watch):
    require(watch.headroom is not None and not watch.headroom.children, "Expected a fresh development launch")
    start = time.monotonic()
    samples = watch.record["verification_io"] = []

    def sample(name, offset):
        sampled = time.monotonic()
        entry = {"asset": name, "offset": offset, "elapsed_s": sampled - start}
        samples.append(entry)
        try:
            watch.check(launching=True)
            require(not watch.record["max_swap_growth_mib"], "Unstable swap during verification")
        finally:
            entry.update(check_s=time.monotonic() - sampled, **footprint(watch))

    sample("entry", 0)
    assets = pinned_assets()
    sample("sources", 0)
    verified = verify_assets(assets, sample)
    watch.record["verification_s"] = time.monotonic() - start
    stable(watch)
    for asset, expected in zip(assets, verified, strict=True):
        check_path(asset, expected)
    paths = {asset.name: asset.path for asset in assets}
    return paths["executable"], paths["model"], paths["adapter"]
