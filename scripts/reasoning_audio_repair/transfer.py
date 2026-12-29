from __future__ import annotations

import argparse
import os
import shutil
import stat
import time
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from .common import SOURCE, WORK, Rejected, check_id, checkpoint, load, offline, require, seal, show
from .footer import Redirects, URL, allowed


ARCHIVE = WORK / "audio.parquet"
SOURCE_LOCK = WORK / "source.json"
BLOCK = 1024**2
WAVE_BUDGET = 5632 * BLOCK
RESERVE = 2 * 1024**3


def available(folder, needed):
    require(shutil.disk_usage(folder).free >= needed, "disk_headroom")


def require_regular(path):
    metadata = path.lstat()
    require(stat.S_ISREG(metadata.st_mode) and metadata.st_nlink == 1 and metadata.st_mode & 0o077 == 0,
            "unexpected_staging_file")
    return metadata.st_size


def copy_response(answer, stream, first, size, folder, reserve):
    require(answer.status == 206 and allowed(answer.geturl()), "stream_origin")
    count = size - first
    headers = answer.headers
    require(headers.get("Content-Range") == f"bytes {first}-{size - 1}/{size}", "stream_range")
    require(headers.get("Content-Encoding", "identity") == "identity", "stream_encoding")
    require(headers.get("Content-Length") in (None, str(count)), "stream_length")
    remaining = count
    until_check = 64 * BLOCK
    while remaining:
        payload = answer.read(min(BLOCK, remaining))
        require(0 < len(payload) <= remaining, "stream_truncated")
        require(stream.write(payload) == len(payload), "short_write")
        remaining -= len(payload)
        until_check -= len(payload)
        if until_check <= 0:
            available(folder, max(remaining, reserve))
            until_check = 64 * BLOCK
    require(not answer.read(1), "stream_excess")
    stream.flush()
    os.fsync(stream.fileno())


def receive(destination, opener, size, target, *, offset=0, prefix=None,
            launch=25 * 1024**3, reserve=18 * 1024**3):
    require(0 <= offset <= size and (offset == 0 or prefix is not None), "resume_arguments")
    check_id(target)
    destination.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    require(destination.parent.resolve() == destination.parent and not os.path.lexists(destination),
            "source_path_occupied")
    part = destination.with_suffix(".part")
    if prefix is not None:
        require(require_regular(part) == offset and checkpoint(part) == check_id(prefix), "resume_identity")
    else:
        require(not os.path.lexists(part), "unexpected_partial")
    available(destination.parent, max(launch, size - offset + reserve))
    if offset < size:
        flags = os.O_WRONLY | os.O_NOFOLLOW | (os.O_APPEND if prefix is not None else os.O_CREAT | os.O_EXCL)
        with os.fdopen(os.open(part, flags, 0o600), "ab") as stream:
            require(os.fstat(stream.fileno()).st_size == offset, "offset_changed")
            request = Request(URL, headers={"Range": f"bytes={offset}-{size - 1}", "Accept-Encoding": "identity"})
            with opener.open(request, timeout=7) as answer:
                copy_response(answer, stream, offset, size, destination.parent, reserve)
    require(require_regular(part) == size and checkpoint(part) == target, "source_digest")
    os.link(part, destination)
    part.unlink()
    return {"bytes": size, "sha256": target, "received": size - offset}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--footer-pin", required=True)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--prefix-sha256")
    args = parser.parse_args()
    offline()
    os.umask(0o077)
    start = time.perf_counter_ns()
    try:
        summary = load(WORK / "footer.json", "footer", check_id(args.footer_pin))
        require(summary["rows_read"] == 0 and not summary["verified_full_file"], "wrong_footer")
        require(not os.path.lexists(SOURCE_LOCK), "already_staged")
        opener = build_opener(ProxyHandler({}), Redirects())
        result = receive(ARCHIVE, opener, SOURCE["bytes"], SOURCE["sha256"],
                         offset=args.offset, prefix=args.prefix_sha256)
        key = seal(SOURCE_LOCK, "source", {"footer": args.footer_pin, **result})
        show({"pin": key, "stage_ns": time.perf_counter_ns() - start, **result})
    except Exception as error:
        reason = str(error) if isinstance(error, Rejected) else type(error).__name__
        if isinstance(error, HTTPError):
            reason = f"http_{error.code}"
        elif isinstance(error, URLError):
            reason = "transport_" + type(error.reason).__name__
        show({"rejected": reason})
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
