import http.client
import os
import re
import ssl
from contextlib import closing
from urllib.parse import urljoin, urlsplit

from . import FETCH, FILES, PROTOCOL, check, digest, io, load, persist, sha, verified


def endpoint(url):
    check(url.isascii() and len(url) <= 32768 and all(32 < ord(c) < 127 for c in url), "bad_url")
    parts = urlsplit(url)
    host = parts.hostname or ""
    check(
        parts.scheme == "https" and not parts.fragment and parts.netloc in {host, host + ":443"}
        and parts.path.startswith("/") and "\\" not in url and not parts.path.startswith("//")
        and (
            host in {"huggingface.co", "cdn-lfs.huggingface.co", "cas-bridge.xethub.hf.co"}
            or re.fullmatch(r"cdn-lfs(?:-[a-z0-9]+)*\.hf\.co", host)
        ), "unsafe_redirect",
    )
    return host, parts.path + ("?" + parts.query if parts.query else "")


def connect(host):
    return http.client.HTTPSConnection(
        host, timeout=FETCH["timeout_seconds"], context=ssl.create_default_context(),
    )


def block(file, start, size, guard, connection=connect):
    url = FETCH["route"].format(repo=FETCH["repo"], revision=FETCH["revision"], filename=file["name"])
    end = start + size - 1
    check(0 <= start <= end < file["bytes"], "transfer_bounds")
    headers = {"Accept-Encoding": "identity", "Range": f"bytes={start}-{end}", "Connection": "close"}
    for turn in range(FETCH["redirect_limit"] + 1):
        guard()
        host, target = endpoint(url)
        with closing(connection(host)) as client:
            client.request("GET", target, headers=headers)
            with client.getresponse() as response:
                if response.status in (301, 302, 303, 307, 308):
                    location = response.getheader("Location")
                    check(turn < FETCH["redirect_limit"] and location, "redirect_limit")
                    url = urljoin(url, location)
                    continue
                if response.status in (408, 425, 429) or 500 <= response.status < 600:
                    raise ConnectionError("temporary_status")
                check(response.getheader("Content-Encoding", "identity") == "identity", "http_encoding")
                expected = f"bytes {start}-{end}/{file['bytes']}"
                extent = response.getheader("Content-Range")
                whole = start == 0 and size == file["bytes"] and response.status == 200 and extent is None
                check(whole or response.status == 206 and extent == expected, "http_range")
                length = response.getheader("Content-Length")
                transfer = response.getheader("Transfer-Encoding")
                check(
                    (length == str(size) and transfer is None) or
                    (length is None and transfer in (None, "chunked")), "http_length",
                )
                payload = bytearray()
                while len(payload) < size:
                    guard()
                    try:
                        buf = response.read(min(131072, size - len(payload)))
                    except http.client.IncompleteRead as exc:
                        raise ConnectionError("short_read") from exc
                    if not buf:
                        raise ConnectionError("short_read")
                    check(len(payload) + len(buf) <= size, "long_read")
                    payload.extend(buf)
                check(not response.read(1), "long_read")
                guard()
                return bytes(payload)
    raise ValueError("redirect_limit")


def reservation(index, file, offset, parent):
    remaining = file["bytes"] - offset
    size = min(FETCH["request_bytes"], remaining)
    check(0 < size <= remaining, "transfer_bounds")
    return {
        "attempt": index, "source": file["sha256"], "offset": offset, "size": size, "parent": parent,
        "charged": size + 1 + FETCH["redirect_limit"] * FETCH["redirect_bytes"],
    }


def collect(root, guard, requester=block, files=FILES, ceiling=FETCH["ceiling_bytes"]):
    ledger = root / "range"
    ledger.mkdir(mode=0o700, parents=True, exist_ok=True)
    io.local(ledger)
    attempts = sorted(ledger.glob("*.begin"))
    check(len(attempts) <= 2048 and 0 < ceiling <= FETCH["ceiling_bytes"], "attempt_limit")
    spent = index = interrupted = 0
    parent = PROTOCOL
    for file in files:
        guard()
        target = root / file["name"]
        assembled = target.with_suffix(".assembling")
        offset = 0
        pieces = []
        while offset < file["bytes"]:
            guard()
            record = reservation(index, file, offset, parent)
            spent += record["charged"]
            check(spent <= ceiling, "download_ceiling")
            prefix = ledger / f"{index:04}"
            start = prefix.with_suffix(".begin")
            complete = prefix.with_suffix(".ok")
            part = prefix.with_suffix(".block")
            if index < len(attempts):
                check(attempts[index] == start and load(start) == record, "reservation_chain")
            else:
                check(not any(io.local(p).exists() for p in (complete, part, target)), "orphan_transfer")
                persist(start, record)
                payload = requester(file, offset, record["size"], guard)
                check(len(payload) == record["size"], "range_size")
                io.publish(part, payload)
                persist(complete, {"reservation": digest(record), "sha256": sha(payload)})
                del payload
            index += 1
            if not io.local(complete).exists():
                interrupted += 1
                parent = digest([record, None])
                continue
            seal = load(complete)
            check(set(seal) == {"reservation", "sha256"} and seal["reservation"] == digest(record), "block_record")
            with verified(part, record["size"], seal["sha256"], guard):
                pass
            pieces.append((part, record["size"], seal["sha256"]))
            offset += record["size"]
            parent = digest([record, seal])
        if not io.local(target).exists():
            io.local(assembled)
            fd = os.open(assembled, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "wb") as stream:
                check(os.fstat(fd).st_nlink == 1 and assembled.is_file(), "assembly_path")
                stream.truncate(0)
                for path, count, expected in pieces:
                    guard()
                    stream.write(io.checked(path, expected, count))
                stream.flush()
                os.fsync(fd)
            with verified(assembled, file["bytes"], file["sha256"], guard):
                pass
            os.link(assembled, target)
        with verified(target, file["bytes"], file["sha256"], guard):
            pass
    check(index >= len(attempts) and spent <= ceiling, "extra_attempts")
    return {
        "attempts": index, "interrupted": interrupted, "charged_bytes": spent, "journal_sha256": parent,
        "source_bytes": sum(f["bytes"] for f in files), "sources": len(files),
    }
