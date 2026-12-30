from __future__ import annotations

import hashlib
import math
import re
import time
from contextlib import contextmanager
from http.client import HTTPSConnection
from urllib.parse import quote, urljoin, urlsplit

from scripts import policy_spokenwoz as io
from scripts.policy_apptek_data import EXEC, HELD, canonical, digest, key, require
from scripts.policy_spokenwoz_data import DECODER


HOST = "https://huggingface.co"
REPO = HELD["repo"]
REV = HELD["revision"]
REDIRECT = 65536
TREE_LIMIT = 1 << 20
KINDS = ("test", "diarization")


def safe(path):
    pieces = path.split("/")
    require(all(re.fullmatch(r"[A-Za-z0-9_. -]+", x) and x == x.strip() and not x.startswith(".")
                for x in pieces), "unsafe_path")
    return path


def fits(charged, payload):
    require(type(charged) is int and type(payload) is int and 0 <= charged and payload > 0, "invalid_transfer_cost")
    return charged + payload + 5 * REDIRECT + 1 <= EXEC["payload_bytes"]


def tree(kind, accent):
    require(kind in KINDS and accent in HELD["accents"], "unknown_tree")
    scope = quote(f"{kind}/{accent}", safe="")
    return f"{HOST}/api/datasets/{REPO}/tree/{REV}/{scope}?recursive=true&expand=false"


def resolve(path):
    return f"{HOST}/datasets/{REPO}/resolve/{REV}/{quote(safe(path), safe='/')}"


def permitted(url):
    parsed = urlsplit(url)
    require(parsed.scheme == "https" and parsed.port in (None, 443) and parsed.username is None
            and not parsed.fragment and parsed.hostname and "\n" not in url and "\r" not in url
            and len(url) <= 16384, "unsafe_redirect")
    require(parsed.hostname in ("huggingface.co", "cas-bridge.xethub.hf.co", "cdn-lfs.huggingface.co")
            or re.fullmatch(r"(?:[a-z0-9-]+\.)*(?:cdn|cdn-lfs(?:-[a-z0-9]+)*)\.hf\.co", parsed.hostname),
            "untrusted_host")
    return parsed


@contextmanager
def request(url):
    endpoint = permitted(url)
    conn = HTTPSConnection(endpoint.hostname, timeout=12)
    try:
        path = endpoint.path + ("?" + endpoint.query if endpoint.query else "")
        conn.request("GET", path, headers={"Accept-Encoding": "identity", "User-Agent": "P98-evaluation/1.0"})
        with conn.getresponse() as response:
            yield response
    finally:
        conn.close()


def pin(entry):
    size, oid = entry["size"], entry["oid"]
    require(entry["type"] == "file" and type(size) is int and 0 < size <= 64 << 20
            and re.fullmatch(r"[0-9a-f]{40}", oid), "tree_entry")
    lfs = entry.get("lfs")
    if lfs is not None:
        require(lfs["size"] == size and re.fullmatch(r"[0-9a-f]{64}", lfs["oid"]), "lfs_pin")
    return {"name": safe(entry["path"]), "bytes": size, "oid": oid, "sha256": lfs["oid"] if lfs else None}


def verify(expected, raw):
    require(len(raw) == expected["bytes"], "payload_size")
    if expected["sha256"]:
        require(digest(raw) == expected["sha256"], "lfs_digest")
    else:
        sha = hashlib.sha1(f"blob {len(raw)}\0".encode())
        sha.update(raw)
        require(sha.hexdigest() == expected["oid"], "git_blob")


def read_record(path):
    raw = io.read(path, 2048)
    row = io.json_object(raw)
    require(raw == canonical(row), "network_record")
    return row


class Transfer:
    def __init__(self, root, check, *, cap=EXEC["payload_bytes"], opener=request, clock=time.time, sleep=time.sleep):
        require(0 < cap <= EXEC["payload_bytes"], "transfer_cap")
        self.journal = io.local(root / "network")
        self.check, self.opener, self.clock, self.sleep = check, opener, clock, sleep
        self.cap, self.bytes, self.lost, self.count, self.previous = cap, 0, 0, 0, 0
        self.chain, self.attempts, self.complete = key(["P98", REV]), {}, {}
        self.history = {self.chain: self.summary()}
        entries = set(self.journal.iterdir()) if self.journal.exists() else set()
        while entries:
            path = self.journal / f"{self.count:04d}.start"
            require(path in entries, "broken_transfer_order")
            entries.remove(path)
            row = read_record(path)
            require(row["index"] == self.count and row["previous"] == self.chain and row["prior"] == self.bytes
                    and type(row["reserved"]) is int and row["reserved"] > 0
                    and self.bytes + row["reserved"] <= self.cap, "transfer_reservation")
            stop = path.with_suffix(".exit")
            done = None
            if stop in entries:
                entries.remove(stop)
                done = read_record(stop)
            self.charge(row, done)
            self.check()

    def charge(self, row, done):
        request_id = row["object"]
        self.attempts[request_id] = self.attempts.get(request_id, 0) + 1
        require(self.attempts[request_id] <= 3, "retry_limit")
        self.count += 1
        if done is None:
            self.bytes += row["reserved"]
            self.chain = key([row, "interrupted"])
            self.previous = self.clock()
            self.lost += 1
        else:
            require(done["reservation"] == key(row) and type(done["bytes"]) is int
                    and 0 <= done["bytes"] <= row["reserved"] and math.isfinite(done["last"])
                    and re.fullmatch("[0-9a-f]{64}", done["payload"]), "invalid_debit")
            require(self.complete.setdefault(request_id, done["payload"]) == done["payload"], "changed_source")
            self.bytes += done["bytes"]
            self.previous = done["last"]
            self.chain = key(done)
        self.history[self.chain] = self.summary()

    def pace(self):
        elapsed = self.clock() - self.previous
        require(elapsed >= 0, "nonmonotonic_transfer")
        if elapsed < 1:
            self.sleep(1 - elapsed)
        self.check(True)
        now = self.clock()
        require(now - self.previous >= 1, "transfer_rate")
        self.previous = now

    def get(self, url, ceiling):
        require(url.startswith(HOST + "/") and REV in url and type(ceiling) is int and ceiling > 0, "unknown_source")
        request_id = key(url)
        require(self.attempts.get(request_id, 0) < 3, "retry_limit")
        reserve = ceiling + 5 * REDIRECT + 1
        require(self.bytes + reserve <= self.cap, "transfer_ceiling")
        path = self.journal / f"{self.count:04d}.start"
        row = {"index": self.count, "object": request_id, "previous": self.chain, "prior": self.bytes, "reserved": reserve}
        io.publish(path, canonical(row))
        size = 0
        try:
            for hop in range(6):
                permitted(url)
                self.pace()
                with self.opener(url) as response:
                    redirect = response.status in {301, 302, 303, 307, 308}
                    limit = REDIRECT if redirect else ceiling
                    require(not redirect or hop < 5, "redirect_chain")
                    require(response.getheader("Content-Encoding", "identity") == "identity", "transfer_encoding")
                    length = response.getheader("Content-Length")
                    if length is not None:
                        require(length.isdecimal() and int(length) <= limit, "payload_header")
                    data = bytearray()
                    while len(data) <= limit:
                        self.check()
                        part = response.read(min(limit + 1 - len(data), 262144))
                        if not part:
                            break
                        data.extend(part)
                    require(len(data) <= limit and (length is None or int(length) == len(data)), "payload_length")
                    size += len(data)
                    if redirect:
                        location = response.getheader("Location")
                        require(location, "missing_redirect")
                        url = urljoin(url, location)
                        continue
                    link = response.getheader("Link", "")
                    require(response.status == 200 and 'rel="next"' not in link and 'rel=next' not in link,
                            "http_or_partial_tree")
                    done = {"reservation": key(row), "bytes": size, "last": self.previous, "payload": digest(data)}
                    require(self.complete.get(request_id, done["payload"]) == done["payload"], "changed_source")
                    io.publish(path.with_suffix(".exit"), canonical(done))
                    self.charge(row, done)
                    return bytes(data)
            raise ValueError("redirect_limit")
        except BaseException:
            self.charge(row, None)
            raise

    def summary(self):
        return {"attempts": self.count, "charged_bytes": self.bytes, "abandoned": self.lost, "chain": self.chain}


def local_file(root, name):
    return io.local(root / "objects" / key(safe(name)))


def acquire(root, transfer, name, expected):
    require(expected["name"] == name, "path_mismatch")
    path = local_file(root, name)
    if not path.exists():
        raw = transfer.get(resolve(name), expected["bytes"])
        verify(expected, raw)
        io.publish(path, raw)
    raw = io.read(path, expected["bytes"])
    verify(expected, raw)
    require(transfer.complete.get(key(resolve(name))) == digest(raw), "unbound_file")
    return digest(raw)


def read_tree(root, transfer, kind, accent):
    url = tree(kind, accent)
    path = io.local(root / "trees" / key(url))
    if not path.exists():
        raw = transfer.get(url, TREE_LIMIT)
        entries = DECODER.decode(raw.decode("utf-8"))
        require(type(entries) is list and 0 < len(entries) < 1000, "bad_tree")
        io.publish(path, raw)
    raw = io.read(path, TREE_LIMIT)
    require(transfer.complete.get(key(url)) == digest(raw), "unbound_tree")
    entries = DECODER.decode(raw.decode("utf-8"))
    require(type(entries) is list and 0 < len(entries) < 1000, "bad_tree")
    files = {}
    base = f"{kind}/{accent}/"
    for entry in entries:
        name = safe(entry["path"])
        require(name.startswith(base) and name not in files, "unexpected_subtree")
        if entry["type"] == "directory" and name == base + "audio":
            continue
        if name == base + "metadata.jsonl":
            files[name] = pin(entry)
        elif name.startswith(base + "audio/") and name.endswith(".wav"):
            if kind == "test":
                record = pin(entry)
                require(record["sha256"] is not None, "missing_wave_pin")
                files[name] = record
        else:
            raise ValueError("unexpected_tree_entry")
    require(base + "metadata.jsonl" in files, "missing_metadata")
    return files, digest(raw)


def transfer_stage(stage, root, budget, limit, expected=None, prior=None):
    transfer = Transfer(root, budget.check)
    if prior is not None:
        require(transfer.history.get(prior["chain"]) == prior, "changed_network_history")
    existing = transfer.count
    if stage == "index":
        queue = [(k, a) for k in KINDS for a in HELD["accents"]]
    else:
        require(stage in {"metadata", "signals"} and expected, "empty_transfer_plan")
        queue = sorted(expected)
        remaining = sum(expected[name]["bytes"] for name in queue if not local_file(root, name).exists())
        if remaining and not fits(transfer.bytes, remaining):
            return {"blocked": ["network_budget"], "network": transfer.summary(), "outstanding_bytes": remaining}, None
    pins, content = {}, {}
    for i, name in enumerate(queue):
        if budget.remaining() < 18 or limit is not None and transfer.count - existing >= limit:
            return {"paused": True, "completed": i, "total": len(queue), "network": transfer.summary()}, None
        if stage == "index":
            values, sha = read_tree(root, transfer, *name)
            require(not set(pins).intersection(values), "duplicate_path")
            pins.update(values)
            content[key(name)] = sha
        else:
            content[name] = acquire(root, transfer, name, expected[name])
        budget.check(True)
    if stage == "index":
        require(len(pins) == HELD["channels"] + 2 * len(HELD["accents"]), "channel_count")
    return {"network": transfer.summary(), "completed": len(queue), "content_sha256": key(content)}, pins or content
