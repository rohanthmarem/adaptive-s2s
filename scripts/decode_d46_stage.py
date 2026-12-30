from __future__ import annotations

import hashlib
import json
import os
import sys
from time import perf_counter_ns

from scripts import decode_d45_stage as stock
from scripts.decode_d45_stage import decode as decode_complete
from scripts.reasoning_audio_repair import slim_weights as slim
from scripts.reasoning_audio_repair import weight_header as header
from scripts.reasoning_audio_repair.common import check_id, encoded, require, sha
from scripts.reasoning_audio_repair.slim_weights import reference as cpu_reference
from scripts.v6_cache import digest


def restore(fd, inventory, digests):
    header.validate(inventory)
    require(header.read_header(fd) == inventory, "inventory_changed")
    length = inventory["header_bytes_read"]
    prefix = os.pread(fd, length, 0)
    require(len(prefix) == length and sha(prefix) == inventory["header_sha256"], "prefix_changed")
    rows = header.descriptors(prefix[8:], inventory["payload"]["bytes"])
    specs = json.loads(prefix[8:], object_pairs_hook=header.unique)
    require(type(digests) is list and len(digests) == inventory["text"]["tensors"], "digest_count")
    retained = []
    for lo, hi, name, dtype in rows:
        if name.startswith(header.OMITTED):
            continue
        target = "F32" if name.endswith("A_log") else "F16"
        size = (hi - lo) // header.SIZES[dtype] * header.SIZES[target]
        retained.append(slim.Weight(name, tuple(specs[name]["shape"]), dtype, target, size,
                                    check_id(digests[len(retained)])))
    require(len(retained) == len(digests) and sum(w.size for w in retained) == inventory["postcast_payload_bytes"],
            "weight_totals")
    return retained


class Snapshot:
    def __init__(self, weights, root, arm, digests, report):
        (self.name, self.expected), = weights.items()
        require((arm == "reference" and digests is None) or (arm == "sealed" and type(digests) is list),
                "digest_route")
        self.root = check_id(root)
        self.digests = digests
        self.report = report
        self.stamp = None
        self.used = False

    def fingerprint(self, path, algorithm="sha256"):
        if path.name != self.name:
            return digest(path, algorithm)
        require(self.stamp is None and algorithm == "sha256", "snapshot_scope")
        start = perf_counter_ns()
        with path.open("rb") as stream:
            before = slim.stamp(os.fstat(stream.fileno()))
            actual = hashlib.file_digest(stream, algorithm).hexdigest()
            require(before == slim.stamp(os.fstat(stream.fileno())) == slim.stamp(os.stat(path))
                    and actual == self.expected, "snapshot_changed")
        self.stamp = before
        self.report.update(checkpoint_bytes=before[2], checkpoint_hash_ns=perf_counter_ns() - start)
        return actual

    def reference(self, fd, inventory, expected):
        require(not self.used and self.stamp == slim.stamp(os.fstat(fd)) and expected == self.expected,
                "unverified_descriptor")
        self.used = True
        if self.digests is None:
            weights = cpu_reference(fd, inventory, expected)
        else:
            weights = restore(fd, inventory, self.digests)
        require(slim.identity(weights) == self.root and slim.stamp(os.fstat(fd)) == self.stamp, "reference_pin")
        table = [w.digest for w in weights]
        raw = encoded(table)
        self.report.update(
            digests=table, digest_table_bytes=len(raw), digest_table_sha256=sha(raw),
            cpu_reference_payload_bytes=inventory["payload"]["bytes"] if self.digests is None else 0,
            cpu_reference_postcast_bytes=inventory["postcast_payload_bytes"] if self.digests is None else 0,
        )
        return weights


def decode(job, report):
    from scripts import decode_d42, v6_prosem
    from scripts.reasoning_audio_repair.slim_pilot import bind

    require(job["mode"] == "complete" and v6_prosem.digest is digest and slim.reference is cpu_reference,
            "unexpected_loader")
    pin = json.loads(decode_d42.PLAN.read_bytes())["reference_pin"]
    audit = Snapshot(slim.PLAN["decoder"]["weights"], pin, job["arm"], job["digests"], report)
    with bind(v6_prosem, "digest", audit.fingerprint), bind(slim, "reference", audit.reference):
        answer = decode_complete(job, report)
    require(audit.used and report["loader"]["comparison"]["reference_pin"] == pin, "missing_audit")
    return answer


if __name__ == "__main__":
    from scripts.reasoning_audio_repair.slim_pilot import bind

    with bind(stock, "decode", decode):
        result = stock.main()
    sys.exit(result)
