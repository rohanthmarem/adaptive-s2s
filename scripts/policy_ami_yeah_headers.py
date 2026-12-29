from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import resource
import signal
import sys
import time
import wave
from collections import Counter
from hashlib import sha256
from pathlib import Path

from scripts import policy_ami_yeah as study
from scripts import policy_ami_yeah_guard as guard
from scripts import policy_ami_yeah_run as runner
from scripts.policy_ami_yeah import floor, require


DIRECTION = {
    12191: (33802, 12191, 341, "820c94e802e62a59ba01dc3ce663155f3074ecdc026420d32e3f8181ac041faa"),
    12193: (12191, 12191, 59, "e3535aad5ed1676bdd71c522fa2c987a3e2ec37caae020b8cbe3fc0cc6113857"),
    12612: (12193, 12191, 3421, "41d918e9a9c6e42389b5e4a87ee4e416c9bce66cd5cbfd6628aa3ca773d02c3b"),
    13208: (12612, 12191, 293, "88b7ffc12082acd5936dcf1683839c8a8f5371e17e49143215d3f84cc4660719"),
}


def controllers(policy):
    listing = guard.output("/bin/ps", "-axww", "-o", "pid=,ppid=,pgid=,stat=,%cpu=,rss=,command=")
    retired = set(policy["retired"]) | {node[0] for group in policy["remote_groups"] for node in group}
    seen, remainder = {}, []
    for line in listing.splitlines():
        columns = line.split(None, 6)
        if not columns:
            continue
        require(len(columns) == 7 and all(k.isdecimal() for k in (*columns[:3], columns[5])), "process inventory")
        pid, parent, pgid = map(int, columns[:3])
        require(not retired.intersection((pid, parent, pgid)), "prior controller")
        if pid not in DIRECTION:
            require(pgid != 12191 and parent not in DIRECTION, "extra direction worker")
            remainder.append(line)
            continue
        state, cpu, rss, command = columns[3:]
        raw = command.strip().encode()
        require(pid not in seen and (parent, pgid, len(raw), sha256(raw).hexdigest()) == DIRECTION[pid],
                "changed direction controller")
        require(state[0] in "SI" and re.fullmatch(r"0(?:\.0+)?", cpu), "active direction controller")
        require(int(rss) <= 660 * 1024 if pid == 12193 else int(rss) < 100 * 1024, "remote footprint")
        seen[pid] = int(rss)
    require(not seen or seen.keys() == DIRECTION.keys(), "partial direction chain")
    other = guard.audit_host("\n".join(remainder), {"meetings_helpers": policy["meetings_helpers"],
                                                  "remote_groups": []})
    return {"helpers": other["helpers"], "remote_kib": seen}


class HeaderMonitor(guard.Guard):
    def check(self, *_):
        if self.busy:
            return
        self.busy = True
        try:
            sample = self.slot.sample()
            stats = self.slot.memory.stats
            available = (stats.free + stats.inactive) * resource.getpagesize() / 2**30
            usage = self.usage(os.getpid())
            peak = max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, usage.resident_bytes,
                       usage.physical_bytes, usage.peak_physical_bytes)
            peak += resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
            self.low = min(self.low, sample.used)
            state = self.record
            state["samples"] += 1
            state["peak_mib"] = max(state["peak_mib"], peak / 2**20)
            state["minimum_gib"] = min(state["minimum_gib"], available)
            state["growth_mib"] = max(state["growth_mib"], sample.used - self.low)
            state["swapouts"] = stats.remaining[3] - self.initial
            state["pressure"] = sample.pressure
            require(sample.pressure == 1, "pressure")
            require(available >= (7 if self.active else 8), "headroom")
            require(state["peak_mib"] < self.cap, "memory")
            require(state["growth_mib"] == 0 and state["swapouts"] == 0, "swap activity")
            require(self.end - time.time() > 3, "deadline")
            if time.monotonic() >= self.next_scan:
                current = controllers(self.policy)
                history = state.setdefault("host_states", [])
                if not history or history[-1] != current:
                    history.append(current)
                state["scans"] += 1
                self.next_scan = time.monotonic() + 1
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        except Exception as exc:
            raise SystemExit(type(exc).__name__) from exc
        finally:
            self.busy = False


def header(fp, samples, extent):
    with wave.open(fp, "rb") as stream:
        if stream.getframerate() != 16_000:
            return "wrong_rate"
        if stream.getnchannels() != 1:
            return "not_mono"
        if stream.getsampwidth() != 2 or stream.getcomptype() != "NONE":
            return "not_pcm16"
        if stream.getnframes() != samples:
            return "sample_count"
        if fp.tell() + 2 * samples > extent:
            return "short_file"
    return "header_ok"


def classify(path, samples):
    if path.is_symlink():
        return "link"
    if not path.is_file():
        return "absent"
    try:
        with path.open("rb", buffering=0) as fp:
            return header(fp, samples, path.stat().st_size)
    except (EOFError, OSError, wave.Error, ValueError):
        return "unreadable"


def inventory():
    plan = json.loads(study.PLAN.read_bytes())
    receipt = json.loads(study.PLAN.with_name("join.host3.json").read_bytes())["result"]
    require(receipt["protocol_sha256"] == floor.digest(study.PLAN), "changed census protocol")
    manifest = floor.SCENES / "manifest.json"
    require(floor.digest(manifest) == plan["sources"]["scenario_manifest"]
            and floor.digest(floor.INVENTORY) == plan["sources"]["inventory"], "wrong metadata")
    groups = json.loads(floor.INVENTORY.read_bytes())["teams"]
    mapping = {team: p for p in floor.PARTS for team in groups[p]}
    require(len(mapping) == sum(map(len, groups.values())) == 30, "overlapping team assignments")
    rows = [r for r in json.loads(manifest.read_bytes()) if r["split"] in ("train", "validation")]
    required = {p: receipt["parts"][p]["counts"]["meetings"] for p in floor.PARTS}
    require(len({r["meeting"] for r in rows}) == len(rows) == 118, "wrong source coverage")
    require(Counter(mapping[r["team"]] for r in rows) == required, "changed split")
    study.disjoint([r | {"part": mapping[r["team"]]} for r in rows])
    root = floor.SCENES / "audio_samples"
    require(root.resolve() == root, "unexpected source location")
    report = {}
    membership = sha256()
    for part in floor.PARTS:
        counts, statuses, speakers = Counter(), {}, set()
        for row in sorted(rows, key=lambda r: r["meeting"]):
            team, meeting = row["team"], row["meeting"]
            if mapping[team] != part:
                continue
            require(re.fullmatch("[A-Za-z0-9_-]+", meeting), "unexpected recording key")
            status = classify(root / f"{meeting}.Mix-Headset.wav", row["samples"])
            counts[status] += 1
            statuses.setdefault(team, []).append(status == "header_ok")
            if status == "header_ok":
                speakers.update(row["speakers"].values())
            membership.update(floor.line([part, meeting, row["samples"], status]).encode())
        report[part] = {
            "required": required[part], "header_status": counts,
            "teams_any": sum(any(values) for values in statuses.values()),
            "teams_complete": sum(all(values) for values in statuses.values()),
            "speakers_listed_in_header_ok_meetings": len(speakers),
        }
    return {"parts": report, "status_sha256": membership.hexdigest()}


def run(audit, permit, start, end):
    require(sys.flags.no_site and sys.platform == "darwin" and Path.cwd() == floor.ROOT, "Mac stdlib only")
    require(start <= time.time() < end - 10 and end - start <= 90, "outside header window")
    require(permit == "c63b305c46d0c67feb49564e9be5ccc4d4e7063a", "helper registration")
    raw = runner.PERMIT.read_bytes()
    policy = json.loads(raw)
    revision = policy["revision"]
    require(re.fullmatch("host[0-9]+", revision), "admission revision")
    record = {"stage": "headers", "cap_mib": 100, "launch_gib": 8, "active_gib": 7, "started": guard.now(), "from": start, "until": end,
              "ok": False, "audit": audit, "permit": permit, "revision": revision,
              "freeze": "c63b305c46d0c67feb49564e9be5ccc4d4e7063a"}
    path = study.OUT / f"headers.{revision}.json"
    with (study.OUT / "study.lock").open("a") as lock, path.open("x") as receipt:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            monitor = HeaderMonitor(100, end, record, policy)
            monitor.ready()
            signal.signal(signal.SIGALRM, monitor.check)
            signal.setitimer(signal.ITIMER_REAL, 0.08, 0.08)
            record["admission_sha256"] = runner.committed(permit, [runner.PERMIT])[str(runner.PERMIT)]
            require(sha256(raw).hexdigest() == record["admission_sha256"], "changed admission")
            record["header_source"] = runner.committed(audit, ["scripts/policy_ami_yeah_headers.py"])
            record["sources"] = runner.sources(record["freeze"])
            passed = runner.previous("bc1494015ca3d9278c535aec41603c0abf37f698", "checks", record)
            require(passed["result"]["passed"] == 44, "missing checks")
            result = inventory()
            require(not {"numpy", "torch", "onnxruntime", "transformers"} & sys.modules.keys(), "unexpected dependency")
            monitor.next_scan = 0
            monitor.check()
            signal.setitimer(signal.ITIMER_REAL, 0)
            record.update(result=result, ok=True)
        except BaseException as exc:
            record["error"] = type(exc).__name__
            if isinstance(exc, (ValueError, SystemExit)):
                record["stop"] = str(exc)[:120]
            raise
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            record["finished"] = guard.now()
            receipt.write(floor.line(record))
            print(floor.line({k: v for k, v in record.items() if k != "sources"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--permit", required=True)
    parser.add_argument("--audit", required=True)
    parser.add_argument("--start", type=guard.utc, required=True)
    parser.add_argument("--end", type=guard.utc, required=True)
    run(**vars(parser.parse_args()))
