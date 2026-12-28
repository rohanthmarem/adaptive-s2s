import argparse
import os
import sys
from datetime import UTC, datetime

from scripts.policy_focus import (
    CALLS, DYNAMIC, FIT, GUARD, LABELS, RECEIPT, ROOT, WEIGHTS, check, choose, development,
    marker, registration, schedule, static,
)
from scripts.policy_focus_decode import learn, load_heads, prepare
from scripts.policy_ground_capture import append, validate
from scripts.policy_ground_inputs import (
    RUNTIME, canonical, committed, digest, parse, require, sha, write_once,
)

PROBE_LOG = ROOT / "parity.json"
BATCH = 24


def fitted(binding):
    raw = committed(FIT)
    fit = parse(raw)
    require(
        fit["binding"] == binding and fit["prefills"] == 240
        and fit["weights"] == sha(committed(WEIGHTS))
        and len(fit["parity"]) == 4 and fit["parity"] == parse(committed(PROBE_LOG))
        and all(p["contiguous"] == p["split"] for p in fit["parity"]),
        "Unfrozen fit or split parity failure",
    )
    return {"binding": binding, "fit": sha(raw), "runtime": fit["runtime"]}


def keys(row, arm):
    check(row)
    if arm not in DYNAMIC:
        return {"static": digest(static(row, arm))}
    return {
        k: digest([row, marker(row, k, arm == "status")])
        for k in LABELS if k != "u2" or len(row) == 5
    }


def ticket(seed, index, case, arm):
    return {"reserve": index, "ticket": digest([seed, index, case, arm])}


class Journal:
    def __init__(self, header, cases, jobs):
        self.header, self.cases, self.jobs = header, cases, jobs
        self.seed = digest(header)
        self.visited = {}
        self.failed = set()
        self.rows = []
        self.estimates = {}

    def record(self, i):
        case, arm = self.jobs[i]
        return ticket(self.seed, i, case, arm)

    def next(self, i):
        case, arm = self.jobs[i]
        row = self.cases[case]
        return row, arm, keys(row, arm)

    def accept(self, item):
        import math

        index = len(self.rows)
        row, arm, options = self.next(index)
        if item is None:
            self.failed.update(options.values())
            self.rows.append(None)
            return
        require(not set(options.values()) & self.failed, "Retry after interruption")
        require(
            0 < item["inputs"] <= RUNTIME["max_input_tokens"]
            and all(math.isfinite(item[k]) and item[k] >= 0 for k in ("prefix", "readout", "tokenize")),
            "Token limit or timing failure",
        )
        if arm in DYNAMIC:
            case = self.jobs[index][0]
            values = item["prediction"]
            labels = choose(values["scores"], len(row))
            require(
                labels == values["labels"]
                and item["label"] == labels["permuted" if arm == "permuted" else "state"]
                and 0 < item["cut"] < item["inputs"] and item["prefix"] > 0 and item["readout"] > 0
                and self.estimates.setdefault(case, labels) == labels,
                "Changed task prediction or missing control cost",
            )
        else:
            require(
                "label" not in item and "prediction" not in item
                and item["cut"] == item["prefix"] == item["readout"] == 0,
                "Static condition has side information",
            )
        key = options[item.get("label", "static")]
        if key in self.visited:
            earlier = self.visited[key]
            ref = self.rows[earlier]
            require(
                item.get("alias") == earlier and "answer" not in item
                and all(ref[k] == item[k] for k in ("encoded", "cut", "inputs")),
                "Alias redrawn or mismatched",
            )
        else:
            require("alias" not in item and "answer" in item, "Spurious alias")
            validate(item["answer"], self.header["runtime"]["stops"])
            self.visited[key] = index
        self.rows.append(item)

    def load(self, raw):
        require(raw.endswith(b"\n"), "Partial write")
        lines = [parse(line) for line in raw.splitlines()]
        require(lines and lines[0] == self.header, "Runtime binding changed")
        cursor = 1
        while cursor < len(lines):
            i = len(self.rows)
            require(i < len(self.jobs) and lines[cursor] == self.record(i), "Repeated or unordered request")
            cursor += 1
            item = None
            if cursor < len(lines) and "output" in lines[cursor]:
                answer = lines[cursor]
                require(answer.keys() == {"ticket", "output"} and answer["ticket"] == self.record(i)["ticket"],
                        "Receipt mismatch")
                item = answer["output"]
                cursor += 1
            self.accept(item)
        return self

    def answer(self, i):
        row = self.rows[i]
        if row is None:
            return None
        return self.rows[row.get("alias", i)]["answer"]

    def run(self, path, decoder, weights, batch=BATCH):
        if not path.exists():
            append(path, self.header)
        start = len(self.rows)
        for i in range(start, min(start + batch, len(self.jobs))):
            row, arm, options = self.next(i)
            reservation = self.record(i)
            append(path, reservation)
            item = None
            if not set(options.values()) & self.failed:
                tokens, cache, item = decoder.prepare_job(row, arm, weights)
                key = options[item.get("label", "static")]
                if key in self.visited:
                    item["alias"] = self.visited[key]
                else:
                    item["answer"] = decoder.generate(tokens[item["cut"]:], cache)
                del cache
            self.accept(item)
            append(path, {"ticket": reservation["ticket"], "output": item})
            if (i - start + 1) % 8 == 0:
                decoder.clear()


def journal(header, raw=None):
    cases = development()
    ledger = Journal(header, cases, schedule(cases))
    return ledger.load(raw) if raw is not None else ledger


def seal(ledger, raw, resources):
    from scripts.policy_focus_guard import verify

    n = ledger.header["binding"]["count"]
    require(len(ledger.rows) == len(ledger.jobs) == n, "Unsent requests remain")
    verify(resources, n, BATCH, ledger.header["binding"])
    return {
        "header": ledger.header, "ledger": sha(raw), "resources": sha(resources),
        "logical": n, "decoded": len(ledger.visited),
        "failed": ledger.rows.count(None), "aliases": n - len(ledger.visited) - ledger.rows.count(None),
    }


def worker(phase):
    pid, fd = map(int, os.environ["FOCUS_PARENT"].split(","))
    require(pid == os.getppid() and os.fstat(fd).st_ino > 0, "Missing supervisor")
    binding = registration()
    if phase == "fit":
        require(not any(p.exists() for p in (FIT, WEIGHTS, PROBE_LOG, CALLS, RECEIPT)), "Cannot refit")
        decoder = prepare()
        probes = decoder.parity()
        write_once(PROBE_LOG, probes)
        require(all(p["contiguous"] == p["split"] for p in probes), "Greedy parity failed")
        learn(decoder, binding, probes)
    else:
        header = fitted(binding)
        ledger = journal(header, CALLS.read_bytes() if CALLS.exists() else None)
        decoder = prepare()
        require(decoder.runtime == header["runtime"], "Runtime drift")
        ledger.run(CALLS, decoder, load_heads(WEIGHTS))


def reserve_count():
    if not CALLS.exists():
        return 0
    with CALLS.open("rb") as stream:
        return sum(line.startswith(b'{"reserve":') for line in stream)


def launch(phase, until, resume):
    from scripts.local_gpu import acquire_gpu
    from scripts.policy_focus_guard import Window

    require(until.tzinfo and until.utcoffset() == UTC.utcoffset(None), "Explicit UTC deadline required")
    binding = registration()
    require(not RECEIPT.exists(), "Already sealed")
    with acquire_gpu("task state readout MLX 0.8B") as lock:
        if phase == "fit":
            require(not resume and not GUARD.exists() and not FIT.exists(), "Prior fit started")
            Window(until, binding).batch(lock, phase, reserve_count, GUARD)
            return
        header = fitted(binding)
        require(resume == CALLS.exists(), "Explicit resume required")
        require(GUARD.exists(), "Missing fit safeguards")
        ledger = journal(header, CALLS.read_bytes() if CALLS.exists() else None)
        require(len(ledger.rows) == reserve_count(), "Cursor mismatch")
        window = Window(until, binding)
        while reserve_count() < binding["count"]:
            before = reserve_count()
            window.batch(lock, phase, reserve_count, GUARD)
            require(reserve_count() == min(before + BATCH, binding["count"]), "Incomplete batch")
        raw = CALLS.read_bytes()
        write_once(RECEIPT, seal(journal(header, raw), raw, GUARD.read_bytes()))


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("manifest")
    for phase in ("fit", "capture"):
        action = commands.add_parser(phase)
        action.add_argument("--until", required=True, type=datetime.fromisoformat)
        action.add_argument("--resume", action="store_true")
    internal = commands.add_parser("worker")
    internal.add_argument("phase", choices=("fit", "capture"))
    args = parser.parse_args()
    if args.action == "manifest":
        print(canonical(registration()))
    elif args.action == "worker":
        worker(args.phase)
    else:
        launch(args.action, args.until, args.resume)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(str(error))
