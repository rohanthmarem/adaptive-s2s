import argparse
import fcntl
import json
import math
import os
import signal
import sqlite3
import tempfile
import time
from contextlib import closing, contextmanager

from scripts import policy_confidence_ledger as ledger
from scripts import policy_confidence_panel as panel

MAX_STEP_S = 90


class Paused(SystemExit):
    pass


def expire(*_):
    raise Paused("Decoder lease exhausted")


@contextmanager
def exclusive():
    panel.LOCAL.mkdir(exist_ok=True, parents=True)
    with (panel.LOCAL / "decode.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def publish(path, payload):
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError("Inconsistent staged output")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent) as temp:
        temp.write(payload)
        temp.flush()
        os.fsync(temp.fileno())
        os.link(temp.name, path)


def status(db):
    return {
        "rows_reserved": db.execute("SELECT count(*) FROM attempts").fetchone()[0],
        "requests_reserved": db.execute("SELECT count(*) FROM attempts WHERE sent").fetchone()[0],
        "pending": db.execute("SELECT count(*) FROM attempts WHERE result IS NULL").fetchone()[0],
        "sessions": db.execute("SELECT count(*) FROM sessions").fetchone()[0],
    }


class Journal:
    def __init__(self, db, split, requests, resume):
        self.db = db
        self.split = split
        self.requests = requests
        self._deadline = None
        self.ids = [panel.digest(panel.packed(r.identity())) for r in requests]
        if not self.ids or len(set(self.ids)) != len(self.ids):
            raise ValueError("Expected unique scheduled requests")
        db.execute("PRAGMA synchronous=FULL")
        db.execute("PRAGMA fullfsync=ON")
        if not resume:
            db.executescript("""
                CREATE TABLE pins(name TEXT PRIMARY KEY, value TEXT NOT NULL);
                INSERT INTO pins VALUES ('reserved', '0');
                CREATE TABLE attempts(
                    n INTEGER PRIMARY KEY, identity TEXT UNIQUE NOT NULL, sent INTEGER NOT NULL,
                    result TEXT, digest TEXT
                );
                CREATE TABLE sessions(start REAL, deadline REAL, stop REAL);
            """)
        self.pin("schedule", self.ids, required=resume)
        self.rows = self.restore()
        if ledger.stream_path(split).exists() and len(self.rows) != len(requests):
            raise ValueError("Output exists before all reservations are complete")
        with self.db:
            self.db.execute("UPDATE sessions SET stop=min(deadline, ?) WHERE stop IS NULL", (time.time(),))

    def pin(self, name, value, *, required=False):
        packed = panel.packed(value)
        prior = self.db.execute("SELECT value FROM pins WHERE name=?", (name,)).fetchone()
        if prior is None and not required:
            with self.db:
                self.db.execute("INSERT INTO pins VALUES (?, ?)", (name, packed))
        elif prior != (packed,):
            raise ValueError("Changed checkpoint inputs")

    def reserve_probes(self):
        if self.db.execute("SELECT count(*) FROM pins WHERE name='probes'").fetchone()[0]:
            raise Paused("Previous parity probe did not seal")
        with self.db:
            self.db.execute("INSERT INTO pins VALUES ('probes', 'reserved')")

    def restore(self):
        rows = []
        records = self.db.execute("SELECT n,identity,sent,result,digest FROM attempts ORDER BY n").fetchall()
        self.pin("reserved", len(records), required=True)
        for index, (n, identity, sent, payload, digest) in enumerate(records):
            if (
                n != index or n >= len(self.ids) or identity != self.ids[n]
                or sent != bool(self.requests[n].body)
            ):
                raise ValueError("Non-prefix reservation")
            if payload is None:
                if n + 1 != len(records) or digest is not None:
                    raise ValueError("Gap in recorded results")
                break
            if panel.digest(payload) != digest:
                raise ValueError("Changed recorded result")
            rows.append(json.loads(payload))
        ledger.validate_outputs(self.requests[:len(rows)], rows)
        return rows

    def _save(self, row):
        n = len(self.rows)
        ledger.validate_outputs([self.requests[n]], [row])
        payload = panel.packed(row)
        with self.db:
            updated = self.db.execute(
                "UPDATE attempts SET result=?,digest=? WHERE n=? AND result IS NULL",
                (payload, panel.digest(payload), n),
            )
            if updated.rowcount != 1:
                raise ValueError("Missing or already completed reservation")
        self.rows.append(row)

    def recover(self):
        if status(self.db)["pending"]:
            job = self.requests[len(self.rows)]
            if job.body:
                self._save(ledger.empty_result(job, "decoder_failure"))
            else:
                self._save(ledger.empty_result(job, "asr_failure") | {"seconds": 0.0})

    def dispatch(self, ready, generate):
        for n in range(len(self.rows), len(self.requests)):
            job = self.requests[n]
            if job.body:
                ready()
            with self.db:
                self.db.execute(
                    "INSERT INTO attempts (n,identity,sent) VALUES (?,?,?)",
                    (n, self.ids[n], bool(job.body)),
                )
                self.db.execute("UPDATE pins SET value=? WHERE name='reserved'", (str(n + 1),))
                if self._deadline is not None:
                    end = min(self._deadline, time.time() + MAX_STEP_S)
                    self.db.execute("UPDATE sessions SET deadline=? WHERE stop IS NULL", (end,))
                    signal.setitimer(signal.ITIMER_REAL, max(0.001, end - time.time()))
            row = next(ledger.execute([job], generate))
            self._save(row)
            if (n + 1) % 12 == 0:
                print(self.split, n + 1, flush=True)
            if row["status"] == "decoder_failure" and n + 1 < len(self.requests):
                raise Paused("Failed request recorded, remaining requests untouched")

    def active_seconds(self):
        sessions = self.db.execute("SELECT start,deadline,stop FROM sessions").fetchall()
        if any(stop is None or not start <= stop <= deadline for start, deadline, stop in sessions):
            raise ValueError("Invalid active session clock")
        return math.fsum(stop - start for start, _, stop in sessions)

    @contextmanager
    def lease(self, slot_end, budget):
        start = time.time()
        deadline = min(slot_end - 120, start + budget - self.active_seconds())
        if not math.isfinite(deadline) or deadline - start < 2:
            expire()
        armed = min(deadline, start + MAX_STEP_S)
        with self.db:
            self.db.execute("INSERT INTO sessions VALUES (?,?,NULL)", (start, armed))
        prior = signal.signal(signal.SIGALRM, expire)
        try:
            self._deadline = deadline
            signal.setitimer(signal.ITIMER_REAL, max(0.001, armed - time.time()))
            yield deadline
        finally:
            self._deadline = None
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, prior)
            with self.db:
                self.db.execute("UPDATE sessions SET stop=min(deadline, ?) WHERE stop IS NULL", (time.time(),))

    def finish(self):
        ledger.validate_outputs(self.requests, self.rows)
        binding = ledger.files(self.split)
        self.pin("implementation", binding, required=True)
        if self.rows != self.restore():
            raise ValueError("Unstable records")
        path = ledger.stream_path(self.split)
        payload = "".join(panel.packed(r) + "\n" for r in self.rows).encode()
        publish(path, payload)
        receipt = {
            "implementation": binding, "n": len(self.rows), "sha256": panel.sha(payload),
            "active_s": self.active_seconds(), "progress": status(self.db),
            "schedule": panel.digest(panel.packed(self.ids)),
        }
        publish(ledger.RECEIPTS[self.split], (panel.packed(receipt) + "\n").encode())
        return receipt


@contextmanager
def checkpoint(split, requests, *, resume):
    path = ledger.checkpoint_path(split)
    if ledger.RECEIPTS[split].exists() or path.exists() != resume:
        raise ValueError("Sealed, missing or unexpected checkpoint")
    if not resume:
        if ledger.stream_path(split).exists():
            raise ValueError("Existing untracked output")
        path.touch(mode=0o600, exist_ok=False)
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=rw", uri=True, timeout=0)) as db:
        yield Journal(db, split, requests, resume)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=panel.SPLITS)
    path = ledger.checkpoint_path(parser.parse_args().split)
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        print(status(db))
