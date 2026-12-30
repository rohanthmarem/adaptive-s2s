from __future__ import annotations

from . import digest, pin, read, require, save


def anchor(block, plan, assignment):
    return pin(dict(block=block, plan=plan, assignment=assignment))


class Journal:
    def __init__(self, root, block, plan, assignment):
        self.root = root
        self.head = anchor(block, plan, assignment)
        self.index = 0
        self.pending = None

    def _write(self, phase, data):
        event = dict(index=self.index, previous=self.head, phase=phase, data=data)
        self.head = save(self.root / f"event-{self.index:02}.json", event)
        self.index += 1

    def start(self, slot, arm):
        require(self.pending is None, "unfinished turn")
        self.pending = dict(slot=slot, arm=arm)
        self._write("start", self.pending)

    def finish(self, row):
        require(self.pending == dict(slot=row["slot"], arm=row["arm"]), "wrong arm")
        self._write("finish", row)
        self.pending = None


def recover(root, block, plan, assignment, order):
    files = sorted(root.glob("event-*.json"))
    require(len(files) <= 2 * len(order), "extra turn")
    head = anchor(block, plan, assignment)
    rows = []
    for i, path in enumerate(files):
        require(path.name == f"event-{i:02}.json" and path.resolve() == root.resolve() / path.name, "journal gap")
        event = read(path)
        require(set(event) == {"index", "previous", "phase", "data"} and event["index"] == i and
                event["previous"] == head and event["phase"] == ("finish" if i % 2 else "start"),
                "journal chain")
        slot, arm = order[i // 2]
        data = event["data"]
        require((data["slot"], data["arm"]) == (slot, arm), "schedule")
        if i % 2:
            rows.append(data)
        head = digest(path)
    return dict(rows=rows, pending=len(files) % 2, head=head)
