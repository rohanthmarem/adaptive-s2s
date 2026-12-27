from datetime import UTC, datetime

from scripts.v6_spoken_panel import BASE, DESIGN, freeze, source

OUTPUT = BASE / "replays"
LOCK = DESIGN.with_name("spoken_runtime.json")
SEALED = DESIGN.with_name("spoken_predictions.json")


def stamp():
    return datetime.now(UTC).isoformat()


def jobs(recordings):
    result = []
    for item in recordings:
        for arm in item["arms"]:
            result.append(
                {
                    "ordinal": len(result),
                    "arm": arm,
                    "key": item["key"],
                    "audio": item["sha256"],
                }
            )
    return result


class Files:
    def __init__(self, root, task):
        self.root = root
        self.task = task
        self.folder = root / f"{task['ordinal']:04d}"
        self.log = self.folder / "trace.json"
        self.pcm = self.log.with_suffix(".wav")
        self.started = self.folder / "start.json"
        self.record = self.folder / "record.json"

    def identity(self, lock):
        return {"trial": self.task, "lock": lock}

    def start(self, lock):
        if self.folder.exists():
            raise ValueError(f"Already attempted {self.folder}")
        self.folder.mkdir(parents=True, exist_ok=False)
        freeze(self.started, self.identity(lock) | {"utc": stamp()})

    def validate_start(self, lock):
        if not self.started.is_file():
            raise ValueError("Trial missing start")
        event = source.read(self.started)
        if not isinstance(event.pop("utc", None), str) or event != self.identity(lock):
            raise ValueError("Changed task or launch parameters")

    def preserve(self, lock, reason):
        self.validate_start(lock)
        if self.record.exists() or reason != "guard_stop":
            raise ValueError("Only interrupted trials may be archived")
        archive = self.root / "interruptions"
        archive.mkdir(exist_ok=True)
        target = archive / f"{self.folder.name}_{len(list(archive.iterdir())):04d}"
        freeze(self.folder / "stop.json", {"utc": stamp(), "reason": reason})
        self.folder.rename(target)

    def receipt(self, lock):
        self.validate_start(lock)
        return self.identity(lock) | {
            "files": {
                f.name: source.file_hash(f)
                for f in [self.started, self.log, self.pcm]
                if f.is_file()
            }
        }

    def finish(self, lock, result):
        if not self.pcm.exists() or not self.log.exists():
            raise ValueError("Incomplete waveform or trace")
        freeze(self.record, self.receipt(lock) | {"result": result, "utc": stamp()})

    def fail(self, lock, reason):
        freeze(self.record, self.receipt(lock) | {"error": reason, "utc": stamp()})

    def read(self, lock):
        if not self.record.exists():
            raise ValueError(f"Interrupted trial {self.folder}")
        item = source.read(self.record)
        if ("result" in item) == ("error" in item) or not isinstance(
            item.get("utc"), str
        ):
            raise ValueError("Malformed result")
        if "result" in item and (not self.pcm.is_file() or not self.log.is_file()):
            raise ValueError("Missing waveform or trace")
        if {
            k: v for k, v in item.items() if k not in ("error", "utc", "result")
        } != self.receipt(lock):
            raise ValueError("Changed replay files")
        return item


def cursor(root, tasks, lock, *, preserve=False):
    position = 0
    for i, job in enumerate(tasks):
        files = Files(root, job)
        if not files.folder.exists():
            continue
        if position != i:
            raise ValueError("Discontinuous playback order")
        if not files.record.exists() and preserve:
            files.preserve(lock, "guard_stop")
            continue
        files.read(lock)
        position += 1
    known = {"interruptions", *(f"{i:04d}" for i in range(position))}
    if root.exists() and any(p.name not in known for p in root.iterdir()):
        raise ValueError("Extra replay files")
    return position


def seal(root, tasks, lock):
    if cursor(root, tasks, lock) != len(tasks):
        raise ValueError("Missing replays")
    attempts = {
        str(p.relative_to(root)): source.file_hash(p)
        for p in sorted((root / "interruptions").glob("*/*"))
        if p.is_file()
    }
    return {
        "lock": lock,
        "trials": [source.file_hash(Files(root, job).record) for job in tasks],
        "interruptions": attempts,
    }
