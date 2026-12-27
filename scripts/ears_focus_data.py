from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path("out/encoder_v6/ears")
WORK = Path("out/ears_focus")
LOCK = Path("experiments/ears/focus_plan.json")
SEAL = LOCK.with_name("focus_seal.json")
SOURCES = {
    "compare_delivery": (53294686, "d3c26f44e9cd212d7602c7a1ad617378f62a8a0be8341edc9d676119aae3d4f3"),
    "prosody": (18101520, "53f15423d4cc09b63c473695750b47ef00202fbe254d6868231497ba1a0166fd"),
}
GROUPS = {"compare_delivery": (0, 1), "prosody": (0, 1, 2, 3)}
EXPECTED = {
    "emphasis_clip": 200,
    "focus_fit": 67,
    "focus_fit_context": 67,
    "stressed_word": 66,
    "correction_slot": 67,
    "query_or_confirm": 66,
    "list_finished": 67,
}
TERMINAL = {"query_or_confirm", "list_finished"}
METADATA = (
    "task_type",
    "question",
    "options",
    "context.list.element.role",
    "context.list.element.text",
    "context.list.element.audio",
)
AUDIO = {"compare_delivery": ("audio_1.bytes", "audio_2.bytes"), "prosody": ("audio_1.bytes",)}


def encode(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            + "\n").encode()


def fingerprint(value):
    return hashlib.sha256(encode(value)).hexdigest()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def immutable(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Conflicting record at {path}")
        return
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(content)
    tmp.replace(path)


@dataclass(frozen=True)
class Prompt:
    dataset: str
    row: int
    task: str
    question: str
    options: tuple[str, ...]
    context: str = ""
    sources: tuple[str, ...] = ("audio_1",)

    @property
    def key(self):
        return self.dataset, self.row

    @property
    def count(self):
        return 2 if self.task == "emphasis_clip" else 1

    def record(self, choice):
        if type(choice) is not int or not 0 <= choice < len(self.options):
            raise ValueError("Choice outside the original option array")
        return {"set": self.dataset, "row": self.row, "choice": choice}

    @classmethod
    def from_row(cls, name, index, data):
        task = data["task_type"]
        if task not in EXPECTED or (name == "compare_delivery") != (task == "emphasis_clip"):
            raise ValueError("Wrong task in selected row groups")
        history = data["context"]
        context = [turn["text"] for turn in history if turn["role"] == "assistant" and turn["text"]]
        sources = tuple(turn["audio"] for turn in history if turn["audio"])
        if (sources not in (("audio_1",), ("audio_1", "audio_2"))
                or name == "prosody" and len(sources) != 1
                or len(context) != int(task == "focus_fit_context")):
            raise ValueError("Unexpected delivery context")
        options = tuple(data["options"])
        if not 2 <= len(options) <= 4 or not all(options):
            raise ValueError("Invalid option list")
        return cls(name, index, task, data["question"], options, " ".join(context), sources)


def source(name):
    import pyarrow.parquet as pq

    size, etag = SOURCES[name]
    path = ROOT / f"{name}.parquet"
    receipt = path.with_suffix(".receipt").read_text()
    if (path.stat().st_size != size or not re.search(rf'(?m)^x-linked-etag: "{etag}"\s*$', receipt)
            or not re.search(rf"(?m)^x-linked-size: {size}\s*$", receipt)):
        raise ValueError("Changed source receipt or length")
    return pq.ParquetFile(path, pre_buffer=False)


def projected(name, *, audio=False):
    columns = AUDIO[name] if audio else METADATA
    with source(name) as table:
        if table.num_row_groups != 4 or any(table.metadata.row_group(i).num_rows != 100 for i in GROUPS[name]):
            raise ValueError("Expected four groups of one hundred records")
        for group in GROUPS[name]:
            index = 100 * group
            for batch in table.iter_batches(batch_size=1 if audio else 100, row_groups=[group],
                                            columns=list(columns), use_threads=False):
                for data in batch.to_pylist():
                    yield index, data
                    index += 1
            if index != 100 * (group + 1):
                raise ValueError("Missing projected rows")


def prompts():
    rows = [Prompt.from_row(name, index, data) for name in GROUPS for index, data in projected(name)]
    if Counter(q.task for q in rows) != EXPECTED or len({q.key for q in rows}) != 600:
        raise ValueError("Incomplete evaluation scope")
    return rows


def inputs(rows):
    return {
        "groups": GROUPS,
        "order": fingerprint([q.key for q in rows]),
        "metadata": fingerprint([asdict(q) for q in rows]),
        "tasks": EXPECTED,
        "sources": SOURCES,
        "metadata_columns": METADATA,
        "audio_columns": AUDIO,
        "ordered_clips": sum(q.count for q in rows),
        "source_clips": sum(len(q.sources) for q in rows),
    }


def recordings(rows):
    by_key = {q.key: q for q in rows}
    for name in GROUPS:
        for index, data in projected(name, audio=True):
            query = by_key.pop((name, index))
            yield query, tuple((data[source] or {}).get("bytes") for source in query.sources)
    if by_key:
        raise ValueError("Missing audio projection")
