import argparse
import hashlib
import io
import json
import re
import unicodedata
from collections import Counter, defaultdict
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from pathlib import Path


PROTOCOL = Path(__file__).resolve().parents[1] / "experiments/reasoning/debate/protocol.json"
PIN = "15d4ed20e3489c473b6108b890dad925a91e174c59886aa4b95d9e289b5eb41d"
TASKS = ("pause", "stress")
MARK_ALIASES = str.maketrans("／＜＞", "/<>")
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U0002fa1f]")
PHONETICS = re.compile(
    r"[āáǎàēéěèīíǐìōóǒòūúǔùüǖǘǚǜ\u0250-\u02af\u3100-\u312f]|读作|读音|拼音|念作|变调",
    re.IGNORECASE,
)
PUNCTUATION = frozenset("，。？！、；：‘’“”「」『』《》…,.?!;:")
HEADINGS = (
    {"transcribedsentence", "sentence", "text", "transcript", "transcription",
     "utterance", "文本", "句子", "原文", "原句", "转写文本", "歧义句", "语句"},
    {"audioid", "audio", "id", "wav", "wavid", "filename", "audiofilename",
     "音频编号", "音频id", "音频", "编号", "文件名", "音频文件名"},
    {"semanticannotation", "semanticannotationofthesentencemeaning", "semantics",
     "annotation", "meaning", "sentencemeaning", "interpretation", "explanation",
     "语义标注", "语义", "含义", "释义", "句意", "句子含义", "句子意思", "解释"},
)


class Stop(Exception):
    pass


def protocol():
    raw = PROTOCOL.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise Stop("protocol_mismatch")
    return json.loads(raw)


def normalized(value):
    return unicodedata.normalize("NFC", value.strip()) if isinstance(value, str) else ""


def alias(value):
    folded = unicodedata.normalize("NFKC", value).casefold()
    return "".join(c for c in folded if unicodedata.category(c)[0] in "LN")


def family_key(value):
    return re.sub(r"\d+", "#", alias(value))


def columns(rows, expected):
    if any(len(row) != 3 for row in rows):
        raise Stop("column_count")
    if not rows or len(rows) not in (expected, expected + 1):
        raise Stop("row_count")
    labels = [alias(normalized(cell)) for cell in rows[0]]
    matches = [[i for i, label in enumerate(labels) if label in names] for names in HEADINGS]
    header = all(len(group) == 1 for group in matches)
    if len(rows) == expected:
        if header:
            raise Stop("row_count")
        return rows, "published_order"
    if not header:
        raise Stop("unresolved_header")
    order = [group[0] for group in matches]
    return [tuple(row[i] for i in order) for row in rows[1:]], "named_columns"


def workbook(raw, expected):
    import xlrd

    if xlrd.__version__ != "2.0.2":
        raise Stop("reader_version")
    with xlrd.open_workbook(file_contents=raw, logfile=io.StringIO()) as book:
        sheets = [sheet for sheet in book.sheets() if sheet.nrows]
        if len(sheets) != 1:
            raise Stop("sheet_count")
        sheet = sheets[0]
        if sheet.ncols != 3 or sheet.nrows > expected + 1:
            raise Stop("sheet_shape")
        rows = []
        allowed = (xlrd.XL_CELL_EMPTY, xlrd.XL_CELL_NUMBER, xlrd.XL_CELL_TEXT)
        for index in range(sheet.nrows):
            cells = sheet.row(index)
            if any(cell.ctype not in allowed for cell in cells):
                raise Stop("cell_type")
            rows.append(tuple(cell.value for cell in cells))
        return rows


def load_files(source, files):
    payloads = {}
    digests = {}
    for task in TASKS:
        spec = files[task]
        path = source / spec["name"]
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 256 * 1024:
            raise Stop("source_file")
        raw = path.read_bytes()
        if hashlib.md5(raw, usedforsecurity=False).hexdigest() != spec["md5"]:
            raise Stop("release_mismatch")
        payloads[task] = raw
        digests[task] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
    return payloads, digests


def audio_id(value, prefix, readers):
    if type(value) is float and value.is_integer():
        value = int(value)
    token = str(value) if type(value) is int else normalized(value).lower()
    match = re.fullmatch(
        rf"(?:(?:s([0-9x])_)?{prefix}_id_|id_)?([0-9]{{1,6}})(?:\.wav)?", token
    )
    if not match:
        return ()
    who, number = match.groups()
    ids = readers if who in (None, "x") else [int(who)]
    return tuple((reader, int(number)) for reader in ids)


def unmark(text, task):
    return text.replace("/", "") if task == "pause" else text.replace("<", "").replace(">", "")


def annotation(text, task):
    plain = unmark(text, task)
    if not HAN.search(plain) or any(
        not HAN.fullmatch(c) and not c.isspace() and c not in PUNCTUATION for c in plain
    ):
        return "unsupported_lexical_or_phone_content", ()
    if task == "pause":
        parts = text.split("/")
        if len(parts) == 1 or any(
            not left or not right or not HAN.fullmatch(left[-1]) or not HAN.fullmatch(right[0])
            for left, right in zip(parts, parts[1:])
        ):
            return "missing_or_invalid_mark", ()
        return "", tuple(i for i, char in enumerate(text) if char == "/")
    active = False
    start = position = 0
    support = []
    for char in text:
        if char == "<":
            if active:
                return "missing_or_invalid_mark", ()
            start = position
            active = True
        elif char == ">":
            if not active or position == start:
                return "missing_or_invalid_mark", ()
            active = False
        else:
            if active:
                if not HAN.fullmatch(char):
                    return "missing_or_invalid_mark", ()
                support.append(position)
            position += 1
    if active or not support:
        return "missing_or_invalid_mark", ()
    return "", tuple(support)


@dataclass(frozen=True)
class Reading:
    task: str
    text: str
    takes: tuple
    meaning: str

    @property
    def plain(self):
        return unmark(self.text, self.task)

    @property
    def sense(self):
        return alias(self.meaning)


def classify(group, usage):
    if len({r.task for r in group}) != 1:
        return "cross_task_alias", 0
    if len({r.plain for r in group}) != 1:
        return "variant_alias", 0
    if len(group) != 2:
        return ("singleton" if len(group) == 1 else "more_than_two"), 0
    a, b = group
    if any(not r.text or not HAN.search(r.meaning) for r in group):
        return "missing_or_invalid_text", 0
    if not a.takes or not b.takes:
        return "invalid_audio_id", 0
    if any(usage[take] > 1 for r in group for take in r.takes):
        return "reused_audio_id", 0
    if any(r.sense == alias(r.plain) or set("/<>／＜＞").intersection(r.meaning) for r in group):
        return "echo_or_marked_meaning", 0
    if any(PHONETICS.search(r.meaning) for r in group):
        return "unsupported_lexical_or_phone_content", 0
    err_a, marks_a = annotation(a.text, a.task)
    err_b, marks_b = annotation(b.text, b.task)
    if "unsupported_lexical_or_phone_content" in (err_a, err_b):
        return "unsupported_lexical_or_phone_content", 0
    if err_a or err_b:
        return "missing_or_invalid_mark", 0
    if a.sense == b.sense:
        return "same_meaning_alias", 0
    if marks_a == marks_b:
        return "same_delivery", 0
    common = {speaker for speaker, _ in a.takes} & {speaker for speaker, _ in b.takes}
    if not common:
        return "no_common_reader", 0
    return "candidates", len(common)


def different_marks(a, b, allow_aliases):
    def parse(r):
        text = r.text.translate(MARK_ALIASES) if allow_aliases else r.text
        return annotation(text, r.task)

    err_a, marks_a = parse(a)
    err_b, marks_b = parse(b)
    return not (err_a or err_b) and marks_a != marks_b


def sensitivity(readings):
    keys = {
        "raw_verbatim": lambda r: r.text,
        "without_task_marks": lambda r: r.plain,
        "fullwidth_mark_aliases": lambda r: unmark(r.text.translate(MARK_ALIASES), r.task),
        "punctuation_space_and_numeric_aliases": lambda r: family_key(r.text),
    }
    result = {}
    for label, key in keys.items():
        groups = defaultdict(list)
        for r in readings:
            groups[key(r)].append(r)
        pairs = [g for name, g in groups.items() if name and len(g) == 2]
        distinct = [(a, b) for a, b in pairs if a.sense and b.sense and a.sense != b.sense]
        result[label] = {
            "binary_groups": len(pairs),
            "distinct_meaning_strings": len(distinct),
            "distinct_meanings_without_distinct_marks": sum(
                not different_marks(a, b, label == "fullwidth_mark_aliases") for a, b in distinct
            ),
        }
    return result


def census(tables, plan):
    reader_ids = plan["release"]["reader_ids"]
    families = defaultdict(list)
    tasks = {}
    for task in TASKS:
        spec = plan["release"]["files"][task]
        rows, basis = columns(tables[task], spec["rows"])
        readings = [
            Reading(task, normalized(text), audio_id(take, spec["prefix"], reader_ids), normalized(meaning))
            for text, take, meaning in rows
        ]
        for r in readings:
            families[family_key(r.text)].append(r)
        tasks[task] = {
            "rows": len(rows),
            "column_basis": basis,
            "shared_id_rows": sum(len(r.takes) == len(reader_ids) for r in readings),
            "explicit_reader_rows": sum(len(r.takes) == 1 for r in readings),
            "invalid_id_rows": sum(not r.takes for r in readings),
            "invalid_or_absent_mark_rows": sum(bool(annotation(r.text, task)[0]) for r in readings),
            "missing_text_or_meaning_rows": sum(not r.text or not r.meaning for r in readings),
            "sensitivity": sensitivity(readings),
            "families": Counter(candidates=0),
            "documented_pair_capacity": 0,
        }
    for task in TASKS:
        usage = Counter(
            take for group in families.values() for r in group if r.task == task for take in r.takes
        )
        tasks[task]["reused_reader_take_slots"] = sum(count > 1 for count in usage.values())
        for group in families.values():
            if any(r.task == task for r in group):
                reason, capacity = classify(group, usage)
                tasks[task]["families"][reason] += 1
                tasks[task]["documented_pair_capacity"] += capacity
    counts = {task: tasks[task]["families"]["candidates"] for task in TASKS}
    gate = plan["gate"]
    meets = (
        sum(counts.values()) >= gate["minimum_families"]
        and min(counts.values()) >= gate["minimum_per_task"]
    )
    return {
        "tasks": tasks,
        "unique_alias_families": len(families),
        "cross_task_families": tasks["pause"]["families"]["cross_task_alias"],
        "candidate_families": counts,
        "total_candidates": sum(counts.values()),
        "decision": gate["if_met"] if meets else gate["if_below_either_minimum"],
        "reader_linkage": plan["pair"]["reader_linkage"],
        "pending": gate["before_any_future_experiment"],
        "automatic_release": False,
    }


def evaluate(source):
    plan = protocol()
    files = plan["release"]["files"]
    payloads, digests = load_files(source, files)
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        tables = {task: workbook(payloads[task], files[task]["rows"]) for task in TASKS}
    report = census(tables, plan)
    report["files"] = digests
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists() or args.report.is_symlink():
        raise SystemExit("report_exists")
    try:
        report = evaluate(args.source)
    except Stop as error:
        report = {"decision": "STOP", "reason": str(error)}
    except ImportError:
        report = {"decision": "STOP", "reason": "missing_xlrd"}
    except Exception:
        report = {"decision": "STOP", "reason": "source_or_format_error"}
    report.update(
        study="P56A",
        protocol_sha256=PIN,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        verified_audio_pairs=None,
        verified_distinct_senses=None,
        verified_same_phonemes=None,
        promotion=False,
    )
    raw = (json.dumps(report, sort_keys=True, indent=2) + "\n").encode()
    try:
        with args.report.open("xb") as output:
            output.write(raw)
    except OSError:
        raise SystemExit("report_write_failed") from None
    print(report["decision"], hashlib.sha256(raw).hexdigest())
    return 2 if report["decision"] == "STOP" else 0


if __name__ == "__main__":
    raise SystemExit(main())
