import re
from collections import Counter, defaultdict
from pathlib import PurePosixPath

from scripts.reasoning_readback_lock import archive, decode, require

FIELDS = set("""
spkr spkid speaker speakerid speaker_id spk subject id name gender sex age
session sessionid sess block blockindex index subindex sub_index subblock
cond condition mode type style speech_type speechstyle utterance utt utterances
trans transcription transcript target actual word words sentence sentences
code grid audio wav file filename path stem error wrong correct recording
data meta metadata records recordings items list trials files channels entries
start end time onset offset duration silence mic order take
""".split())
CATEGORIES = {"l", "p", "r", "lombard", "plain", "normal", "reference"}
FORMAT = re.compile(r"^s\d+_([lpr])_([a-z]{4}[0-9z][a-z])$", re.I)
GRID = re.compile(r"[blps][bgrw][abiw][a-vxyz][0-9z][anps]", re.I)
KNOWN_SUFFIX = {".json", ".align", ".lab", ".txt", ".csv", ".textgrid", ".xml", ".ali", ".mlf"}
SILENCE = {"sil", "sp", "silence", "pau", "<sil>", "!sil", "spn"}
WORDS = set("bin lay place set blue green red white at by in with again now please soon".split())
NUMBERS = set("zero one two three four five six seven eight nine".split())


def label(key):
    key = key.casefold().strip()
    if key in FIELDS:
        return key
    if key.isdecimal():
        return "<index>"
    if re.fullmatch(r"s\d+", key):
        return "<speaker>"
    if key in CATEGORIES:
        return "<condition>"
    if FORMAT.fullmatch(PurePosixPath(key).stem):
        return "<recording>"
    if GRID.fullmatch(key):
        return "<code>"
    return "<other>"


def value_type(value):
    if not isinstance(value, str):
        return type(value).__name__
    text = value.strip().casefold()
    if not text:
        return "empty"
    if text.isdecimal():
        return "digits"
    if re.fullmatch(r"s\d+", text):
        return "speaker"
    if GRID.fullmatch(text):
        return "code_z" if text[4] == "z" else "code_0" if text[4] == "0" else "code_digit"
    if FORMAT.fullmatch(PurePosixPath(text).stem):
        return "recording"
    if len(text.split()) == 6:
        return "six_words"
    return "text"


def inspect_json(value, paths, trail=()):
    require(len(trail) <= 12 and len(paths) <= 256, "json_complexity")
    record = paths["/".join(trail) or "$"]
    if isinstance(value, dict):
        record["mapping"] += 1
        record["keys_total"] += len(value)
        for key, child in value.items():
            inspect_json(child, paths, (*trail, label(key)))
    elif isinstance(value, list):
        record["array"] += 1
        record["items_total"] += len(value)
        for child in value:
            inspect_json(child, paths, (*trail, "[]"))
    elif trail and trail[-1] in {"cond", "condition", "mode", "style", "speech_type"}:
        text = str(value).strip().casefold()
        record[text if text in CATEGORIES else "unrecognized"] += 1
    else:
        record[value_type(value)] += 1


def token_type(word):
    word = word.casefold().strip('"')
    if word in SILENCE:
        return "silence"
    if word in WORDS:
        return "grid_word"
    if word in NUMBERS:
        return "digit_word"
    if re.fullmatch(r"[a-z]", word):
        return "letter"
    if re.fullmatch(r"[0-9]", word):
        return "digit"
    return "other"


def inspect_alignment(raw, report):
    try:
        lines = [line.split() for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
    except UnicodeDecodeError:
        report["files"]["non_utf8"] += 1
        return
    report["lines_per_file"][str(min(100, len(lines)))] += 1
    for row in lines:
        report["columns"][str(min(20, len(row)))] += 1
        if len(row) < 3:
            continue
        report["tokens"][token_type(row[-1])] += 1
        if all(x.isdecimal() for x in row[:2]):
            report["end_digits"][str(min(12, len(row[1])))] += 1
            report["integer_start_end"]["yes"] += 1
        elif all(re.fullmatch(r"[0-9]*\.[0-9]+", x) for x in row[:2]):
            report["integer_start_end"]["decimal_pair"] += 1
        else:
            report["integer_start_end"]["other"] += 1


def inspect_names(table):
    result = defaultdict(Counter)
    for path in table:
        suffix = path.suffix.casefold()
        result["suffixes"][suffix if suffix in KNOWN_SUFFIX else "<other>"] += 1
        result["depth"][str(min(20, len(path.parts)))] += 1
        stem = path.stem.casefold()
        match = FORMAT.fullmatch(stem)
        if match:
            result["format"][match[1]] += 1
            result["code"][value_type(match[2])] += 1
        elif "_wrong" in stem:
            result["format"]["wrong"] += 1
        elif re.fullmatch(r"s\d+", stem):
            result["format"]["speaker"] += 1
        else:
            result["format"]["other"] += 1
    return dict(result)


def evaluate(plan, history):
    require(not history, "unexpected_predecessor")
    release = {}
    names = {}
    paths = defaultdict(Counter)
    alignment = defaultdict(Counter)
    with archive(plan, "json") as (stamp, zipped, table):
        release["json"] = stamp
        names["json"] = inspect_names(table)
        for path, item in table.items():
            if path.suffix.casefold() == ".json":
                inspect_json(decode(zipped.read(item)), paths)
    with archive(plan, "alignment") as (stamp, zipped, table):
        release["alignment"] = stamp
        names["alignment"] = inspect_names(table)
        for path, item in table.items():
            if path.suffix.casefold() in KNOWN_SUFFIX:
                inspect_alignment(zipped.read(item), alignment)
    return {"pass": bool(paths and alignment), "archives": release, "names": names,
            "schema": dict(paths), "alignment": dict(alignment), "audio_accessed": False}
