import re
from collections import Counter
from pathlib import PurePosixPath

from scripts.policy_sina_cohort import Take


ID = re.compile(r"([0-9]+)(?:[_-](train|test|dev|devel|val|valid|validation))?", re.IGNORECASE)


def stem(value):
    value = value.strip()
    if not value or "/" in value or "\\" in value or "\0" in value:
        raise ValueError("P75 expects an unambiguous recording key")
    return value[:-4] if value.lower().endswith(".wav") else value


def numeric(value):
    match = ID.fullmatch(stem(value))
    if not match:
        raise ValueError("P75 key has no approved numeric representation")
    return str(int(match[1]))


def split_suffix(value):
    match = ID.fullmatch(stem(value))
    if not match or not match[2]:
        return None
    return "test" if match[2].casefold() == "test" else "development"


def inventory(values):
    types = Counter()
    for value in values:
        raw = stem(value)
        match = ID.fullmatch(raw)
        if match:
            category = "number_with_split" if match[2] else "number"
        elif re.fullmatch(r"[A-Za-z]+[-_]?[0-9]+", raw):
            category = "prefixed_number"
        else:
            category = "other"
        types[category] += 1
    return dict(types)


def index_keys(values, key):
    index = {}
    for raw, data in values:
        canonical = key(raw)
        if not canonical or canonical in index:
            raise ValueError("P75 key normalization is not injective")
        index[canonical] = data
    return index


def join(metadata, members, partitions):
    tables = {
        "metadata": [(record, (record, *value)) for record, value in metadata],
        "wav": [(PurePosixPath(member).name, member) for member in members],
        "csif": partitions["csif"],
        "sicv": partitions["sicv"],
    }
    result = {"formats": {table: inventory(k for k, _ in rows) for table, rows in tables.items()}}
    attempts = {}
    for transform in (stem, numeric):
        try:
            indexes = {name: index_keys(rows, transform) for name, rows in tables.items()}
        except ValueError:
            attempts[transform.__name__] = "unsupported_or_nonunique"
            continue
        expected = indexes["metadata"].keys()
        delta = {
            name: {"missing": len(expected - table.keys()), "extra": len(table.keys() - expected)}
            for name, table in indexes.items() if name != "metadata"
        }
        attempts[transform.__name__] = delta
        if any(report["missing"] or report["extra"] for report in delta.values()):
            continue
        suffixes = {}
        for values in tables.values():
            for raw, _ in values:
                tag = split_suffix(raw)
                if tag is not None:
                    suffixes.setdefault(transform(raw), set()).add(tag)
        if any(len(tags) > 1 for tags in suffixes.values()):
            attempts[transform.__name__] = "conflicting_split_tags"
            continue
        rows = []
        for key, (record, speaker, sentence, style) in indexes["metadata"].items():
            member = indexes["wav"][key]
            rows.append(Take(
                record, member, speaker, sentence, style,
                indexes["csif"][key], indexes["sicv"][key],
            ))
        return rows, {**result, "key": transform.__name__, "attempts": attempts}
    return [], {**result, "key": None, "attempts": attempts}
