import json
from collections import defaultdict

from scripts import v6_prosem as ps


DESIGN = ps.RESULTS / "prosem_translation_plan.json"
PLAN = json.loads(DESIGN.read_bytes())
ROOT = ps.ROOT / "translation"


def receipt(key):
    if key not in PLAN["locks"]:
        raise ValueError("Unknown translation record")
    return ps.RESULTS / ("prosem_translation_" + key + ".json")


def sealed(key):
    path = receipt(key)
    table = ps.checked(path, ps.committed(path))
    if table["plan"] != ps.committed(DESIGN) or PLAN["parent"] != ps.committed(ps.PLAN):
        raise ValueError("Changed translation plan")
    return table


def commit_record(key, record):
    ps.write_json(receipt(key), {**record, "plan": ps.committed(DESIGN)})


def options(rows):
    phrases = defaultdict(list)
    for row in rows:
        if not row.english.strip():
            raise ValueError("Empty English reference")
        phrases[row.text].append(row.english)
    if not phrases or any(not 2 <= len(values) <= 4 for values in phrases.values()):
        raise ValueError("Expected two to four readings per phrase")
    return [tuple(sorted(phrases[row.text], key=ps.sha)) for row in rows]


def assignment(rows):
    counters = defaultdict(int)
    result = []
    for row, choices in zip(rows, options(rows), strict=True):
        key = row.text, row.english
        result.append(choices.index(row.english) + counters[key])
        counters[key] += 1
    return result


def ordered(partition, speaker, part, table):
    rows = ps.ordered(partition[part], speaker)
    metadata = ps.meta("scripts", speaker, part, table["files"])
    if metadata != [{"key": r.key(speaker), "text": r.text} for r in rows]:
        raise ValueError("Changed phrase order")
    return rows
