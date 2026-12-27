import argparse
import hashlib
import io
import json
import re
import unicodedata
import wave
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path

ROOT = Path("experiments/policy/confidence")
LOCAL = Path("out/policy/confidence")
SOURCE = Path("experiments/policy/spoken")
DATA = SOURCE / "data"
DESIGN = ROOT / "design.json"
EXPOSURES = ROOT / "disclosures.json"
PANEL = ROOT / "panel.json"
PCM = LOCAL / "pcm"
SPLITS = ("dev", "test")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(text):
    return sha(text.encode("utf-8"))


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(path, expected):
    if fingerprint(path) != expected:
        raise ValueError(f"Changed fingerprint for {path}")


def packed(item):
    return json.dumps(item, sort_keys=True, allow_nan=False, separators=(",", ":"))


def persist(path, payload):
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"Inconsistent frozen file {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as output:
        output.write(payload)


def freeze(path, item):
    persist(path, (packed(item) + "\n").encode("utf-8"))


def tokens(text):
    clean = unicodedata.normalize("NFKC", text).casefold()
    return re.findall(r"\w+", clean)


def normalize(text):
    return " ".join(t for t in tokens(text) if t not in ("a", "an", "the"))


def sources():
    design = read(DESIGN)
    checked(EXPOSURES, design["exclusions_sha256"])
    checked(Path(design["inputs"]["anchor_source"]), design["inputs"]["anchor_sha256"])
    disclosures = read(EXPOSURES)
    for name, expected in disclosures["files"].items():
        checked(Path(name), expected)
    protocol = read(SOURCE / "protocol.json")
    return design, disclosures, protocol


def prior_rows(ledger):
    ids = set()
    for group in ledger["screening"]:
        rows = [group[split] for split in SPLITS]
        if any(sorted(set(part)) != part for part in rows) or digest(packed(rows)) != group["row_hash"]:
            raise ValueError("Exposure list changed")
        for part in rows:
            ids.update(part)
    if (
        len(ids) != ledger["union"]
        or len(ids) < 212
        or not ids <= set(range(553))
        or digest(packed(sorted(ids))) != ledger["ordered_union_sha256"]
    ):
        raise ValueError("Exposure inventory changed")
    return ids


def exclusions(ledger, protocol):
    ids = prior_rows(ledger)
    named = {int(k) for k in protocol["selection"]["exclude"]}
    named.update(int(k) for k in protocol["selection"]["aliases"])
    for path in (SOURCE / "panel.json", Path("experiments/encoder_v6/spoken_panel.json")):
        named.update(row["row"] for row in read(path)["questions"])
    return ids | named


def similar(first, second):
    if first == second:
        return True
    if 2 * min(len(first), len(second)) < 0.96 * (len(first) + len(second)):
        return False
    match = SequenceMatcher(None, first, second, autojunk=False)
    return (
        match.quick_ratio() >= 0.96
        and match.ratio() >= 0.96
        and SequenceMatcher(None, second, first, autojunk=False).ratio() >= 0.96
    )


def duplicates(prompts):
    normalized = [normalize(q) for q in prompts]
    matches = Counter()
    indices = set()
    for i, j in combinations(range(len(prompts)), 2):
        a, b = normalized[i], normalized[j]
        if similar(a, b):
            matches["normalized" if a == b else "near"] += 1
            indices.update((i, j))
    return indices, dict(matches)


def parquet_path(region):
    return DATA / f"{region}-00000-of-00001.parquet"


def questions(parquet):
    with parquet as table:
        return table.read(columns=["prompt"], use_threads=False).column(0).to_pylist()


def prompts_only(regions):
    import pyarrow.parquet as pq

    prompts = None
    for region in regions:
        current = questions(pq.ParquetFile(parquet_path(region), pre_buffer=False))
        if len(current) != 553 or (prompts is not None and current != prompts):
            raise ValueError("Unpaired regional questions")
        prompts = current
    return prompts


def pool(prompts, index, blocked, regions):
    mapping, readers, test_readers, aliases = index
    duplicate, matches = duplicates(prompts)
    counts = Counter()
    available = defaultdict(list)
    for i, text in enumerate(prompts):
        split, qid = mapping[text]
        speakers = [readers.get((split, qid, region), []) for region in regions]
        if i in blocked:
            reason = "exposed"
        elif i in duplicate or not normalize(text):
            reason = "duplicate_or_empty"
        elif any(len(s) != 1 or not s[0][1] for s in speakers):
            reason = "reader_missing_or_repeated"
        elif split == "dev" and any(s[0] in test_readers for s in speakers):
            reason = "test_reader"
        else:
            reason = "eligible"
            available[split].append({
                "row": i,
                "question": digest(text),
                "readers": {r: aliases[v[0]] for r, v in zip(regions, speakers, strict=True)},
            })
        counts[split + "/" + reason] += 1
    return available, {
        "counts": dict(counts),
        "duplicate_pairs": matches,
        "duplicate_rows": len(duplicate),
        "previous_exposures": len(blocked),
    }


def rank(salt, purpose, key):
    return digest(salt + purpose + "/" + key)


def choose(available, rules):
    salt, regions = rules["salt"], rules["regions"]
    result = []
    for split in SPLITS:
        selected = sorted(
            available[split], key=lambda q: rank(salt, split, q["question"])
        )[:rules[split]]
        if len(selected) != rules[split] or len(selected) % len(regions):
            raise ValueError(f"Insufficient or unbalanced {split} cohort")
        allocated = defaultdict(list)
        for i, question in enumerate(selected):
            block, position = divmod(i, len(regions))
            order = sorted(regions, key=lambda r: rank(salt, f"region/{split}/{block}", r))
            allocated[order[position]].append(question)
        for region in regions:
            rows = sorted(allocated[region], key=lambda q: rank(salt, "cross", q["question"]))
            for i, row in enumerate(rows):
                cross = split == "test" and i < rules["test_cross_region_questions"] // len(regions)
                for actual in (regions if cross else [region]):
                    result.append({
                        "split": split,
                        "row": row["row"],
                        "question": row["question"],
                        "key": rank(salt, "clip/" + actual, row["question"]),
                        "reader": row["readers"][actual],
                        "region": actual,
                        "primary": actual == region,
                    })
    return sorted(result, key=lambda r: (r["split"], rank(salt, "play", r["key"])))


def validate(rows, rules, blocked):
    regions = rules["regions"]
    groups = defaultdict(list)
    if len({r["key"] for r in rows}) != len(rows):
        raise ValueError("Repeated capture ID")
    for r in rows:
        if r["row"] in blocked or r["split"] not in SPLITS or r["region"] not in regions:
            raise ValueError("Out-of-scope recording")
        if r["key"] != rank(rules["salt"], "clip/" + r["region"], r["question"]):
            raise ValueError("Unstable assignment")
        groups[r["question"]].append(r)
    if len({r["row"] for r in rows}) != len(groups):
        raise ValueError("Conflicting question IDs")
    for group in groups.values():
        if sum(r["primary"] for r in group) != 1 or len({(r["row"], r["split"]) for r in group}) != 1:
            raise ValueError("Question or split leakage")
        if len(group) > 1 and (
            group[0]["split"] != "test" or sorted(r["region"] for r in group) != sorted(regions)
        ):
            raise ValueError("Incorrect matched subset")
    dev, test = ({r["reader"] for r in rows if r["split"] == split} for split in SPLITS)
    if dev & test:
        raise ValueError("Shared calibration and test reader ID")
    for split in SPLITS:
        primary = [r for r in rows if r["primary"] and r["split"] == split]
        if len(primary) != rules[split] or len(set(Counter(r["region"] for r in primary).values())) != 1:
            raise ValueError("Unequal primary counts")
        if set(r["region"] for r in primary) != set(regions):
            raise ValueError("Missing region")
    cross = [r for r in rows if r["primary"] and len(groups[r["question"]]) > 1]
    if len(cross) != rules["test_cross_region_questions"] or any(
        sum(r["region"] == region for r in cross) * len(regions) != len(cross) for region in regions
    ):
        raise ValueError("Incorrect cross-region allocation")


def audio_info(blob):
    with wave.open(io.BytesIO(blob), "rb") as wav:
        size, frames, rate = wav.getsampwidth(), wav.getnframes(), wav.getframerate()
        if wav.getnchannels() != 1 or size != 2 or rate <= 0 or frames < 1:
            raise ValueError("Expected nonempty mono PCM16")
        pcm = wav.readframes(frames)
    if len(pcm) != frames * size or not pcm.strip(b"\0"):
        raise ValueError("Truncated or silent input")
    return {"wav": sha(blob), "pcm": sha(pcm), "rate": rate, "frames": frames}


def payloads(region, wanted):
    import pyarrow.parquet as pq

    with pq.ParquetFile(parquet_path(region), pre_buffer=False) as table:
        n = 0
        for block in table.iter_batches(batch_size=1, columns=["audio.bytes"], use_threads=False):
            for sample in block.column(0):
                if n in wanted:
                    yield n, sample["bytes"].as_py()
                n += 1
    if n != 553:
        raise ValueError("Truncated public audio column")


def prior_audio():
    runtime = read(Path(read(DESIGN)["inputs"]["anchor_source"]))
    original = SOURCE / "sources.json"
    checked(original, runtime["files"][str(original)])
    pcm = set(read(original)["pcm16"].values())
    replay = read(Path("experiments/encoder_v6/spoken_panel.json"))
    return pcm, {r["sha256"] for r in replay["recordings"]}


def bind_pcm(rows, regions, save, *, excluded=(frozenset(), frozenset())):
    old_pcm, old_wav = excluded
    seen = set()
    for region in regions:
        by_row = {r["row"]: r for r in rows if r["region"] == region}
        for i, blob in payloads(region, by_row):
            record = by_row.pop(i)
            info = audio_info(blob)
            if info["pcm"] in old_pcm or info["wav"] in old_wav:
                raise ValueError("Prior recording detected")
            if info["pcm"] in seen:
                raise ValueError("Duplicate selected PCM")
            seen.add(info["pcm"])
            path = PCM / (record["key"] + ".wav")
            if save:
                persist(path, blob)
            checked(path, info["wav"])
            record.update(info)
        if by_row:
            raise ValueError("Missing aligned audio")
    if len(seen) != len(rows):
        raise ValueError("Missing or repeated clip")


def composition(rows, prompts):
    result = {}
    for split in SPLITS:
        selected = [r for r in rows if r["split"] == split and r["primary"]]
        families = Counter()
        for r in selected:
            first = tokens(prompts[r["row"]])[0]
            families[first if first in ("how", "who", "what", "where", "when", "which") else "other"] += 1
        result[split] = {
            "questions": len(selected),
            "prompt_families": dict(families),
            "primary_regions": dict(Counter(r["region"] for r in selected)),
            "primary_readers": len({r["reader"] for r in selected}),
        }
    return result


def prepare(save):
    from scripts.policy_spoken_data import source_index

    design, ledger, protocol = sources()
    rules = design["selection"]
    blocked = exclusions(ledger, protocol)
    for filename, item in protocol["files"].items():
        checked(DATA / filename, item["sha256"])
    prompts = prompts_only(rules["regions"])
    available, stats = pool(prompts, source_index(DATA), blocked, rules["regions"])
    print("screen", stats, flush=True)
    rows = choose(available, rules)
    validate(rows, rules, blocked)
    bind_pcm(rows, rules["regions"], save, excluded=prior_audio())
    return {
        "design": fingerprint(DESIGN),
        "selection_script": fingerprint(Path(__file__)),
        "screen": stats,
        "composition": composition(rows, prompts),
        "clips": rows,
    }


def manifest():
    design, ledger, spec = sources()
    data = read(PANEL)
    checked(DESIGN, data["design"])
    checked(Path(__file__), data["selection_script"])
    rows = data["clips"]
    validate(rows, design["selection"], exclusions(ledger, spec))
    if len({r["pcm"] for r in rows}) != len(rows):
        raise ValueError("Duplicated input audio")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["select", "verify"])
    action = parser.parse_args().action
    panel = prepare(action == "select")
    if action == "select":
        freeze(PANEL, panel)
    if panel != read(PANEL):
        raise ValueError("Selection drift")
    clips = manifest()
    print("recordings", len(clips), "primary", sum(r["primary"] for r in clips), fingerprint(PANEL))
