from __future__ import annotations

import math
import re
import sqlite3
import time
import unicodedata

from reasoning_coverage_ranges import STORE, endpoint, request, vocabulary
from reasoning_direct_groups import words
from reasoning_direct_store import file_hash, read, require, save, save_bytes, sha, timestamp

NEGATION = frozenset("no not never without except least excluding neither nor".split())
DATABASE = STORE / "simple.sqlite"
VOCAB = STORE / "vocab.txt"


def windows(text):
    tokens = list(re.finditer(r"\S+", text))
    for start in range(0, len(tokens), 64):
        chunk = tokens[start:start + 96]
        begin, end = chunk[0].start(), chunk[-1].end()
        yield begin, text[begin:end]
        if start + 96 >= len(tokens):
            break


def build(db, rows):
    db.executescript("""
        PRAGMA mmap_size=0;
        PRAGMA journal_mode=OFF;
        PRAGMA cache_size=-32768;
        PRAGMA threads=0;
        CREATE TABLE article(id INTEGER PRIMARY KEY, url TEXT NOT NULL, title TEXT NOT NULL, text TEXT NOT NULL);
        CREATE VIRTUAL TABLE passage USING fts5(title, body, article_id UNINDEXED, begin UNINDEXED, tokenize='unicode61');
        CREATE VIRTUAL TABLE frequency USING fts5vocab(passage, 'row');
    """)
    count = total = 0
    for row in rows:
        key = int(row["id"])
        title, text = row["title"], row["text"]
        db.execute("INSERT INTO article VALUES(?,?,?,?)", (key, row["url"], title, text))
        for begin, body in windows(text):
            db.execute("INSERT INTO passage VALUES(?,?,?,?)", (title, body, key, begin))
            total += 1
        count += 1
        if count % 10000 == 0:
            db.commit()
            if count % 50000 == 0:
                print("index", count, total, flush=True)
    db.commit()
    require(db.execute("SELECT count(*) FROM passage").fetchone()[0] == total, "Incomplete index")
    return {"articles": count, "windows": total, "sqlite": sqlite3.sqlite_version}


def articles(source):
    import pyarrow.parquet as pq

    for batch in pq.ParquetFile(source, pre_buffer=False).iter_batches(
        batch_size=256, columns=["id", "url", "title", "text"], use_threads=False,
    ):
        yield from batch.to_pylist()


def tokenizer():
    from tokenizers import BertWordPieceTokenizer

    return BertWordPieceTokenizer(str(VOCAB), lowercase=True)


def prepare(plan):
    spec = plan["index"]
    if (STORE / "index.json").exists():
        return verify_index()
    vocab = vocabulary(plan["reader"], VOCAB)
    require(tokenizer().token_to_id("[CLS]") == 101, "Unexpected tokenizer")
    source = STORE / "simple.parquet"
    if not source.exists():
        raw = request(endpoint(spec, spec["file"]), spec["published_bytes"])
        require(sha(raw) == spec["published_lfs_sha256"], "Changed snapshot")
        save_bytes(source, raw)
        del raw
    require(source.stat().st_size == spec["published_bytes"] and file_hash(source) == spec["published_lfs_sha256"],
            "Snapshot verification failed")
    temporary = STORE / "index.partial"
    temporary.unlink(missing_ok=True)
    start = time.perf_counter()
    db = sqlite3.connect(temporary)
    try:
        report = build(db, articles(source))
        require(report["articles"] == spec["articles"] and report["windows"] > 0, "Unexpected snapshot population")
    finally:
        db.close()
    temporary.replace(DATABASE)
    record = report | {
        "build_s": time.perf_counter() - start, "snapshot_sha256": spec["published_lfs_sha256"],
        "index_bytes": DATABASE.stat().st_size, "index_sha256": file_hash(DATABASE), "vocabulary": vocab,
        "utc": timestamp(),
    }
    save(STORE / "index.json", record)
    print("snapshot frozen", report, flush=True)
    return record


def verify_index():
    lock = read(STORE / "index.json")
    require(file_hash(DATABASE) == lock["index_sha256"] and file_hash(VOCAB) == lock["vocabulary"]["sha256"],
            "Frozen corpus or vocabulary drift")
    return lock


def rarest(db, text, n_windows):
    terms = []
    for index, term in enumerate(dict.fromkeys(words(text))):
        row = db.execute("SELECT doc FROM frequency WHERE term=?", (term,)).fetchone()
        if row and 0 < row[0] * 20 < n_windows:
            terms.append((row[0], index, term))
    return [term for _, _, term in sorted(terms)[:4]]


def lookup(db, terms):
    if len(terms) < 2:
        return []
    query = " OR ".join('"' + term.replace('"', '""') + '"' for term in terms)
    rows = db.execute("""
        SELECT article_id, begin, title, body, bm25(passage, 2, 1) AS score
        FROM passage WHERE passage MATCH ? ORDER BY score, article_id, begin LIMIT 20
    """, (query,))
    result = {}
    for i, (key, offset, title, body, score) in enumerate(rows):
        if key in result:
            continue
        url, exact = db.execute("SELECT url,substr(text,?,?) FROM article WHERE id=?",
                                (offset + 1, len(body), key)).fetchone()
        require(exact == body, "Evidence offset mismatch")
        result[key] = dict(article=key, offset=offset, title=title, body=body, url=url, rank=i + 1, score=score)
        if len(result) == 2:
            break
    return list(result.values())


def visible(tokenizer, text, passage):
    title, body = passage["title"], passage["body"]
    used = 3 + len(tokenizer.encode(text, add_special_tokens=False).ids)
    start = len(title) + 1
    encoded = tokenizer.encode(title + "\n" + body, add_special_tokens=False)
    allowance = max(0, 192 - used)
    if len(encoded.ids) > allowance:
        next_piece = encoded.offsets[allowance][0] - start
        cut = max((m.end() for m in re.finditer(r"\S+", body) if m.end() <= next_piece), default=0)
    else:
        cut = len(body)
    size = used + len(tokenizer.encode(title + "\n" + body[:cut], add_special_tokens=False).ids)
    if not cut or size > 192:
        return None
    return passage | {"body": body[:cut], "wordpieces": size, "truncated": cut < len(body)}


def probabilities_ok(text, probabilities, anchors):
    if len(anchors) < 2 or not probabilities:
        return False
    mapped = [(token, prob) for word, prob in probabilities for token in words(word)]
    if [t for t, _ in mapped] != words(text):
        return False
    return all(
        prob is not None and math.isfinite(prob) and prob >= 0.5 for token, prob in mapped if token in anchors
    )


def search(db, tokenizer, n_windows, text, probabilities):
    started = time.perf_counter()
    cpu = time.process_time()
    terms = rarest(db, text, n_windows)
    passages = lookup(db, terms)
    hits = [x for p in passages if (x := visible(tokenizer, text, p)) is not None]
    return {
        "terms": terms, "probability_ok": probabilities_ok(text, probabilities, terms[:2]),
        "retrieved": len(passages), "visible": hits,
        "cpu_ms": 1000 * (time.process_time() - cpu), "wall_ms": 1000 * (time.perf_counter() - started),
    }


def starts(tokens, phrase):
    return (i for i in range(len(tokens) - len(phrase) + 1) if tokens[i:i + len(phrase)] == phrase)


def surfaces(text):
    result = []
    for match in re.finditer(r"\S+", text):
        values = words(match[0])
        if not values:
            continue
        result.extend((value, match.start(), match.end(), j == 0, j + 1 == len(values))
                      for j, value in enumerate(values))
    return result


def matches(tokenizer, passage, references):
    body = passage["body"]
    positions = surfaces(body)
    tokens = [item[0] for item in positions]
    for answer in references:
        target = words(answer)
        if not 0 < len(target) <= 8:
            continue
        for first in starts(tokens, target):
            last = first + len(target) - 1
            if not positions[first][3] or not positions[last][4]:
                continue
            begin, end = positions[first][1], positions[last][2]
            while begin < end and not body[begin].isalnum():
                begin += 1
            while begin < end and not body[end - 1].isalnum():
                end -= 1
            span = body[begin:end]
            if words(span) == target and len(tokenizer.encode(span, add_special_tokens=False).ids) <= 12:
                yield span


def score(tokenizer, asr, result, answers):
    text = asr["text"]
    normalized = unicodedata.normalize("NFKC", text).casefold()
    question = words(text)
    anchors = set(result["terms"][:2])
    digits = set(re.findall(r"\d+", normalized))
    polarity = bool(NEGATION.intersection(question) or re.search(r"n['’]t\b", normalized))
    record = {
        "asr_failed": not question, "missing_words": not asr["words"], "anchors_missing": len(anchors) < 2,
        "visible": bool(result["visible"]), "anchored": False, "body_match": False, "match": False,
        "probability_ok": result["probability_ok"], "polarity_veto": polarity, "strict_match": False,
        "late_lookup": result["wall_ms"] > 300, "reference_absent": not any(words(a) for a in answers),
    }
    for passage in result["visible"]:
        support = passage["title"] + " " + passage["body"]
        body_words = set(words(passage["body"]))
        qualifies = len(anchors) == 2 and anchors <= set(words(support)) and bool(anchors & body_words)
        record["anchored"] |= qualifies
        same_digits = digits <= set(re.findall(r"\d+", unicodedata.normalize("NFKC", support)))
        for span in matches(tokenizer, passage, answers):
            record["body_match"] = True
            if not qualifies:
                continue
            record["match"] = True
            if (not polarity and same_digits and result["probability_ok"]
                    and not re.search(r"[<>\r\n]|https?://|www\.", span, re.I)
                    and next(starts(question, words(span)), None) is None):
                record["strict_match"] = True
    return record
