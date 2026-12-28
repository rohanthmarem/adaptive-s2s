import hashlib
import json
import re
import ssl
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import parse_qs, urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, HTTPSHandler, ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/reasoning/echo/protocol.json"
WORK = ROOT / "out/reasoning/echo"
REPO = "hlt-cuhksz/EchoMind"
REV = "921075291e5cf4d4cab4d30180d7b1a5e673168d"
COUNTS = {"human": 491, "synthesis": 1137}
ORIGIN = "https://huggingface.co"
SHA = re.compile("[a-f0-9]{64}")
OID = re.compile("[a-f0-9]{40}")
MAX_BYTES = 8 * 2**20
SCHEMA_WORDS = frozenset("""
    a b c actor actorid additional affect age alt alternative answer answers assistant attribute attributes
    audio audios augmented background baseline basic candidate candidates case category character
    characteristic characteristics class code condition content context conversation counterfactual cue
    data description detail details dialog dialogue dimension dir directory duration emotion emotional
    enhanced environment example expression feature features file filename files final folder gender
    generated generation gold ground gt human id idx index info information input instruction instructions
    label labels language length level list location metadata model name neutral non normal num number
    option options original other output pair path paths person personality pitch profile prompt prompts
    question rate reader reason reasoning record recording ref reference references replies reply response
    responses role sample scenario scene script sentence sentences session situation sound source speak
    speaker speech speed spoken statement style sub subject synthesis system tag target task text texts
    time tone topic trans transcript transcription transcripts translation truth tts type utterance
    utterances value variant version voice user wav word words written
""".split())


class Stop(Exception):
    pass


def check(condition, reason):
    if not condition:
        raise Stop(reason)


def now():
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def git_blob(raw):
    state = hashlib.sha1(f"blob {len(raw)}\0".encode(), usedforsecurity=False)
    state.update(raw)
    return state.hexdigest()


def unique_object(pairs):
    result = dict(pairs)
    check(len(result) == len(pairs), "duplicate_key")
    return result


def parse(raw):
    return json.loads(raw, object_pairs_hook=unique_object)


def save(path, content):
    raw = content if isinstance(content, bytes) else json.dumps(
        content, ensure_ascii=True, allow_nan=False, sort_keys=True, indent=2
    ).encode() + b"\n"
    with path.open("xb") as stream:
        stream.write(raw)
    return sha(raw)


def source_path(source):
    check(source in COUNTS, "source")
    return f"data_{source}/script_info_{source}.json"


def tree_path(source, audio):
    source_path(source)
    suffix = "/audio" if audio else ""
    return f"/api/datasets/{REPO}/tree/{REV}/data_{source}{suffix}"


def validate_link(url, path, audio):
    check(not any(ord(c) < 33 or ord(c) == 127 for c in url), "link_char")
    parts = urlsplit(url)
    check(parts.scheme == "https" and parts.netloc == "huggingface.co" and not parts.fragment, "link_host")
    check(re.sub("%2[fF]", "/", parts.path) == path, "link_path")
    query = parse_qs(parts.query, keep_blank_values=True, strict_parsing=True)
    check(set(query) <= {"recursive", "cursor", "limit", "expand"}, "link_key")
    check(all(len(values) == 1 for values in query.values()), "link_duplicate")
    check(query.get("recursive", ["false"])[0].lower() == str(audio).lower(), "recursion")
    check(query.get("expand", ["false"])[0].lower() == "false", "expand")
    return parts._replace(path=path).geturl()


def next_page(url, value):
    check(value and not value.startswith("//") and "\\" not in value, "link_origin")
    check(not any(ord(c) < 33 or ord(c) == 127 for c in value), "link_char")
    target = urlsplit(value)
    check(value.startswith((ORIGIN + "/", "/", "?")), "link_origin")
    check(not target.fragment and "//" not in target.path
          and not any(p in {".", ".."} for p in target.path.split("/")), "link_dot")
    return urljoin(url, value)


class PinnedRedirect(HTTPRedirectHandler):
    def __init__(self, expected=None):
        self.expected = expected

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parts = urlsplit(newurl)
        original = {
            f"{ORIGIN}/datasets/{REPO}/{mode}/{REV}/{source_path(s)}": source_path(s)
            for s in COUNTS for mode in ("resolve", "raw")
        }
        source = original.get(req.full_url)
        check(source and parts.scheme == "https" and not parts.fragment, "redirect")
        if parts.netloc == "huggingface.co":
            check(parts.path == f"/api/resolve-cache/datasets/{REPO}/{REV}/{source}", "redirect_file")
        else:
            check(parts.netloc in {"cas-bridge.xethub.hf.co", "us.aws.cdn.hf.co", "cdn-lfs.huggingface.co"},
                  "redirect_host")
            check(self.expected and headers.get("X-Linked-Etag", "").strip('"') == self.expected
                  and headers.get("X-Repo-Commit") == REV, "redirect_binding")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch(url, expected=None):
    context = ssl.create_default_context()
    if Path("/etc/ssl/cert.pem").is_file():
        context.load_verify_locations("/etc/ssl/cert.pem")
    opener = build_opener(ProxyHandler({}), PinnedRedirect(expected), HTTPSHandler(context=context))
    request = Request(url, headers={"Accept-Encoding": "identity", "User-Agent": "metadata-census/1"})
    with opener.open(request, timeout=9) as response:
        check(response.status == 200, "response")
        check(response.headers.get("X-Repo-Commit", REV) == REV, "wrong_commit")
        raw = response.read(MAX_BYTES + 1)
        check(len(raw) <= MAX_BYTES, "byte_limit")
        check(int(response.headers.get("Content-Length", len(raw))) == len(raw), "incomplete")
        link = response.headers.get("Link", "")
        matches = re.findall(r'<([^>]+)>\s*;\s*rel="?next"?', link, flags=re.IGNORECASE)
        check(len(matches) <= 1 and (matches or "next" not in link.lower()), "pagination")
        return raw, next_page(url, matches[0]) if matches else None


def file_info(item):
    size, oid = item["size"], item["oid"]
    check(type(size) is int and size >= 0 and OID.fullmatch(oid), "tree_identity")
    result = {"size": size, "git_blob": oid}
    if item.get("lfs"):
        lfs = item["lfs"]
        check(SHA.fullmatch(lfs["oid"]) and size == lfs["size"], "tree_lfs")
        result["lfs_sha256"] = lfs["oid"]
    return result


def listing(source, audio, read):
    path = tree_path(source, audio)
    folder = f"data_{source}/" + ("audio/" if audio else "")
    url = ORIGIN + path + ("?recursive=true" if audio else "")
    seen, records = set(), {}
    while url:
        check(len(seen) < 16 and url not in seen, "page_limit")
        seen.add(url)
        raw, url = read(validate_link(url, path, audio))
        items = parse(raw)
        check(isinstance(items, list) and items, "tree_type")
        for item in items:
            name = item["path"]
            check(name.startswith(folder) and all(p not in {"", ".", ".."} for p in name.split("/")), "tree_path")
            if item["type"] == "directory" or (not audio and name != source_path(source)):
                continue
            check(item["type"] == "file" and name not in records, "tree_conflict")
            records[name] = file_info(item)
            check(len(records) <= 12000, "tree_size")
    check(records, "empty_tree")
    return records


def verify_source(raw, info):
    check(len(raw) == info["size"] <= MAX_BYTES, "source_size")
    if "lfs_sha256" in info:
        check(sha(raw) == info["lfs_sha256"], "source_lfs")
    else:
        check(git_blob(raw) == info["git_blob"], "source_git")


def read_schema(rows):
    counts, kinds = Counter(), defaultdict(Counter)
    safe = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,63}")
    visits = Counter()
    suppressed = 0

    def visit(value, path):
        nonlocal suppressed
        check(len(path) <= 12, "schema_depth")
        kinds[path][type(value).__name__] += 1
        if isinstance(value, dict):
            visits[path] += 1
            for key, child in value.items():
                words = re.sub(r"([a-z])([A-Z])", r"\1_\2", key).lower().split("_")
                if safe.fullmatch(key) and all(word in SCHEMA_WORDS for word in words):
                    counts[path + (key,)] += 1
                    visit(child, path + (key,))
                else:
                    suppressed += 1
        elif isinstance(value, list):
            for child in value:
                visit(child, path + ("[]",))

    for row in rows:
        check(isinstance(row, dict), "record_shape")
        visit(row, ())
    exposed = {()}
    schema = {}
    for path in sorted(kinds, key=lambda name: (len(name), name)):
        if not path or path[:-1] not in exposed:
            continue
        if path[-1] != "[]" and (counts[path] < 20 or counts[path] * 10 < 9 * visits[path[:-1]]):
            continue
        exposed.add(path)
        schema[".".join(path)] = dict(kinds[path])
    check(len(schema) <= 180, "schema_size")
    return {"fields": schema, "suppressed_key_occurrences": suppressed}


def acquire(folder, read, progress=None):
    pins = {}
    progress = {} if progress is None else progress
    for source in COUNTS:
        progress.update(step="metadata", source=source)
        name = source_path(source)
        info = listing(source, False, read)[name]
        check(0 < info["size"] <= MAX_BYTES, "source_limit")
        pins[source] = info
    save(folder / "pins.json", {"repo": REPO, "revision": REV, "files": pins, "utc": now()})
    result = {}
    for source, info in pins.items():
        progress.update(step="body", source=source)
        mode = "resolve" if "lfs_sha256" in info else "raw"
        raw, next_url = read(f"{ORIGIN}/datasets/{REPO}/{mode}/{REV}/{source_path(source)}",
                             expected=info.get("lfs_sha256"))
        check(not next_url, "source_link")
        verify_source(raw, info)
        digest = save(folder / f"{source}.json", raw)
        progress.update(step="schema")
        rows = parse(raw)
        check(isinstance(rows, list) and len(rows) == COUNTS[source], "row_count")
        result[source] = info | {"sha256": digest, "count": len(rows)} | read_schema(rows)
        del rows, raw
    save(folder / "schema.json", result)
    return inventories(folder, read, progress, result)


def inventories(folder, read, progress, result):
    for source in COUNTS:
        progress.update(step="inventory", source=source)
        inventory = listing(source, True, read)
        digest = save(folder / f"{source}_paths.json", inventory)
        result[source]["inventory"] = {"files": len(inventory), "sha256": digest}
        del inventory
    return result


def recover(folder, read, progress, prior, expected):
    check(prior.resolve(strict=True) == prior, "prior")
    check(parse((prior / "guard.json").read_bytes()) == expected["guard"], "prior_guard")
    result = parse((prior / "schema.json").read_bytes())
    for source in COUNTS:
        progress.update(step="verified_cache", source=source)
        info = expected["files"][source]
        path = prior / f"{source}.json"
        check(path.resolve(strict=True) == path and path.stat().st_size == info["size"], "cache_path")
        raw = path.read_bytes()
        verify_source(raw, info)
        check(sha(raw) == info["sha256"], "cache_sha")
        rows = parse(raw)
        check(len(rows) == COUNTS[source] and result[source] == info | read_schema(rows), "cache_schema")
        del raw, rows
    return inventories(folder, read, progress, result)
