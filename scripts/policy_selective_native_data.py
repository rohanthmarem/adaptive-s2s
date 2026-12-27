import argparse
import hashlib
import json
import mmap
import os
import re
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

from scripts import policy_confidence_panel as panel

ROOT = Path("experiments/policy/native")
LOCAL = Path("out/policy/native")
DESIGN = ROOT / "design.json"
SOURCE = ROOT / "source.json"
COHORT = ROOT / "cohort.json"
PREDICTIONS = ROOT / "predictions.json"
ORIGIN = "https://huggingface.co"
REPO = "/datasets/QCRI/SpokenNativQA"
META = ORIGIN + "/api" + REPO
BYTE_CAP = 4 * 1024 * 1024
SPACE = re.compile(rb"[ \t\r\n]*")
QUOTED = re.compile(rb'"(?:[^"\\\x00-\x1f]|\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))*"')
SCALAR = re.compile(rb'true|false|null|-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[Ee][+-]?\d+)?')
FIELDS = {
    "key": "data_id",
    "file": "file_name",
    "asr": "question_asr_transcription",
    "question": "question",
    "reference": "answer",
}
FORBIDDEN = re.compile(r"[<>]|\r|\n|[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def spec():
    return panel.read(DESIGN)


def locked(path):
    import subprocess

    payload = subprocess.check_output(["git", "show", f"HEAD:{path}"], timeout=5)
    if path.read_bytes() != payload:
        raise ValueError("Expected an unchanged committed receipt")
    return panel.read(path)


def local():
    os.umask(0o077)
    LOCAL.mkdir(parents=True, exist_ok=True, mode=0o700)
    if LOCAL.is_symlink() or LOCAL.stat().st_mode & 0o077:
        raise ValueError("Local study files require private permissions")


class PublicRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, url):
        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme != "https" or parsed.hostname != "huggingface.co" or parsed.username:
            raise ValueError("Unexpected public repository redirect")
        return super().redirect_request(request, fp, code, msg, headers, url)


def fetch(url):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), PublicRedirect())
    request = urllib.request.Request(url, headers={"User-Agent": "SpokenQA-local-research/1.0"})
    try:
        with opener.open(request, timeout=8) as response:
            data = response.read(BYTE_CAP + 1)
    except OSError:
        raise ValueError("Repository download failed") from None
    if not 0 < len(data) <= BYTE_CAP:
        raise ValueError("Unexpected repository payload size")
    return data


def acquire():
    config = locked(DESIGN)["source"]
    revisions = json.loads(fetch(META + "/commits/main"))
    matches = [r["id"] for r in revisions if r["id"].startswith(config["revision_prefix"])]
    if len(matches) != 1 or not re.fullmatch("[0-9a-f]{40}", matches[0]):
        raise ValueError("No unique frozen revision")
    commit = matches[0]
    remote = json.loads(fetch(f"{META}/tree/{commit}/english_qa"))
    index = {r["path"]: r for r in remote}
    files = {}
    for name in config["transcribers"]:
        rel = "english_qa/" + config["file_pattern"].format(name=name)
        info = index[rel]
        if info["type"] != "file" or not 0 < info["size"] <= BYTE_CAP:
            raise ValueError("Invalid public file metadata")
        output = LOCAL / (name + ".json")
        data = output.read_bytes() if output.exists() else fetch(
            f"{ORIGIN}{REPO}/resolve/{commit}/{rel}"
        )
        digest = panel.sha(data)
        if "lfs" in info:
            verified = digest == info["lfs"]["oid"]
        else:
            prefix = f"blob {len(data)}\0".encode()
            verified = hashlib.sha1(prefix + data, usedforsecurity=False).hexdigest() == info["oid"]
        if not verified or len(data) != info["size"]:
            raise ValueError("Unverified public transcript file")
        panel.persist(output, data)
        files[name] = {"sha256": digest, "bytes": len(data), "git_oid": info["oid"]}
    panel.freeze(SOURCE, {"design": panel.fingerprint(DESIGN), "revision": commit, "files": files})
    print("verified public revision", commit, files)


def skip(data, pos):
    return SPACE.match(data, pos).end()


def delimiter(data, pos, token):
    if data[pos:pos+1] != token:
        raise ValueError("Unexpected JSON delimiter")
    return skip(data, pos + 1)


def scalar_end(data, pos):
    pattern = QUOTED if data[pos:pos+1] == b'"' else SCALAR
    token = pattern.match(data, pos)
    if token is None:
        raise ValueError("Expected an atomic JSON field")
    return token.end()


def spans(data):
    pos = skip(data, 0)
    array = data[pos:pos+1] == b"["
    if array:
        pos = delimiter(data, pos, b"[")
    while pos < len(data) and data[pos:pos+1] != b"]":
        pos = delimiter(data, pos, b"{")
        row = {}
        while True:
            end = scalar_end(data, pos)
            key = data[pos:end]
            if not re.fullmatch(rb'"[A-Za-z0-9_ -]{1,64}"', key) or key in row:
                raise ValueError("Unexpected or repeated public schema field")
            pos = delimiter(data, skip(data, end), b":")
            end = scalar_end(data, pos)
            row[key] = pos, end
            pos = skip(data, end)
            if data[pos:pos+1] == b"}":
                pos = delimiter(data, pos, b"}")
                break
            pos = delimiter(data, pos, b",")
        yield row
        if array and data[pos:pos+1] != b"]":
            pos = delimiter(data, pos, b",")
            if data[pos:pos+1] == b"]":
                raise ValueError("Invalid trailing separator")
    if array:
        pos = delimiter(data, pos, b"]")
    if pos != len(data):
        raise ValueError("Trailing source data")


def project_value(data, row, field):
    key = json.dumps(FIELDS[field]).encode("ascii")
    start, end = row[key]
    value = json.loads(data[start:end])
    if field == "key" and type(value) is int:
        value = str(value)
    if not isinstance(value, str) and not (field == "asr" and value is None):
        raise ValueError("Unexpected transcript field type")
    return value or ""


def metadata(name):
    receipt = panel.read(SOURCE)
    panel.checked(DESIGN, receipt["design"])
    path = LOCAL / (name + ".json")
    panel.checked(path, receipt["files"][name]["sha256"])
    return path


def schema():
    for name in spec()["source"]["transcribers"]:
        with metadata(name).open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
            structures = Counter(tuple(sorted(row)) for row in spans(data))
        if len(structures) > 4:
            raise ValueError("Unstable public schema")
        print(name, structures)


def query_index(data):
    index = {}
    for row in spans(data):
        key = project_value(data, row, "key")
        audio = project_value(data, row, "file")
        text = project_value(data, row, "asr").strip()
        if not key or not audio or key in index:
            raise ValueError("Invalid or repeated question identity")
        index[key] = (panel.digest(audio), text)
    return index


def inputs():
    sources = {}
    for name in spec()["source"]["transcribers"]:
        with metadata(name).open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
            sources[name] = query_index(data)
    return sources["whisper"], sources["google"]


def normalize(text):
    return " ".join(panel.tokens(text))


def select(whisper, google, plan):
    shared = whisper.keys() & google.keys()
    pairs = {}
    recordings = Counter()
    transcripts = Counter()
    excluded = Counter()
    if whisper.keys() != google.keys():
        excluded["missing_transcript_partner"] = len(whisper.keys() ^ google.keys())
    for original in sorted(shared):
        audio, left = whisper[original]
        alt, right = google[original]
        if audio != alt:
            raise ValueError("Mismatched recordings")
        key = panel.digest(panel.packed([original, audio]))
        normalized = (normalize(left), normalize(right))
        pairs[key] = audio, left, right, normalized
        recordings[audio] += 1
        transcripts[normalized] += 1
    if len(pairs) != len(shared):
        raise ValueError("Repeated recording key")
    eligible = {}
    for key, (audio, left, right, normalized) in pairs.items():
        if not all(normalized):
            excluded["empty"] += 1
        elif recordings[audio] > 1:
            excluded["duplicate_audio"] += 1
        elif transcripts[normalized] > 1:
            excluded["duplicate_pair"] += 1
        elif FORBIDDEN.search(left) or FORBIDDEN.search(right):
            excluded["delimiters"] += 1
        else:
            eligible[key] = (left, right)
    config = plan["selection"]
    if len(eligible) < config["n"]:
        raise ValueError("Insufficient paired questions")
    order = sorted(eligible, key=lambda k: panel.digest(config["salt"] + k))[:config["n"]]
    chosen = {key: eligible[key] for key in order}
    return chosen, {
        "total": len(whisper.keys() | google.keys()),
        "whisper": len(whisper), "google": len(google), "paired": len(shared),
        "eligible": len(eligible),
        "excluded": dict(excluded),
        "n": len(chosen),
        "order_sha256": panel.digest(panel.packed(order)),
        "pairs_sha256": panel.digest(panel.packed(chosen)),
        "normalized_same": sum(normalize(a) == normalize(b) for a, b in chosen.values()),
        "byte_same": sum(a == b for a, b in chosen.values()),
    }


def cohort(freeze=False):
    locked(SOURCE)
    selected, stats = select(*inputs(), spec())
    receipt = {
        "source": panel.fingerprint(SOURCE),
        "script": panel.fingerprint(Path(__file__)),
        "sample": stats,
    }
    if freeze:
        panel.freeze(COHORT, receipt)
    if panel.read(COHORT) != receipt:
        raise ValueError("Selection drift")
    return selected


def references(wanted):
    prediction = locked(PREDICTIONS)
    methods = locked(ROOT / "methods.json")
    panel.checked(ROOT / "methods.json", prediction["methods"])
    expected = spec()["selection"]["n"]
    if (
        len(wanted) != expected or methods["logical"] != 4 * expected
        or prediction["physical"]["n"] != methods["physical"]
        or set(prediction["logical"]) != set("ABCD")
        or any(info["n"] != expected for info in prediction["logical"].values())
    ):
        raise ValueError("Incomplete prediction lock")
    found = {}
    for name in spec()["source"]["transcribers"]:
        rows = {}
        with metadata(name).open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
            for row in spans(data):
                original = project_value(data, row, "key")
                audio = panel.digest(project_value(data, row, "file"))
                key = panel.digest(panel.packed([original, audio]))
                if key in wanted:
                    pair = [project_value(data, row, field) for field in ("question", "reference")]
                    if not all(x.strip() for x in pair):
                        raise ValueError("Missing official question or answer")
                    rows[key] = pair
        if rows.keys() != set(wanted) or found and found != rows:
            raise ValueError("Reference alignment failed")
        found = rows
    return found


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["fetch", "schema", "select", "verify"])
    args = parser.parse_args()
    local()
    if args.stage == "fetch":
        acquire()
    elif args.stage == "schema":
        schema()
    else:
        cohort(freeze=args.stage == "select")
        print(panel.read(COHORT))
