import argparse
import hashlib
import io
import json
import unicodedata
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from scripts import reasoning_debate as original


PROTOCOL = original.PROTOCOL.with_name("schema_protocol.json")
PIN = "808c72bb69d54d40ea181509ac787631f51a276da1d13ae43c770b935fc06169"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def registration():
    raw = PROTOCOL.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise original.Stop("schema_protocol_mismatch")
    prior = json.loads(raw)["predecessor"]
    if original.PIN != prior["protocol_sha256"] or digest(Path(original.__file__)) != prior["source_sha256"]:
        raise original.Stop("predecessor_mismatch")
    if digest(original.PROTOCOL.with_name("census_stop.json")) != prior["stop_sha256"]:
        raise original.Stop("predecessor_stop_mismatch")
    return original.protocol()


def body(rows, expected):
    if len(rows) != expected + 1:
        raise original.Stop("row_count")
    if any(len(row) != 3 for row in rows):
        raise original.Stop("column_count")
    matches = []
    for cell in rows[0]:
        text = original.normalized(cell)
        folded = unicodedata.normalize("NFKC", text)
        if original.HAN.search(folded) or any(
            unicodedata.name(char, "").startswith(("CJK UNIFIED IDEOGRAPH", "CJK COMPATIBILITY IDEOGRAPH"))
            for char in folded
        ):
            raise original.Stop("han_header")
        key = original.alias(text)
        matches.append([i for i, names in enumerate(original.HEADINGS) if key in names])
    if matches != [[], [1], [2]]:
        raise original.Stop("unresolved_header")
    return rows[1:]


def census(tables, plan):
    files = plan["release"]["files"]
    rows = {task: body(tables[task], files[task]["rows"]) for task in original.TASKS}
    return original.census(rows, plan)


def evaluate(source):
    plan = registration()
    files = plan["release"]["files"]
    payloads, digests = original.load_files(source, files)
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        tables = {t: original.workbook(payloads[t], files[t]["rows"]) for t in original.TASKS}
    report = census(tables, plan)
    report["files"] = digests
    report["header_matches_by_column_zero_based"] = [[], [1], [2]]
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
    except original.Stop as error:
        report = {"decision": "STOP", "reason": str(error)}
    except ImportError:
        report = {"decision": "STOP", "reason": "missing_xlrd"}
    except Exception:
        report = {"decision": "STOP", "reason": "source_or_format_error"}
    report.update(
        study="P56B",
        protocol_sha256=PIN,
        source_sha256=digest(Path(__file__)),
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
