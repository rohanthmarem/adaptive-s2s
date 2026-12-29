import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from inkling_duplex.reply_projection import LIMIT, STOPS, Counts, screen


RECORDINGS = 16
MAX_BYTES = 1 << 20
HEADER = {
    "schema": "d22.lookup.v1",
    "split": "public_development",
    "model": "Qwen/Qwen3.5-0.8B",
    "method": "mlx_float16_greedy",
    "max_new_tokens": LIMIT,
    "stops": list(STOPS),
}
FIELDS = {"audio_sha256", "slots_sha256", "prompt_ids", "tokens", "limited"}


def digest(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("Expected SHA-256")
    return bytes.fromhex(value)


def unique(pairs):
    record = dict(pairs)
    if len(record) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return record


def reject_number(value):
    raise ValueError("Only integer token traces are supported")


def evaluate(raw: bytes, input_sha256: str, roster_sha256: str) -> dict:
    if len(raw) > MAX_BYTES or hashlib.sha256(raw).digest() != digest(input_sha256):
        raise ValueError("Oversized or changed replay")
    record = json.loads(
        raw, object_pairs_hook=unique, parse_float=reject_number, parse_constant=reject_number
    )
    if not isinstance(record, dict) or set(record) != {*HEADER, "source_sha256", "rows"}:
        raise ValueError("Unexpected replay fields")
    if any(record[key] != value for key, value in HEADER.items()):
        raise ValueError("Unexpected split, model or generation settings")
    digest(record["source_sha256"])
    rows = record["rows"]
    if not isinstance(rows, list) or len(rows) != RECORDINGS:
        raise ValueError("Incomplete development panel")
    order = []
    for row in rows:
        if not isinstance(row, dict) or set(row) != FIELDS:
            raise ValueError("Expected only recording and slot digests, IDs and stop status")
        order.append(digest(row["audio_sha256"]))
        digest(row["slots_sha256"])
    roster = hashlib.sha256(b"".join(order)).digest()
    if len(set(order)) != RECORDINGS or roster != digest(roster_sha256):
        raise ValueError("Duplicate, reordered or unexpected recordings")
    counts = [screen(r["prompt_ids"], r["tokens"], limited=r["limited"]) for r in rows]
    total = Counts(*map(sum, zip(*counts, strict=True)))
    return {
        "schema": "d22.lookup.screen.v1",
        "input_sha256": input_sha256,
        "source_sha256": record["source_sha256"],
        "roster_sha256": roster_sha256,
        "recordings": len(rows),
        "capped": sum(r["limited"] for r in rows),
        "turns_with_bonus": sum(c.bonuses > 0 for c in counts),
        "total": total.report(),
        "per_recording": [c.report() for c in counts],
        "meets_optimistic_floor": total.post_first > 0 and 10 * total.bonuses >= total.post_first,
    }


def main():
    parser = argparse.ArgumentParser(description="Screen one-token drafts on frozen greedy IDs")
    parser.add_argument("--input-sha256", required=True)
    parser.add_argument("--roster-sha256", required=True)
    args = parser.parse_args()
    try:
        result = evaluate(sys.stdin.buffer.read(MAX_BYTES + 1), args.input_sha256, args.roster_sha256)
    except (ValueError, RecursionError) as error:
        parser.error(str(error))
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
