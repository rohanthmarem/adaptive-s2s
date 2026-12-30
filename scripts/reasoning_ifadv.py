from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import sys
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path

from scripts.reasoning_ifadv_grid import identities, parse, recording, roster, schema
from scripts.reasoning_ifadv_support import Stop, require, split, support

BASE = "https://www.fon.hum.uva.nl/IFA-SpokenLanguageCorpora/IFADVcorpus/Annotations/dbl/"
SUFFIX = ".ort.awd.dbl"
FILE = re.compile(r"DVA([1-9][0-9]?)([A-Z]{1,2})\.ort\.awd\.dbl")
LISTING_LIMIT = 65_536
GRID_LIMIT = 1_572_864
TOTAL_LIMIT = 27_262_976
URL_BYTES = 1998
URL_BLOB = "c91e892dda5afd0072cc367f00159e38edcda92d"
FILES = 20
LOCAL = Path(__file__).resolve().parents[1] / "out"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(payload):
    return (json.dumps(payload, sort_keys=True, allow_nan=False, indent=2) + "\n").encode("ascii")


class Listing(HTMLParser):
    def __init__(self):
        super().__init__()
        self.matches = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            for key, value in attrs:
                if key == "href" and value and value.endswith(SUFFIX):
                    require(FILE.fullmatch(value), "listing_filename")
                    self.matches.append(value)


def names(urls):
    require(len(urls) == URL_BYTES, "url_length")
    blob = b"blob " + str(len(urls)).encode("ascii") + b"\0" + urls
    require(hashlib.sha1(blob, usedforsecurity=False).hexdigest() == URL_BLOB, "url_pin")
    items = urls.decode("ascii").splitlines()
    require(len(items) == FILES and all(s.startswith(BASE) for s in items), "url_origin")
    result = [s[len(BASE):] for s in items]
    require(all(FILE.fullmatch(n) for n in result), "url_filename")
    sessions = [int(FILE.fullmatch(n)[1]) for n in result]
    require(sessions == sorted(set(sessions)), "url_order")
    return result


def public_urls(listing):
    require(0 < len(listing) <= LISTING_LIMIT, "listing_size")
    parser = Listing()
    parser.feed(listing.decode("utf-8-sig"))
    parser.close()
    selected = sorted(parser.matches, key=lambda n: int(FILE.fullmatch(n)[1]))
    require(len(selected) == FILES, "listing_count")
    urls = "".join(BASE + name + "\n" for name in selected).encode("ascii")
    names(urls)
    return urls


def read(path, limit):
    require(not path.is_symlink() and path.is_file(), "input_type")
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as handle:
        info = os.fstat(handle.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, "input_type")
        require(0 < info.st_size <= limit, "input_size")
        data = handle.read(limit + 1)
        require(len(data) == info.st_size, "input_changed")
        return data


def save(path, data):
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    with os.fdopen(os.open(path, flags, 0o600), "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def seal(urls, root):
    files = names(urls)
    require(root.is_dir() and not root.is_symlink(), "grid_directory")
    require({p.name for p in root.iterdir()} == set(files), "grid_inventory")
    entries = []
    total = 0
    for name in files:
        data = read(root / name, min(GRID_LIMIT, TOTAL_LIMIT - total))
        total += len(data)
        entries.append({"bytes": len(data), "sha256": digest(data)})
    require(len({f["sha256"] for f in entries}) == FILES, "duplicate_grid")
    return encode({"version": "P90.1", "urls_sha256": digest(urls), "files": entries, "bytes": total})


def census(urls, root, lock, expected):
    require(re.fullmatch("[0-9a-f]{64}", expected) and digest(lock) == expected, "seal_pin")
    require(seal(urls, root) == lock, "seal_changed")
    entries = json.loads(lock)["files"]
    grid_stats, join_stats, failures = Counter(), Counter(), Counter()
    recordings, dyads = [], []
    for name, entry in zip(names(urls), entries, strict=True):
        data = read(root / name, entry["bytes"])
        require(digest(data) == entry["sha256"], "grid_changed")
        session, suffix = FILE.fullmatch(name).groups()
        try:
            tiers = parse(data)
            grid_stats.update(schema(tiers))
            dyads.append(identities(tiers, int(session), suffix))
            local = Counter()
            recordings.append(recording(tiers, int(session), suffix, local))
            join_stats.update(local)
        except Stop as exc:
            failures[str(exc)] += 1
        except ArithmeticError:
            failures["grid_numeric"] += 1
    result = {
        "study": "P90.1",
        "status": "schema_stop",
        "audio_authorized": False,
        "audio_eligible_recordings": 0,
        "adult_status": "unverified",
        "seal_sha256": expected,
        "grid_count": len(entries),
        "schema": dict(grid_stats),
        "identity_linked_recordings": len(dyads),
        "participant_source": "tier_codes_pending_independent_roster_verification",
        "linked_recordings": len(recordings),
        "stop_counts": dict(failures),
    }
    try:
        if len(dyads) == FILES:
            roster(dyads)
            result["graph"] = split(dyads)[1]
        if failures:
            return result
        panels = support(recordings)
    except Stop as exc:
        failures[str(exc)] += 1
        result["stop_counts"] = dict(failures)
        return result
    result.update(status="annotation_census", joins=dict(join_stats), **panels)
    return result


def private_path(name):
    path = Path(name).absolute()
    require(not LOCAL.is_symlink() and path.resolve() == path and path.is_relative_to(LOCAL), "local_path")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    urls = commands.add_parser("urls")
    urls.add_argument("--listing", required=True)
    urls.add_argument("--out", required=True)
    for name in ("seal", "census"):
        command = commands.add_parser(name)
        command.add_argument("--urls", required=True)
        command.add_argument("--root", required=True)
        command.add_argument("--out", required=True)
        if name == "census":
            command.add_argument("--seal", required=True)
            command.add_argument("--sha256", required=True)
    args = parser.parse_args(argv)
    try:
        path = private_path(args.out)
        require(not path.exists() and path.parent.is_dir(), "output_unavailable")
        status = args.command
        if args.command == "urls":
            data = public_urls(read(private_path(args.listing), LISTING_LIMIT))
        else:
            catalog = read(private_path(args.urls), URL_BYTES)
            directory = private_path(args.root)
            if args.command == "seal":
                data = seal(catalog, directory)
            else:
                lock = read(private_path(args.seal), 16_384)
                result = census(catalog, directory, lock, args.sha256)
                status = result["status"]
                data = encode(result)
        save(path, data)
        print(json.dumps({"status": status, "sha256": digest(data)}))
        return 3 if status == "schema_stop" else 0
    except Stop as exc:
        print(json.dumps({"stop": str(exc)}), file=sys.stderr)
    except (OSError, ValueError, ArithmeticError):
        print('{"stop":"input_or_output"}', file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
