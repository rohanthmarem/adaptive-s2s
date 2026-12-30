from __future__ import annotations

import argparse
import codecs
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from decimal import Decimal, localcontext
from pathlib import Path

from scripts import reasoning_ifadv as inventory
from scripts.reasoning_ifadv_support import Recording, Stop, components, require

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/reasoning/ifadv_tables_plan.json"
PLAN_BLOB = "6ffa8919d9fc8300307c220ba2f9b8e6c6aab1bd"
SOURCES = ("fct", "ort")
LIMIT = 5 * 1024 * 1024
TIME_FIELDS = {"start", "end", "duration"}
SCALES = {"s": 1_000_000_000, "ms": 1_000_000, "us": 1_000, "ns": 1}
CHUNK = re.compile(rb"DV([AB])([1-9][0-9]?)([FM][0-9]{2}[A-Z]{1,2})([0-9]+)C")
NUMBER = re.compile(rb"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,2})?")
HEADER_ID = re.compile(rb"(?:^|\t) *id *(?=\t|$)", re.I)
HEADER_VALUE = re.compile(rb"(?:^|\t) *value *(?=\t|$)", re.I)


def pinned_source(path, expected):
    data = inventory.read(path, 65_536)
    blob = b"blob " + str(len(data)).encode("ascii") + b"\0" + data
    require(hashlib.sha1(blob, usedforsecurity=False).hexdigest() == expected, "source_pin")
    return data


def registration():
    plan = json.loads(pinned_source(PLAN, PLAN_BLOB))
    for name, blob in plan["graph"]["reused_git_blobs"].items():
        pinned_source(ROOT / name, blob)
    return plan


def bundle(fct_path, ort_path, url_manifest):
    plan = registration()
    files = inventory.names(url_manifest)
    sessions = {}
    for name in files:
        session, suffix = inventory.FILE.fullmatch(name).groups()
        sessions[int(session)] = suffix
    fct = inventory.private_path(fct_path)
    ort = inventory.private_path(ort_path)
    require(fct.name == "fct.txt" and ort.name == "ort.txt" and fct.parent == ort.parent, "table_paths")
    require(set(fct.parent.iterdir()) == {fct, ort}, "table_inventory")
    tables = {"fct": inventory.read(fct, LIMIT), "ort": inventory.read(ort, LIMIT)}
    require(tables["fct"] != tables["ort"], "duplicate_input")
    receipt = {
        "study": plan["study"],
        "registration_git_blob": PLAN_BLOB,
        "prior_stop_git_blob": plan["prior_stop"]["result_git_blob"],
        "catalog_sha256": inventory.digest(url_manifest),
        "files": {
            name: {"url": plan["inputs"][name], "bytes": len(data), "sha256": inventory.digest(data)}
            for name, data in tables.items()
        },
    }
    return plan, sessions, tables, receipt


def seal(fct_path, ort_path, hashes, url_manifest):
    _, _, _, receipt = bundle(fct_path, ort_path, url_manifest)
    for name in SOURCES:
        expected = receipt["files"][name]["sha256"]
        require(tuple(hashes.get(name, ())) == (expected, expected), "independent_hashes")
    return inventory.encode(receipt)


def lines(data):
    start = len(codecs.BOM_UTF8) if data.startswith(codecs.BOM_UTF8) else 0
    while start < len(data):
        stop = data.find(b"\n", start)
        boundary = len(data) if stop == -1 else stop
        crlf = stop > start and data[stop - 1] == 13
        yield start, boundary - int(crlf), crlf
        start = boundary + 1


def header_roles(spec):
    roles = {}
    for role, aliases in spec["allowlisted_header_aliases"].items():
        for alias in aliases:
            roles[alias.encode("ascii")] = (role, None)
            if role in TIME_FIELDS:
                for canonical, units in spec["units"].items():
                    for unit in units:
                        for suffix in spec["unit_suffixes"]:
                            name = alias + suffix.replace("UNIT", unit)
                            roles[name.encode("ascii")] = (role, canonical)
    return roles


def layout(data, spec, roles):
    counts, widths, holds = Counter(), Counter(), set()
    positions, units = {}, {}
    markers = {"id": False, "value": False}
    ambiguous = set()
    width_limit = spec["max_columns"]
    if b"\x00" in data or data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        holds.add("unsupported_encoding")
    first = None
    for start, end, crlf in lines(data):
        counts["physical_lines"] += 1
        if counts["physical_lines"] > spec["max_rows_per_table"] + 1:
            holds.add("row_limit")
            break
        counts["crlf_lines"] += crlf
        counts["blank_rows"] += start == end
        if data.find(b"\r", start, end) != -1:
            holds.add("framing")
        width = data.count(b"\t", start, end) + 1
        widths[str(width) if width <= width_limit else "overflow"] += 1
        if width > width_limit:
            holds.add("column_limit")
        if first is None:
            first = start, end, width
        else:
            counts["ragged_rows"] += width != first[2]
    if counts["physical_lines"] < 2:
        holds.add("no_rows")
    for issue in ("ragged_rows", "blank_rows"):
        if counts[issue]:
            holds.add(issue)
    if first is not None and first[2] <= width_limit:
        head = memoryview(data)[first[0]:first[1]]
        markers = {"id": bool(HEADER_ID.search(head)), "value": bool(HEADER_VALUE.search(head))}
        if all(markers.values()):
            for column, label in enumerate(bytes(head).split(b"\t")):
                entry = roles.get(label.strip(b" ").lower())
                if entry is None:
                    continue
                role, unit = entry
                if role in positions:
                    holds.add("ambiguous_role")
                    ambiguous.add(role)
                else:
                    positions[role] = column
                    if unit:
                        units[role] = unit
    unknown = first[2] - len(positions) if first and positions and not ambiguous else None
    if not {"id", "value"} <= positions.keys():
        holds.add("header_missing")
    return {
        "utf8_bom": data.startswith(codecs.BOM_UTF8),
        "physical_lines": counts["physical_lines"],
        "crlf_lines": counts["crlf_lines"],
        "widths": dict(widths),
        "blank_rows": counts["blank_rows"],
        "ragged_rows": counts["ragged_rows"],
        "candidate_rows": max(0, counts["physical_lines"] - 1),
        "required_header_markers": markers,
        "ambiguous_roles": sorted(ambiguous),
        "positions": {key: value for key, value in positions.items() if key not in ambiguous},
        "unit_suffixes": {key: value for key, value in units.items() if key not in ambiguous},
        "unknown_columns": unknown,
    }, holds


def projected_cells(data, start, end, columns, maximum):
    cells = {}
    for column in range(max(columns) + 1):
        tab = data.find(b"\t", start, end)
        stop = end if tab == -1 else tab
        if column in columns:
            require(stop - start <= maximum, "metadata_oversize")
            cells[columns[column]] = data[start:stop]
        start = stop + 1
    return cells


def nanos(raw, unit):
    require(len(raw) <= 32 and NUMBER.fullmatch(raw), "invalid_number")
    with localcontext() as context:
        context.prec = 48
        number = Decimal(raw.decode("ascii")) * SCALES[unit]
        require(number == number.to_integral_value(), "subnanosecond")
        require(0 <= number <= 900 * SCALES["s"], "out_of_range")
        return int(number)


def boundaries(cells, suffixes, aliases, declared):
    require({"start", "end"} <= cells.keys(), "clock_columns_missing")
    unit = None
    if "unit" in cells:
        unit = aliases.get(cells["unit"].lower())
        require(unit, "time_unit_missing")
        declared.add(unit)
        require(all(value == unit for value in suffixes.values()), "time_unit_conflict")
    clocks = {}
    for role in ("start", "end", "duration"):
        if role in cells:
            scale = suffixes.get(role, unit)
            require(scale, "time_unit_missing")
            clocks[role] = nanos(cells[role], scale)
    start, end = clocks["start"], clocks["end"]
    require(start < end, "nonpositive_interval")
    require(clocks.get("duration", end - start) == end - start, "duration_mismatch")
    return start, end


@dataclass(slots=True, repr=False)
class Projection:
    keys: dict = field(default_factory=dict)
    repeated: set = field(default_factory=set)
    actors: dict = field(default_factory=lambda: defaultdict(set))
    issues: Counter = field(default_factory=Counter)
    ordinal_widths: Counter = field(default_factory=Counter)
    witnessed_units: set = field(default_factory=set)
    identity_errors: int = 0

    def add_identity(self, cells):
        raw = cells["id"]
        require(raw, "missing_id")
        match = CHUNK.fullmatch(raw)
        require(match, "malformed_id")
        side, session, speaker, ordinal = match.groups()
        self.ordinal_widths[str(len(ordinal))] += 1
        require(len(ordinal) == 1 or not ordinal.startswith(b"0"), "ordinal_alias")
        require(cells.get("speaker", speaker) in (speaker, b"DV" + side + session + speaker), "speaker_conflict")
        require(cells.get("session", session) == session, "session_conflict")
        require(cells.get("channel", side) == side, "channel_conflict")
        self.actors[int(session), side.decode("ascii")].add(speaker.decode("ascii"))
        if raw in self.keys:
            self.repeated.add(raw)
            self.issues["duplicate_id"] += 1
        self.keys[raw] = None

    def record(self, catalog):
        sessions = {s for s, _ in self.actors}
        if sessions != catalog.keys():
            self.issues["session_set"] += 1
        if len(self.witnessed_units) > 1 and not self.issues["time_unit_conflict"]:
            self.issues["time_unit_conflict"] = 1
        if self.issues["time_unit_conflict"]:
            self.keys = dict.fromkeys(self.keys)
        return {
            "issues": dict(self.issues),
            "distinct_ids": len(self.keys),
            "unique_keys": len(self.keys) - len(self.repeated),
            "duplicate_rows": self.issues["duplicate_id"],
            "ordinal_widths": dict(self.ordinal_widths),
            "sessions": len(sessions),
            "shared_sessions": len(sessions & catalog.keys()),
            "missing_sessions": len(catalog.keys() - sessions),
            "extra_sessions": len(sessions - catalog.keys()),
            "unit_column_codes": sorted(self.witnessed_units),
            "valid_unique_times": sum(t is not None for t in self.keys.values()),
        }


def project(data, shape, plan):
    allowed = plan["projection"]["allowlist"]
    columns = {column: role for role, column in shape["positions"].items() if role in allowed}
    maximum = plan["projection"]["metadata_bytes_max"]
    units = {
        alias.encode("ascii"): unit
        for unit, aliases in plan["layout"]["units"].items()
        for alias in aliases
    }
    result = Projection()
    rows = lines(data)
    next(rows)
    for start, end, _ in rows:
        try:
            cells = projected_cells(data, start, end, columns, maximum)
            result.add_identity(cells)
        except Stop as exc:
            result.issues[str(exc)] += 1
            result.identity_errors += 1
            continue
        try:
            clock = boundaries(cells, shape["unit_suffixes"], units, result.witnessed_units)
            if cells["id"] not in result.repeated:
                result.keys[cells["id"]] = clock
        except Stop as exc:
            result.issues[str(exc)] += 1
    present = set(columns.values())
    if not {"start", "end"} <= present:
        result.issues.setdefault("clock_columns_missing", 1)
    elif "unit" not in present and (present & TIME_FIELDS) - shape["unit_suffixes"].keys():
        result.issues.setdefault("time_unit_missing", 1)
    return result


def join(fct, ort, holds):
    shared = fct.keys.keys() & ort.keys.keys()
    repeated = shared & (fct.repeated | ort.repeated)
    unique = shared - repeated
    fct_only = len(fct.keys) - len(shared)
    ort_only = len(ort.keys) - len(shared)
    if fct_only or ort_only:
        holds.add("cross.unmatched_ids")
    checked = exact = 0
    for key in unique:
        a, b = fct.keys[key], ort.keys[key]
        if a is not None and b is not None:
            checked += 1
            exact += a == b
    if checked > exact:
        holds.add("cross.boundary_disagreement")
    return {
        "shared_ids": len(shared),
        "fct_only": fct_only,
        "ort_only": ort_only,
        "multiply_joined_ids": len(repeated),
        "unique_matches": len(unique),
        "checked_times": checked,
        "exact_times": exact,
        "different_times": checked - exact,
    }


def participants(fct, ort, catalog, result, holds):
    sides = {(session, side) for session in catalog for side in ("A", "B")}
    observed = fct.actors.keys() | ort.actors.keys()
    speakers = set()
    aliases = defaultdict(set)
    mismatches = cardinality = left = 0
    for key in sides | observed:
        a, b = fct.actors.get(key, set()), ort.actors.get(key, set())
        mismatches += a != b
        cardinality += len(a) != 1 or len(b) != 1
        for speaker in a | b:
            speakers.add(speaker)
            aliases[speaker[3:]].add(speaker)
            if key[1] == "A" and key[0] in catalog and speaker[3:] != catalog[key[0]]:
                left += 1
    collisions = sum(len(keys) > 1 for keys in aliases.values())
    result["identity"] = {
        "candidate_speakers": len(speakers),
        "letter_aliases": collisions,
        "sides_in_disagreement": mismatches,
        "sides_wrong_cardinality": cardinality,
        "left_suffix_conflicts": left,
    }
    structural = {
        "side_cardinality": cardinality,
        "disagreement": mismatches,
        "left_suffix": left,
        "letter_alias": collisions,
        "session_set": sides != observed,
    }
    holds.update("graph." + reason for reason, failed in structural.items() if failed)
    if any(structural.values()) or fct.identity_errors or ort.identity_errors:
        return
    recordings = [
        Recording(session, tuple(next(iter(fct.actors[session, side])) for side in ("A", "B")), ())
        for session in sorted(catalog)
    ]
    try:
        inventory.roster(recordings)
        _, graph = inventory.split(recordings)
    except Stop as exc:
        holds.add("graph." + str(exc))
        return
    graph["component_size_histogram"] = dict(Counter(str(len(c)) for c in components(recordings)))
    result["graph"] = graph


def schema(fct_path, ort_path, receipt, url_manifest, *, sha256):
    require(inventory.digest(receipt) == sha256, "receipt_pin")
    plan, sessions, tables, expected = bundle(fct_path, ort_path, url_manifest)
    require(inventory.encode(expected) == receipt, "receipt_input_mismatch")
    result = {
        "study": plan["study"],
        "receipt_sha256": sha256,
        "audio_authorized": False,
        "audio_eligible_recordings": 0,
        "adult_status": "unverified",
        "identity_status": "candidate_codes_only",
        "outcome_access": False,
        "layout": {},
    }
    roles = header_roles(plan["layout"])
    holds = set()
    for name in SOURCES:
        shape, issues = layout(tables[name], plan["layout"], roles)
        result["layout"][name] = shape
        holds.update(name + "." + issue for issue in issues)
    if not holds:
        projected = {}
        result["projection"] = {}
        for name in SOURCES:
            projection = project(tables[name], result["layout"][name], plan)
            projected[name] = projection
            result["projection"][name] = projection.record(sessions)
            holds.update(name + "." + issue for issue in projection.issues)
        result["join"] = join(projected["fct"], projected["ort"], holds)
        participants(projected["fct"], projected["ort"], sessions, result, holds)
    result["status"] = "schema_hold" if holds else "metadata_only"
    result["holds"] = sorted(holds)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("seal", "schema"):
        command = commands.add_parser(name)
        command.add_argument("--root", required=True)
        command.add_argument("--urls", required=True)
        command.add_argument("--out", required=True)
        if name == "seal":
            for source in SOURCES:
                command.add_argument("--" + source + "-sha256", nargs=2, required=True)
        else:
            command.add_argument("--receipt", required=True)
            command.add_argument("--sha256", required=True)
    args = parser.parse_args(argv)
    try:
        root = inventory.private_path(args.root)
        dest = inventory.private_path(args.out)
        require(dest.parent.is_dir() and not dest.exists() and dest.parent != root, "output_unavailable")
        urls = inventory.read(inventory.private_path(args.urls), inventory.URL_BYTES)
        fct, ort = root / "fct.txt", root / "ort.txt"
        if args.command == "seal":
            hashes = {"fct": args.fct_sha256, "ort": args.ort_sha256}
            data = seal(fct, ort, hashes, urls)
            status = "sealed"
        else:
            locked = inventory.read(inventory.private_path(args.receipt), 16_384)
            result = schema(fct, ort, locked, urls, sha256=args.sha256)
            data = inventory.encode(result)
            status = result["status"]
        inventory.save(dest, data)
        print(json.dumps({"status": status, "sha256": inventory.digest(data)}))
        return 3 if status == "schema_hold" else 0
    except Stop as exc:
        print(json.dumps({"stop": str(exc)}), file=sys.stderr)
    except (OSError, ValueError, ArithmeticError):
        print('{"stop":"input_or_output"}', file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
