from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

from scripts.reasoning_direct_store import digest, file_hash, read, require, save, sha
from scripts.reasoning_styletalk import safe_open
from scripts.reasoning_styletalk_audio import cache_members, fingerprint, seal, visit
from scripts.v6_style_handoff import (
    geometry,
    handout,
    inspect,
    query_order,
    requested_media,
)


def challenge_limits(config):
    original = config["limits"]
    prefixes = set()
    for name in original["prefixes"]:
        if "train" in name:
            for suffix in ("eval", "test", "evaluation", "valid", "dev", "validation"):
                prefixes.add(name.replace("training", suffix).replace("train", suffix))
        else:
            prefixes.add(name)
    return original | {"prefixes": sorted(prefixes)}


def collect(source, wanted, train, held, limits, folder):
    answers = {
        r.answer_path.casefold()
        for groups in (train, held)
        for rows in groups.values()
        for r in rows
    }
    selected = {}

    def select(archive, member, key):
        require(key not in selected, "duplicate_current")
        name = member.name.casefold()
        for prefix in limits["prefixes"]:
            prefix = prefix.casefold()
            require(
                not name.startswith(prefix) or name[len(prefix) :] not in answers,
                "response_collision",
            )
        selected[key] = (member.offset_data, member.size, sha(member.name.encode()))

    visit(source, wanted, limits, select)
    total = sum(v[1] for v in selected.values())
    require(total <= limits["train_bytes"], "recordings_size")
    require(shutil.disk_usage(folder).free >= total * 2 + limits["disk_reserve"], "disk")
    return cache_members(source, wanted, selected, limits, folder)


def validate_dir(folder, names):
    require(folder.is_dir() and folder.resolve(strict=True) == folder, "bad_folder")
    require({p.name for p in folder.iterdir()} == names, "unexpected_members")
    require(all(not p.is_symlink() for p in folder.iterdir()), "link")


def verify(folder, outcome):
    validate_dir(folder, {"roster.json", "manifest.json", "current"})
    roster = read(folder / "roster.json")
    inventory = read(folder / "manifest.json")
    require(
        digest(roster) == outcome["roster"] and digest(inventory) == outcome["manifest"],
        "changed_input",
    )
    require([row["key"] for row in roster] == sorted(inventory, key=query_order), "query_keys")
    validate_dir(folder / "current", {k + ".pcm" for k in inventory})
    for key, meta in inventory.items():
        path = folder / "current" / (key + ".pcm")
        require(
            geometry(meta) and path.is_file() and path.stat().st_size == 2 * meta["frames"],
            "invalid_pcm",
        )
        require(file_hash(path) == meta["sha256"], "changed_pcm")
    return roster, inventory


def stage(packet, cache, private, staging):
    save(private / "ledger.json", packet.private)
    save(staging / "roster.json", packet.requests)
    save(staging / "manifest.json", packet.by_key)
    current = staging / "current"
    current.mkdir(mode=0o700)
    paths = {
        item["key"]: item["source"]
        for group in packet.private
        if not group["reasons"]
        for item in group["members"]
    }
    require(paths.keys() == packet.by_key.keys(), "private_map")
    for key in sorted(paths):
        src = cache / (paths[key] + ".pcm")
        with (
            open(src, "rb", opener=safe_open) as input_file,
            (current / (key + ".pcm")).open("xb") as output,
        ):
            shutil.copyfileobj(input_file, output)
    outcome = {
        "ledger": digest(packet.private),
        "roster": digest(packet.requests),
        "manifest": digest(packet.by_key),
        "queries": len(packet.requests),
        "ticks": sum(v["frames"] // 1280 for v in packet.by_key.values()),
    }
    require(file_hash(private / "ledger.json") == outcome["ledger"], "ledger")
    verify(staging, outcome)
    return outcome


def build(path, config, train, held, prior, private, blind, floor):
    require(not private.is_relative_to(blind) and not blind.is_relative_to(private), "nested")
    require(not blind.exists() and not blind.is_symlink() and not private.exists(), "reuse")
    require(path.resolve(strict=True) == path and path.is_file(), "archive")
    private.mkdir(parents=True, mode=0o700)
    blind.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    require(
        private.resolve() == private and blind.parent.resolve() == blind.parent,
        "unsafe_destination",
    )
    wanted = requested_media(train, held)
    with tempfile.TemporaryDirectory(dir=private) as tmp:
        cache = Path(tmp)
        with open(path, "rb", opener=safe_open) as source:
            version = seal(source, config["archive"])
            records = collect(source, wanted, train, held, challenge_limits(config), cache)
            require(
                seal(source, config["archive"]) == version == fingerprint(source), "archive_changed"
            )
        current = {name: records[k] for name, k in wanted.items() if k in records}
        review = inspect(train, held, prior, current)
        save(private / "eligibility.json", review.counts)
        require(review.effective >= floor, "insufficient_clean_dyads")
        packet = handout(held, current, review)
        staging = private / "ready"
        staging.mkdir(mode=0o700)
        result = stage(packet, cache, private, staging)
    require(not blind.exists() and not blind.is_symlink(), "occupied")
    os.rename(staging, blind)
    return result | {"coverage": review.counts, "current_decoded": len(records)}
