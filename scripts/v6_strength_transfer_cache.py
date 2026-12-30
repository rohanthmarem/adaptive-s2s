from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts import v6_perceived_strength_data as data
from scripts import v6_perceived_strength_replay as reference
from scripts import v6_tone_memory_inputs as frozen
from scripts.v6_perceived_strength_features import LEGACY


PLAN = data.PLAN.with_name("strength_transfer_plan.json")
REGISTERED = "c9b1c40726bf14a58dcfdacdf4385d4bde5525a07ebd3e4316d4daf6d2c07005"
ROOT = Path("out/encoder_v6")
SPEAKER = "speaker_view"
WAVE = "wf_readout"
DEEP = "deep_reader"
POOLS = {
    SPEAKER: ROOT / "chunk/speaker_views",
    WAVE: ROOT / "wf/pool",
    DEEP: ROOT / "deep_voice/pool",
}
CHUNK = ROOT / "chunk/listener_slices"
DEV = "development"
HELD = "ravdess"
WIDTHS = {
    "small": 640, "wide_delta": 640, "early": 1536, "middle": 1536, "final": 1536,
    **dict.fromkeys(("raw4", "raw8", "raw16", "wf4", "wf8", "wf12", "wf16"), 2048),
    **dict.fromkeys(("pair20", "pair24", "acted24", "aligned24"), 2048),
}
STEP = 64
RANK = 192
SEEDS = (81237, 81238, 81239)


def registration():
    return json.loads(frozen._verified(PLAN, REGISTERED).read_bytes())


def _ledger(name):
    path = PLAN.with_name(name + ".json")
    return json.loads(frozen._verified(path, registration()["pins"][str(path)]).read_bytes())


def _hash(array):
    return hashlib.sha256(memoryview(np.ascontiguousarray(array)).cast("B")).hexdigest()


def _marker(path, sha):
    sidecar = path.with_suffix(".json")
    if sidecar.is_symlink() or not sidecar.is_file():
        raise ValueError(f"Missing or redirected marker for {path}")
    marker = json.loads(sidecar.read_bytes())
    if set(marker) != {"sha", "inputs"} or marker["sha"] != sha:
        raise ValueError(f"Different sealed content for {path}")
    return marker["inputs"]


def _packet(path, sha, expected=None):
    if expected is not None and json.dumps(_marker(path, sha), sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError(f"Different row order, clock or provenance for {path}")
    with np.load(frozen._verified(path, sha), allow_pickle=False) as archive:
        if len(archive.files) != len(set(archive.files)):
            raise ValueError("Repeated field in a sealed bank")
        return dict(archive)


def _finite(x, shape):
    if x.shape != shape or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError("Different feature geometry, precision or finite support")
    return x


def source_order(records, split):
    if split not in (DEV, HELD):
        raise ValueError("Unknown speech split")
    owners = {}
    selected = []
    seen = set()
    for i, r in enumerate(records):
        actor = r["speaker"]
        fold = r["fold"]
        if (
            not isinstance(actor, str) or not actor.startswith(r["corpus"] + "_")
            or type(fold) is not int or fold not in range(-1, 5)
            or owners.setdefault(actor, fold) != fold or r["id"] in seen
            or type(r["n_ticks"]) is not int or not 1 <= r["n_ticks"] <= 64
        ):
            raise ValueError("Inconsistent speaker assignment, duplicate ID or invalid tick count")
        seen.add(r["id"])
        if (fold >= 0 if split == DEV else fold == -1 and r["corpus"] == HELD):
            selected.append(i)
    return tuple(selected)


def gather(order, requested, held):
    locations = {index: i for i, index in enumerate(order)}
    if (
        not requested or len(locations) != len(order) or len(set(requested)) != len(requested)
        or not set(requested).issubset(locations) or (held and len(order) != len(requested))
    ):
        raise ValueError("Non-bijective cohort alignment")
    return np.array([locations[i] for i in requested], np.int64)


def held_indices(records):
    indices = data.transfer_indices(records)
    names, second = reference._transfer(records)
    canonical = data.official_names(LEGACY)
    selected = [j for j, name in enumerate(names) if int(name[-6:-4]) in LEGACY]
    chosen = tuple(indices[j] for j in selected)
    if (
        tuple(names[j] for j in selected) != canonical or len(chosen) != 300
        or chosen != tuple(second[j] for j in selected)
        or any(records[i]["speaker"] != f"ravdess_a{name[-6:-4]}" for i, name in zip(chosen, canonical, strict=True))
    ):
        raise ValueError("Held speaker, repetition order or independent manifest mismatch")
    return chosen


def _training_ticks(rows, names):
    split = _ledger("chunk_inputs")
    path = ROOT / "frontend/conv.json"
    conv = json.loads(frozen._verified(path, split["manifest"]).read_bytes())
    if conv["ids"] != names or conv["processed"] != len(names) or len(names) != 7106:
        raise ValueError("Wrong English development order")
    ledger = _ledger("listener_reference_inputs")
    archive = ROOT / "listener_reference/development.npz"
    with np.load(frozen._verified(archive, ledger["sha"]), allow_pickle=False) as z:
        mask, ticks = z["train"], z["ticks"]
    hashes = ledger["inputs"]["arrays"]
    if (
        mask.shape != (12674,) or mask.dtype != np.bool_ or ticks.shape != mask.shape
        or ticks.dtype.kind not in "iu" or _hash(mask) != hashes["train"] or _hash(ticks) != hashes["ticks"]
        or not np.array_equal(mask[:len(rows)], [r["fold"] < 4 for r in rows])
        or mask[:len(rows)].sum() != 5778 or mask[len(rows):].sum() != 4366
    ):
        raise ValueError("Wrong original training mask or listener clocks")
    return ticks[:len(rows)]


def _trajectory(rows, expected):
    names = [r["id"] for r in rows]
    actors = [r["speaker"] for r in rows]
    if (
        expected["n"] != len(names) or expected["speakers"] != len(set(actors))
        or frozen._identity(names) != expected["ids"]
        or frozen._identity(list(zip(names, actors, strict=True))) != expected["order"]
    ):
        raise ValueError("Held reader chronology differs")


@dataclass(frozen=True)
class Layout:
    split: str
    names: list
    ticks: np.ndarray
    positions: np.ndarray
    sources: dict
    fits: dict
    predictions: dict


def layout(records, requested, split):
    order = source_order(records, split)
    rows = [records[i] for i in order]
    names = [r["id"] for r in rows]
    positions = gather(order, requested, split == HELD)
    fits = {k: _ledger(k + "_fit") for k in POOLS}
    predictions = {}
    if split == DEV:
        if len(requested) != 885 or any(records[i]["corpus"] != "cremad" or records[i]["fold"] >= 4 for i in requested):
            raise ValueError("Only the frozen CREMA-D fit rows are allowed")
        ticks = _training_ticks(rows, names)
        sources = {k: _ledger(k + "_inputs") for k in POOLS}
        population = 12674
    else:
        predictions = {k: _ledger(k + "_predictions") for k in POOLS}
        pins = registration()["pins"]
        trajectory = predictions[SPEAKER]["trajectory"][HELD]
        _trajectory(rows, trajectory)
        if trajectory["ids"] != registration()["population"]["held_trajectory"]:
            raise ValueError("Unregistered transfer inventory")
        for family, report in predictions.items():
            field = "development" if family == SPEAKER else "fit"
            if (
                report["trajectory"][HELD] != trajectory
                or report[field] != pins[str(PLAN.with_name(family + "_fit.json"))]
            ):
                raise ValueError("Inconsistent test inventory or frozen head selection")
        ticks = np.array([r["n_ticks"] for r in rows], np.int32)
        sources = {k: v["sources"][HELD] for k, v in predictions.items()}
        population = 300
    base, wave, deep = (sources[k] for k in (SPEAKER, WAVE, DEEP))
    if (
        not np.array_equal(ticks, [r["n_ticks"] for r in rows])
        or base["inputs"]["domain"] != split or wave["original"] != base
        or any(source["rows"] != population for source in sources.values())
        or deep["inputs"]["chain"] != wave["parts"]["wf"]["inputs"]
        or any(branch["inputs"]["reference"] != base["inputs"] for branch in wave["parts"].values())
    ):
        raise ValueError("Different clocks or unlinked cache ledgers")
    return Layout(split, names, ticks, positions, sources, fits, predictions)


def _bases(fits):
    mask = _ledger("listener_reference_inputs")["inputs"]["arrays"]["train"]
    bases = {}
    for name, width in WIDTHS.items():
        versions = {
            k: fit["metadata"]["projection"][name] for k, fit in fits.items()
            if name in fit["metadata"]["projection"]
        }
        if len(set(versions.values())) != 1:
            raise ValueError("Different learned axes for a shared layer")
        family = next(k for k in POOLS if k in versions)
        fingerprint = versions[family]
        path = POOLS[family] / ("basis" if family == SPEAKER else "pca") / (name + ".npz")
        marker = _marker(path, fingerprint)
        stamp = {k: v for k, v in fits[family]["metadata"].items() if k != "projection"}
        source = stamp | {"input": name} if family == SPEAKER else {"source": stamp | {"view": name}}
        field = "data" if family == SPEAKER else "training"
        required = source | {"rank": RANK, "mask": mask}
        if marker != required | {field: marker[field]} or len(bytes.fromhex(marker[field])) != 32:
            raise ValueError("Wrong speaker projection source or training mask")
        bases[name] = frozen._basis(path, fingerprint, width)
    return bases


def _context(layout):
    path = CHUNK / layout.split / "adapted.npz"
    origin = layout.sources[SPEAKER]["inputs"]["original"]
    frozen._verified(path.with_suffix(".json"), origin["evidence"])
    meta = _marker(path, origin["branch"])
    blocks = meta.pop("blocks")
    if (
        meta["split"] != layout.split or meta["device"] != "cpu" or meta["branch"] != "adapted"
        or meta["block"] != 128 or len(blocks) != len(layout.sources[SPEAKER]["parts"])
    ):
        raise ValueError("Unexpected emotion2vec-base source")
    return path, origin["branch"], meta, blocks


def _chunk(layout, offset, meta, block):
    names = layout.names[offset:offset + 128]
    n = len(names)
    details = meta | {
        "start": offset, "n": n, "group": 0, "ids": frozen._identity(names),
        "ticks": _hash(layout.ticks[offset:offset + n]),
    }
    original = CHUNK / layout.split / "parts/adapted" / f"0.{offset:05d}.npz"
    raw = _packet(original, block["sha"], details)
    if set(raw) != {"values", "hash"} or raw["hash"].tobytes().hex() != block["frames"]:
        raise ValueError("Different stem or final-layer source")
    source = layout.sources[SPEAKER]
    earlier = POOLS[SPEAKER] / layout.split / f"{offset:05d}.npz"
    marker = source["inputs"] | {"start": offset, "rows": n, "block": block}
    values = _packet(earlier, source["parts"][offset // 128], marker)
    if set(values) != {"early", "middle"}:
        raise ValueError("Missing emotion2vec-base layers")
    return {k: _finite(v, (n, 1536)) for k, v in (values | {"final": raw["values"]}).items()}


def _taps(layout, offset):
    ids = layout.names[offset:offset + STEP]
    n = len(ids)
    marker = {"group": 0, "offset": offset, "ticks": layout.ticks[offset:offset + n].tolist()}
    filename = f"{offset:05d}.npz"
    values = {}
    for branch, keys in (
        ("wf", {"wf4", "wf8", "wf12", "wf16"}),
        ("raw", {"raw4", "raw8", "raw16"}),
        ("deep", {"wf8", "wf16", "pair20", "pair24", "acted20", "acted24", "aligned20", "aligned24"}),
    ):
        if branch == "deep":
            source = layout.sources[DEEP]
            path = POOLS[DEEP] / layout.split / filename
            column = "ids"
        else:
            source = layout.sources[WAVE]["parts"][branch]
            path = POOLS[WAVE] / layout.split / branch / filename
            column = "rows"
        stamp = source["inputs"] | marker | {column: frozen._identity(ids)}
        layer = _packet(path, source["parts"][filename], stamp)
        if set(layer) != keys or any(not np.array_equal(layer[k], values[k]) for k in layer.keys() & values.keys()):
            raise ValueError("Changed WavLM layer inventory or shared lower layers")
        values.update({k: _finite(v, (n, 2048)) for k, v in layer.items() if k in WIDTHS})
    return values


def _blocks(layout):
    origin = layout.sources[SPEAKER]
    stamp, count = origin["inputs"], origin["rows"]
    path, file_hash, meta, blocks = _context(layout)
    small = ROOT / "listener_reference" / layout.split / "guided_medium232.npz"
    wide = ROOT / "innovation/listener" / layout.split / "wide_delta.npz"
    with (
        frozen._anchor(small, stamp["anchored"], count, 640) as anchor,
        frozen._anchor(wide, stamp["second"]["wide_delta"], count, 1280) as composite,
        frozen._anchor(path, file_hash, count, 1536) as final,
    ):
        for block in np.unique(layout.positions // 128).tolist():
            start = 128 * block
            context = _chunk(layout, start, meta, blocks[block])
            for offset in (start, start + STEP):
                take = np.flatnonzero((layout.positions >= offset) & (layout.positions < offset + STEP))
                if not len(take):
                    continue
                n = min(STEP, len(layout.names) - offset)
                lo = offset - start
                views = {key: value[lo:lo + n] for key, value in context.items()}
                base = anchor(offset, n)
                joined = composite(offset, n).reshape(n, 2, 2, 320)
                if (
                    not np.array_equal(views["final"], final(offset, n))
                    or not np.array_equal(base, joined[:, :, 0].reshape(n, 640))
                ):
                    raise ValueError("Mismatched anchor or final layer")
                views["small"] = base
                views["wide_delta"] = joined[:, :, 1].reshape(n, 640)
                views.update(_taps(layout, offset))
                yield take, layout.positions[take] - offset, views


def distinct(fingerprints, exclude):
    if (
        fingerprints.dtype != np.uint8 or fingerprints.ndim != 2 or fingerprints.shape[1] != 32
        or not len(fingerprints) or len({bytes(row) for row in fingerprints}) != len(fingerprints)
        or {bytes(row) for row in fingerprints}.intersection(bytes(row) for row in exclude)
    ):
        raise ValueError("Repeated combined speech features within or across populations")


def recover(layout, exclude=()):
    bases = _bases(layout.fits)
    count = len(layout.positions)
    views = {k: np.full((count, RANK), np.nan, np.float32) for k in WIDTHS}
    fingerprints = np.empty((count, 32), np.uint8)
    hashes = {k: hashlib.sha256() for k in WIDTHS}
    seen = np.zeros(count, bool)
    for take, local, raw in _blocks(layout):
        if raw.keys() != WIDTHS.keys() or seen[take].any():
            raise ValueError("Changed speech views or repeated target rows")
        seen[take] = True
        for name, width in WIDTHS.items():
            x = _finite(raw[name], (len(raw["small"]), width))
            if layout.split == HELD:
                hashes[name].update(np.ascontiguousarray(x))
            views[name][take] = frozen._project(bases[name], x[local])
        for dst, src in zip(take, local, strict=True):
            h = hashlib.sha256()
            for name in WIDTHS:
                h.update(raw[name][src].tobytes())
            fingerprints[dst] = np.frombuffer(h.digest(), np.uint8)
    if not seen.all() or not all(np.isfinite(x).all() for x in views.values()):
        raise ValueError("Missing or invalid projected clips")
    if layout.split == HELD:
        for family, source in layout.sources.items():
            expected = source["arrays" if family == SPEAKER else "hashes"]
            if any(hashes[k].hexdigest() != expected[k] for k in hashes.keys() & expected.keys()):
                raise ValueError("Held pooled array digest differs")
    distinct(fingerprints, exclude)
    return views, fingerprints


def check_logits(predicted, locked, positions):
    n = len(positions)
    _finite(predicted, (3, n, 8))
    _finite(locked, (3, 4, 4, n, 8))
    if not np.array_equal(np.sort(positions), np.arange(n)):
        raise ValueError("Held logits require all clips exactly once")
    empty = locked[:, 2]
    if not np.array_equal(empty, np.broadcast_to(empty[:, :1], empty.shape)):
        raise ValueError("Empty-history predictions depend on the history permutation")
    direct = empty[:, 0, positions]
    error = float(np.max(np.abs(predicted - direct)))
    if error > 5e-5 or not np.array_equal(predicted.mean(0).argmax(1), direct.mean(0).argmax(1)):
        raise ValueError("Recomputed logits or decisions differ from the frozen reader")
    return error


def _reader(layout, family, arm, features, names):
    fit = layout.fits[family]
    record = fit["models"][arm]
    cases = record["cases"][0]
    if record["selected"] != 0 or tuple(c["seed"] for c in cases) != SEEDS:
        raise ValueError("Unexpected reader projection or seed ordering")
    x = np.stack([features[k] for k in names], axis=1)
    scores = []
    for case in cases:
        seed = case["seed"]
        path = POOLS[family] / "heads" / f"{arm}.0.{seed}.npz"
        meta = fit["metadata"] | {"arm": arm, "power": 0, "seed": seed}
        if family != SPEAKER:
            meta["views"] = names
        state = _packet(path, case["file"], meta)
        scale = case["inverse_temperature"]
        if (
            not 0.25 <= scale <= 3 or float(state["inverse_temperature"]) != scale
            or any(a.dtype.kind != "f" or not np.isfinite(a).all() for a in state.values())
        ):
            raise ValueError("Invalid head or calibration")
        scores.append(frozen._empty_logits(state, x) * np.float32(scale))
    return _finite(np.stack(scores), (3, len(x), 8))


def listener_logits(layout, features):
    design = registration()["design"]
    output, parity = {}, {}
    for family, arms in design["readers"].items():
        plan = _ledger(family + "_plan")
        config = plan["training" if family == SPEAKER else "selection"]
        if (config["rank"], config["names"][2], config["exponents"][0]) != (192, "empty", 0):
            raise ValueError("Different speaker readout contract")
        for arm in arms:
            names = plan["views"][arm]
            if names != design["bundles"][arm] * (5 if arm == "small" else 1):
                raise ValueError("Different acoustic input order")
            scores = _reader(layout, family, arm, features, names)
            if layout.split == HELD:
                ledger = layout.predictions[family]
                record = ledger["arrays"][arm][HELD]
                folder = "predictions" if family == DEEP else "prediction"
                path = POOLS[family] / folder / f"{arm}.{HELD}.npz"
                stamp = {k: v for k, v in ledger.items() if k not in ("arrays", "sources")}
                field = "arrays" if family == SPEAKER else "views"
                bank = layout.sources[family]["arrays" if family == SPEAKER else "hashes"]
                packet = _packet(path, record["sha"], stamp | {"domain": HELD, "arm": arm, field: bank})
                if set(packet) != {"logits"} or list(packet["logits"].shape) != record["shape"]:
                    raise ValueError("Invalid stored listener prediction")
                parity[arm] = check_logits(scores, packet["logits"], layout.positions)
            output[arm] = scores.mean(0, dtype=np.float32)
    return output, parity
