from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

if __name__ == "__main__":
    for env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[env] = "1"

import numpy as np

from scripts import v6_tone_memory_fit as fit
from scripts import v6_tone_memory_inputs as inputs
from scripts.v6_cache import digest
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed, write_once


PRED = fit.PLAN.with_name("tone_memory_predictions.json")
ARTIFACT = inputs.ROOT / "tone_memory_capture" / "predictions.npz"
CFG = fit.SPEC["capture"]
PANELS = CFG["panels"]
ARMS = CFG["arms"]
FIELDS = ("margins", "available")


def _join(held, name):
    grid = inputs.local_join(held, name)
    if set(grid) != {"text", "audio", "words_swapped", "slots"}:
        raise ValueError("Blind replay cannot consume labels")
    slots = grid["slots"]
    num = len(grid["audio"])
    if (
        slots.shape != (len(held.inventory.actors), PANELS[name], 21, 2, 2)
        or any(a.dtype != np.int64 for a in grid.values())
        or (slots < -1).any() or not np.array_equal(slots[..., 0] < 0, slots[..., 1] < 0)
        or not np.array_equal(np.sort(slots[slots >= 0]), np.arange(num))
        or not num
    ):
        raise ValueError("Expected complete paired slot mapping")
    for k, size in (
        ("text", inputs.data.COUNTS[name]),
        ("words_swapped", inputs.data.COUNTS[name]),
        ("audio", len(held.inventory.probes)),
    ):
        if grid[k].shape != (num,) or grid[k].min() < 0 or grid[k].max() >= size:
            raise ValueError("Invalid prompt or recording index")
    expected = np.full(slots.shape[1:-1], -1, np.int64)
    for i, item in enumerate(inputs.data.panel(name)):
        expected[item.block, item.history, item.side] = i
    probes = {r.key: i for i, r in enumerate(held.inventory.probes)}
    for a, actor in enumerate(held.inventory.actors):
        for s, script in enumerate(inputs.data.HELD):
            for v, voice in enumerate(inputs.data.VOICES):
                index = probes.get((actor, script, voice))
                rows = slots[a, :, :, s, v]
                if index is None:
                    if (rows != -1).any():
                        raise ValueError("Unobserved recording in pair grid")
                elif (
                    (rows < 0).any() or (grid["audio"][rows] != index).any()
                    or not np.array_equal(grid["text"][rows], expected[:, :, s])
                    or not np.array_equal(grid["words_swapped"][rows], expected[:, :, 1 - s])
                ):
                    raise ValueError("Wrong actor, topic, delivery or history in blind join")
    return grid


def _predict(model, readout, hidden, join, index, x, mask, disabled):
    import torch

    slots = join["slots"]
    present = slots >= 0
    order = slots[present]
    text = torch.from_numpy(join[index][order])
    recordings = torch.from_numpy(join["audio"][order])
    values = torch.from_numpy(x)
    valid = torch.from_numpy(mask)
    available = present.copy()
    if not disabled:
        available[present] = mask[join["audio"][order]]
    result = np.zeros(slots.shape, np.float32)
    outputs = []
    for start in range(0, len(order), CFG["batch"]):
        section = slice(start, start + CFG["batch"])
        j = recordings[section]
        h, audio, active = hidden[text[section]], values[j], valid[j]
        pad = CFG["batch"] - len(j)
        if pad:
            h = torch.nn.functional.pad(h, (0, 0, 0, pad))
            audio = torch.nn.functional.pad(audio, (0, 0, 0, 0, 0, pad))
            active = torch.nn.functional.pad(active, (0, pad), value=False)
        updated = model(h, audio, active, enabled=not disabled)
        if disabled and updated is not h:
            raise ValueError("Disabled adapter touched text states")
        margin = readout(updated)[:len(j)]
        if not torch.isfinite(margin).all():
            raise FloatingPointError("Nonfinite blind margin")
        outputs.append(margin.numpy())
    result[present] = np.concatenate(outputs)
    result[~available] = 0
    return result, available


def replay(pack, training, held, load):
    import torch
    from inkling_duplex.tone_memory import ToneAdapter

    fit.validate_export(pack)
    if (
        training.inventory.split != "development" or held.inventory.split != "cremad"
        or not set(training.inventory.actors).isdisjoint(held.inventory.actors)
        or torch.get_num_threads() != 1
    ):
        raise ValueError("Expected disjoint held actors and one CPU thread")
    joins = {p: _join(held, p) for p in PANELS}
    grids = {p: {} for p in PANELS}
    hidden = {p: torch.tensor(pack[p], device="cpu") for p in PANELS}
    readout = fit.Readout(pack)
    audio = {name: fit.acoustic(held, name, training) for name in sorted({r[1] for r in ARMS.values()})}
    for trained in fit.ARMS:
        controls = {k: r for k, r in ARMS.items() if r[0] == trained}
        for seed in fit.SEEDS:
            model = load(trained, seed)
            if (
                type(model) is not ToneAdapter or model.training
                or any(v.requires_grad or v.device.type != "cpu" for v in model.parameters())
            ):
                raise ValueError("Expected a frozen local adapter for blind replay")
            before = fit.fingerprint(fit.state_arrays(model))
            with torch.no_grad():
                for panel, join in joins.items():
                    for control, (_, view, prompt) in controls.items():
                        m, valid = _predict(
                            model, readout, hidden[panel], join, prompt, *audio[view], view == "off",
                        )
                        item = grids[panel].setdefault(control, {"margins": [], "available": valid})
                        if not np.array_equal(item["available"], valid):
                            raise ValueError("Availability varies with seed")
                        item["margins"].append(m)
            if before != fit.fingerprint(fit.state_arrays(model)):
                raise ValueError("Adapter changed during blind replay")
    for controls in grids.values():
        for item in controls.values():
            item["margins"] = np.stack(item["margins"])
    validate(grids, len(held.inventory.actors))
    return grids, {p: fit.fingerprint(j) for p, j in joins.items()}


def _audit(controls):
    base = controls["absolute"]
    seen = base["available"]
    presence = seen[:, :1, :1, :, :1]
    if not np.array_equal(seen, np.broadcast_to(presence, seen.shape)):
        raise ValueError("A missing probe must affect the entire matched pair")
    for name in ("constant", "constant_fit", "neutral", "exchange", "words_swapped", "off", "shuffled"):
        if not np.array_equal(controls[name]["available"], seen):
            raise ValueError("Control changed eligible matched pairs")
    if not np.array_equal(base["margins"][..., ::-1], controls["exchange"]["margins"]):
        raise ValueError("Acoustic exchange failed to reproduce the opposite voice")
    for name in ("constant", "constant_fit", "neutral", "off", "prior_only"):
        x = controls[name]["margins"]
        if not np.array_equal(x[..., 0], x[..., 1]):
            raise ValueError("A no-current-voice control depends on delivery")
    off = controls["off"]["margins"]
    if not np.array_equal(off, np.broadcast_to(off[:1], off.shape)):
        raise ValueError("Disabled action margins changed between seeds")
    for name in ("foreign_relative", "relative_foreign"):
        if not np.array_equal(controls[name]["available"], controls["relative"]["available"]):
            raise ValueError("Mismatched speaker reference coverage")
    both = seen & seen[..., ::-1, :]
    if not np.array_equal(controls["other_words"]["available"], both):
        raise ValueError("Wrong script donor coverage")
    paired = controls["words_swapped"]["margins"][..., ::-1, :]
    if not np.array_equal(controls["other_words"]["margins"][:, both], paired[:, both]):
        raise ValueError("Audio and text script substitutions disagree")
    for side in range(2):
        actors = np.flatnonzero(presence[:, 0, 0, side, 0])
        matched = controls["other_actor"]
        valid = seen[..., side, :] & (len(actors) > 1)
        if not np.array_equal(matched["available"][..., side, :], valid):
            raise ValueError("Wrong speaker donor coverage")
        if len(actors) > 1:
            expected = np.take(base["margins"][..., side, :], np.roll(actors, -1), axis=1)
            actual = np.take(matched["margins"][..., side, :], actors, axis=1)
            if not np.array_equal(actual, expected):
                raise ValueError("Speaker intervention changed the script or requested voice")


def validate(grids, actors=18):
    if set(grids) != set(PANELS) or not actors:
        raise ValueError("Expected both held panels")
    for panel, controls in grids.items():
        if set(controls) != set(ARMS):
            raise ValueError("Missing or unexpected control")
        shape = (actors, PANELS[panel], 21, 2, 2)
        for item in controls.values():
            if set(item) != set(FIELDS) or any(type(v) is not np.ndarray for v in item.values()):
                raise ValueError("Only numeric margins and availability are permitted")
            x, ok = item["margins"], item["available"]
            if (
                x.dtype != np.float32 or x.shape != (len(fit.SEEDS), *shape)
                or ok.dtype != np.bool_ or ok.shape != shape or not np.isfinite(x).all()
                or x[:, ~ok].any()
                or not np.array_equal(ok, np.broadcast_to(ok[:, :1, :1], ok.shape))
            ):
                raise ValueError("Unexpected margin, mask or seed grid")
        for item in controls.values():
            if (item["available"] & ~controls["absolute"]["available"]).any():
                raise ValueError("Missing recording counted as available")
        _audit(controls)
    for arm in ARMS:
        first = grids["p45"][arm]["available"]
        second = grids["novel"][arm]["available"]
        if not np.array_equal(np.broadcast_to(first, second.shape), second):
            raise ValueError("Paraphrases changed acoustic availability")


def fields():
    return {
        f"{panel}__{name}__{field}": (panel, name, field)
        for panel in PANELS for name in ARMS for field in FIELDS
    }


def summary(grids):
    return {
        p: {
            "slots": rows["absolute"]["available"].size,
            "available": {k: int(item["available"].sum()) for k, item in rows.items()},
        }
        for p, rows in grids.items()
    }


def signature():
    return {
        "study": "P49",
        "fit": sha(fit.FIT),
        "capture": sha(Path("scripts/v6_tone_memory_capture.py")),
        "protocol": sha(fit.PLAN),
    }


def generate(source, record):
    started = time.perf_counter()
    pack = fit.exported()
    bound = record["binding"]
    train = bound["training"]
    if fit.fingerprint(pack) != train["export_arrays"]:
        raise ValueError("Changed Qwen states")
    training = inputs.load_bank("development")
    if fit.bank_hash(training) != train["bank"]:
        raise ValueError("Different training anchors for controls")
    held = inputs.load_bank("cremad")
    if len(held.inventory.actors) != CFG["axes"]["actor"]:
        raise ValueError("Different held cohort")

    def load(name, seed):
        row = record["jobs"][name][fit.SEEDS.index(seed)]
        state, check = fit.read_job(name, seed, bound, row["sha"])
        if check != row:
            raise ValueError("Changed adapter receipt")
        return fit.restore(state)

    grids, joins = replay(pack, training, held, load)
    arrays = {k: grids[p][name][f] for k, (p, name, f) in fields().items()}
    proof = {
        "source": source, "held_bank": fit.bank_hash(held), "joins": joins,
        "held_coverage": held.coverage(), "panels": summary(grids), "arrays": fit.fingerprint(arrays),
        "seconds": time.perf_counter() - started, "process_peak_rss_bytes": fit.rss(),
    }
    if signature() != source or fit.bank_hash(training) != train["bank"] or fit.fingerprint(pack) != train["export_arrays"]:
        raise ValueError("Changed frozen inputs during replay")
    fit.save_once(ARTIFACT, arrays, proof)


def read(source, expected=None):
    layout = fields()
    arrays, record, value = fit.saved(ARTIFACT, layout, expected)
    grids = {p: {k: {} for k in ARMS} for p in PANELS}
    for k, (p, name, f) in layout.items():
        grids[p][name][f] = arrays[k]
    validate(grids)
    clips = int(grids["p45"]["absolute"]["available"][:, 0, 0].sum())
    if (
        record["source"] != source or record["arrays"] != fit.fingerprint(arrays)
        or record["panels"] != summary(grids) or set(record["joins"]) != set(PANELS)
        or record["held_coverage"]["actors"] != CFG["axes"]["actor"]
        or not clips or record["held_coverage"]["probes"] != clips
        or record["process_peak_rss_bytes"] <= 0 or not 0 < record["seconds"] < float("inf")
    ):
        raise ValueError("Inconsistent blind replay receipt")
    return record | {"sha": value}, grids


def frozen():
    registered = committed(PRED)
    fit.frozen()
    proof, grids = read(signature(), registered["sha"])
    if proof != registered:
        raise ValueError("Changed P49 predictions")
    return grids


def main(argv=None):
    cli = argparse.ArgumentParser()
    stage = cli.add_mutually_exclusive_group(required=True)
    stage.add_argument("--capture", action="store_true")
    stage.add_argument("--verify", action="store_true")
    args = cli.parse_args(argv)
    if args.verify:
        frozen()
        print("verified", digest(PRED))
        return
    if PRED.exists() or PRED.is_symlink():
        raise FileExistsError("P49 predictions already sealed")
    record = fit.frozen()
    source = signature()
    if not ARTIFACT.exists():
        fit.cpu()
        generate(source, record)
    proof, _ = read(source)
    write_once(PRED, proof)
    print("sealed", digest(PRED), proof["seconds"], proof["process_peak_rss_bytes"])


if __name__ == "__main__":
    main()
