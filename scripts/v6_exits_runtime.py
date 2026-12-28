import argparse
import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.v6_cache import digest

DESIGN = Path("experiments/encoder_v6/exits_runtime_plan.json")
PLAN = json.loads(DESIGN.read_bytes())
ARMS = tuple(PLAN["arms"])
SEED = PLAN["deployment_seed"]
BENCH = PLAN["benchmark"]
LOCK = DESIGN.with_name("exits_runtime_dev.json")
TEST = DESIGN.with_name("exits_runtime_test.json")
ROOT = Path("out/encoder_v6/exits_runtime")


def blocks(n):
    size = BENCH["block_size"]
    cycles = BENCH["cycle_count"]
    if len(ARMS) != 6 or len(set(ARMS)) != 6 or n != 6 * cycles * size:
        raise ValueError("Whole cycles of six encoder conditions required")
    order = np.array([0, 1, 5, 2, 4, 3])
    rng = np.random.default_rng(BENCH["order_seed"])
    files = rng.permutation(n).reshape(cycles, 6, size)
    for cycle in files:
        names = rng.permutation(ARMS)
        for indices, offset in zip(cycle, rng.permutation(6), strict=True):
            yield indices.tolist(), names[(order + offset) % 6].tolist()


def lengths(rows):
    counts = [r["n_ticks"] for r in rows]
    if (
        Counter(r["corpus"] for r in rows) != PLAN["cohorts"]
        or any(type(t) is not int or t <= 0 for t in counts)
        or sum(counts) != PLAN["ticks"]
        or len({(r["corpus"], r["id"]) for r in rows}) != len(rows)
    ):
        raise ValueError("Different English test cohort")
    return counts


def location(name):
    if name not in ARMS:
        raise ValueError("Unregistered condition")
    if name == "mixed.matched":
        return f"{name}.{SEED}", None
    prefix, depth = name.rsplit(".", 1)
    return f"{prefix}.{SEED}", int(depth)


def rejoin(rows, ids, arrays):
    if set(arrays) != set(ids) or set(ids) != set(PLAN["cohorts"]):
        raise ValueError("Expected predictions for both English corpora")
    result = np.full((len(rows), 8), np.nan)
    for domain, x in arrays.items():
        indices = [i for i, r in enumerate(rows) if r["corpus"] == domain]
        if (
            not indices
            or [rows[i]["id"] for i in indices] != ids[domain]
            or x.shape != (len(indices), 8)
        ):
            raise ValueError("Wrong order or number of files")
        result[indices] = x
    if not np.isfinite(result).all():
        raise ValueError("Non-finite or incomplete forecasts")
    return result


def gates(time, stats, comparison):
    criteria = PLAN["passes"]
    return {
        "speed": time["interval"][1] <= criteria["upper_time_ratio"],
        "deadline": stats["tick_ms"]["max"] <= criteria["max_worst_tick_ms"],
        "listener_ce": comparison["source_risk"]["ci"][1]
        <= criteria["max_listener_ce_upper_equal"],
        **{
            domain: comparison[domain]["majority_accuracy"]["value"]
            >= criteria["majority_floor_each_point"]
            for domain in PLAN["cohorts"]
        },
    }


def protocol():
    from scripts import v6_exits_report as exits
    from scripts import v6_listener_predict as prior
    from scripts.v6_rav_ratings_data import committed

    if committed(DESIGN) != PLAN or (PLAN["samples_per_tick"], PLAN["sample_rate"]) != (
        1280,
        16000,
    ):
        raise ValueError("Timing registration changed")
    paths = [
        DESIGN,
        prior.train.DEV,
        exits.run.lock("continued"),
        exits.run.lock("wide"),
        Path(__file__),
        Path(exits.__file__),
        Path(prior.__file__),
    ]
    paths.extend(
        Path("scripts", name + ".py")
        for name in (
            "v6_depth_runtime",
            "v6_transfer_runtime",
            "v6_affect_depth_score",
            "v6_rav_ratings_runtime",
            "v6_rav_ratings_score",
            "export_v6",
            "v6_evaluate",
        )
    )
    paths.extend(
        Path("src/adaptive_s2s", name + ".py")
        for name in (
            "affect_runtime",
            "affect_onnx",
            "causal_prosody",
            "streaming_affect",
            "affect_exits",
        )
    )
    return {str(p.resolve().relative_to(Path.cwd())): digest(p) for p in paths}


def checkpoint(name, raw):
    import torch

    from adaptive_s2s.affect_exits import truncate
    from scripts import v6_exits_report as exits
    from scripts import v6_listener_predict as prior

    selected, depth = location(name)
    if depth is None:
        root, _, runs = prior.manifest()
        state = prior.snapshot(root, selected, runs)
        full = prior.train.fit.network(state).requires_grad_(False).eval()
        expected = prior.forecast(full, state["calibration"], raw)
    else:
        root, runs = exits.sources(name.split(".")[0])
        full, calibration = exits.load(root, selected, runs[selected])
        expected = exits.forecast(full, calibration, raw)[depth]
        source = torch.load(root / (selected + ".pt"), map_location="cpu", weights_only=True)
        state = truncate(source, depth) | {"calibration": calibration[depth]}
    return state, expected, runs[selected]["weights"]


def differences(ref, actor, listener):
    from scripts.v6_transfer_runtime import changes

    return {"actor": changes(ref["actor"], actor), "listener": changes(ref["listener"], listener)}


def preview(name, folder):
    import torch

    from adaptive_s2s.affect_runtime import AffectRuntime
    from adaptive_s2s.causal_prosody import extract_causal_frames
    from scripts import export_v6
    from scripts import v6_depth_runtime as clock
    from scripts.v6_rav_ratings_runtime import development

    audio = [clock.waveform(r) for r in development()]
    counts = [len(x) for x in audio]
    checks = PLAN["prepare"]
    if len(counts) != checks["development_files"] or sum(counts) != checks["development_ticks"]:
        raise ValueError("Different development recordings")
    raw = {
        "ticks": np.asarray(counts),
        "frames": np.concatenate([extract_causal_frames(x.reshape(-1))[0] for x in audio]),
    }
    state, expected, sha = checkpoint(name, raw)
    original = AffectRuntime.from_checkpoint(state)
    layers = len(original.model.layers)
    params = sum(p.numel() for p in original.model.parameters())
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "encoder.pt"
        torch.save(state, path)
        export_v6.export(path, folder)
    del state
    record = {"model": name, "weights": sha, "layers": layers, "parameters": params}
    for mode, model in (("float32", original), ("int8", AffectRuntime.load(folder))):
        player = clock.Playback(model, counts)
        player.play(range(len(audio)), audio)
        difference = differences(expected, player.actor, player.live)
        if mode == "float32" and any(
            row["worst_probability_error"] > checks["tolerance"] for row in difference.values()
        ):
            raise ValueError(f"Float streaming disagrees with undivided parent: {difference}")
        record[mode] = {"timing": player.summary(), "deviation": difference}
    files = clock.identities(folder)
    return record | {"files": files, "bytes": sum((folder / key).stat().st_size for key in files)}


def check_artifact(name, folder, record, pins):
    from scripts import v6_depth_runtime as clock

    if (
        record["inputs"] != pins
        or record["model"] != name
        or record["files"] != clock.identities(folder)
        or record["bytes"] != sum((folder / key).stat().st_size for key in record["files"])
        or record["layers"] != (location(name)[1] or 9)
    ):
        raise ValueError("Unexpected runtime bundle")
    for mode in ("float32", "int8"):
        check = record[mode]["timing"]
        if (
            check["files"] != PLAN["prepare"]["development_files"]
            or check["ticks"] != PLAN["prepare"]["development_ticks"]
        ):
            raise ValueError("Incomplete calibration replay")


def prepare():
    from scripts.v6_exits_report import sources
    from scripts.v6_listener_predict import manifest
    from scripts.v6_rav_ratings_data import write_once

    if LOCK.exists():
        raise FileExistsError(LOCK)
    pins = protocol()
    manifest()
    for parent in ("continued", "wide"):
        sources(parent)
    ROOT.mkdir(parents=True, exist_ok=True)
    records = {}
    for name in ARMS:
        folder = ROOT / name
        if not folder.exists():
            with tempfile.TemporaryDirectory(dir=ROOT) as temp:
                bundle = Path(temp) / "graph"
                candidate = preview(name, bundle) | {"inputs": pins}
                check_artifact(name, bundle, candidate, pins)
                write_once(bundle / "dev.json", candidate)
                shutil.move(bundle, folder)
        record = json.loads((folder / "dev.json").read_bytes())
        check_artifact(name, folder, record, pins)
        records[name] = record
        print(name, record["bytes"], record["int8"]["deviation"]["listener"], flush=True)
    write_once(LOCK, {"models": records, "inputs": pins})


def frozen():
    from scripts.v6_rav_ratings_data import committed

    lock = committed(LOCK)
    pins = protocol()
    if lock["inputs"] != pins or set(lock["models"]) != set(ARMS):
        raise ValueError("Changed timing protocol")
    for name, record in lock["models"].items():
        check_artifact(name, ROOT / name, record, pins)
    return lock


def references(rows):
    from scripts import v6_exits_report as exits
    from scripts import v6_listener_inputs as inputs
    from scripts import v6_listener_predict as prior
    from scripts.v6_rav_ratings_data import committed

    receipts = {"mixed": prior.verified(), **{p: exits.verified(p) for p in ("continued", "wide")}}
    ids = {k: [r["id"] for r in rows if r["corpus"] == k] for k in PLAN["cohorts"]}
    panel = committed(inputs.LOCK)
    if any(inputs.italy.key(v) != panel[k]["inputs"]["rows"] for k, v in ids.items()):
        raise ValueError("Changed reference recording order")
    result = {}
    for name in ARMS:
        selected, depth = location(name)
        key = selected if depth is None else exits.expanded(selected, depth)
        entry = receipts[name.split(".")[0]]
        home = prior.train.ROOT if depth is None else exits.run.ROOT
        folder = home / entry["job"] / "held" / key
        arrays = {"actor": {}, "listener": {}}
        for domain in ids:
            path = folder / (domain + ".npz")
            if digest(path) != entry["models"][key][domain]:
                raise ValueError("Changed float reference")
            with np.load(path, allow_pickle=False) as z:
                for field, readings in arrays.items():
                    readings[domain] = z[field]
        result[name] = {field: rejoin(rows, ids, a) for field, a in arrays.items()}
    return result


CAPTURE = DESIGN.with_name("exits_runtime_capture.json")


def stamp():
    from scripts import v6_exits_report as exits
    from scripts import v6_listener_predict as prior

    return {
        path.name: digest(path)
        for path in [
            LOCK,
            prior.LOCK,
            exits.prediction_lock("wide"),
            exits.prediction_lock("continued"),
        ]
    }


def schedule_id(schedule):
    import hashlib

    return hashlib.sha256(json.dumps(schedule, separators=(",", ":")).encode()).hexdigest()


def capture():
    from adaptive_s2s.affect_runtime import AffectRuntime
    from scripts import v6_depth_runtime as clock
    from scripts import v6_rav_ratings_score as rav
    from scripts.v6_rav_ratings_data import write_once
    from scripts.v6_rav_ratings_runtime import development

    folder = ROOT / "playback"
    if CAPTURE.exists() or folder.exists():
        raise FileExistsError("Streaming evaluation already started")
    frozen()
    rows = rav.held()
    counts = lengths(rows)
    references(rows)
    schedule = list(blocks(len(rows)))
    info = {"dependencies": stamp(), "order": schedule_id(schedule)}
    players = {name: clock.Playback(AffectRuntime.load(ROOT / name), counts) for name in ARMS}
    sample = clock.waveform(development()[0])
    for player in players.values():
        clock.replay(player.model, sample)
    folder.mkdir()
    write_once(folder / "begin.json", info)
    for k, (indices, order) in enumerate(schedule, 1):
        audio = [clock.waveform(rows[i]) for i in indices]
        for name in order:
            players[name].play(indices, audio)
        if k % 18 == 0 or k == len(schedule):
            print(k, round(sum(sum(x.costs) for x in players.values()) / 1000, 2), flush=True)
    files = {}
    for name, player in players.items():
        path = folder / (name + ".npz")
        player.summary()
        np.savez(
            path,
            actor=player.actor,
            live=player.live,
            times=player.times,
            ends=player.ends,
            costs=player.costs,
            wall=player.wall,
        )
        files[name] = digest(path)
    write_once(CAPTURE, info | {"files": files})


def load_playback(counts):
    from scripts import v6_depth_runtime as clock
    from scripts.v6_rav_ratings_data import committed

    folder = ROOT / "playback"
    receipt = committed(CAPTURE)
    schedule = list(blocks(len(counts)))
    info = {"dependencies": stamp(), "order": schedule_id(schedule)}
    if (
        receipt != info | {"files": receipt["files"]}
        or set(receipt["files"]) != set(ARMS)
        or json.loads((folder / "begin.json").read_bytes()) != info
    ):
        raise ValueError("Timing provenance changed")
    readings = {}
    for name, sha in receipt["files"].items():
        path = folder / (name + ".npz")
        if digest(path) != sha:
            raise ValueError("Changed timing observations")
        player = clock.Playback(None, counts)
        with np.load(path, allow_pickle=False) as z:
            sizes = {
                "actor": (len(counts), 8),
                "live": (len(counts), 8),
                "times": (sum(counts),),
                "ends": (len(counts),),
                "costs": (len(schedule),),
                "wall": (len(schedule),),
            }
            if set(z.files) != sizes.keys():
                raise ValueError("Incomplete timing fields")
            for field, shape in sizes.items():
                x = z[field]
                if x.shape != shape or not np.isfinite(x).all():
                    raise ValueError("Malformed playback arrays")
                setattr(player, field, x if x.ndim == 2 else x.tolist())
        cursor = offset = 0
        for (indices, _), total, wall in zip(schedule, player.costs, player.wall, strict=True):
            end = cursor + sum(counts[i] for i in indices)
            finish = offset + len(indices)
            block = sum(player.times[cursor:end]) + sum(player.ends[offset:finish])
            if not np.isclose(total, block, rtol=1e-9, atol=1e-7) or wall < total or total <= 0:
                raise ValueError("Inconsistent per-block timing")
            cursor, offset = end, finish
        player.summary()
        readings[name] = player
    return readings


def score():
    from scripts import v6_affect_depth_score as grading
    from scripts import v6_depth_runtime as clock
    from scripts import v6_rav_ratings_score as rav
    from scripts.v6_rav_ratings_data import write_once

    frozen()
    rows = rav.held()
    readings = load_playback(lengths(rows))
    expected = references(rows)
    cohorts, _ = grading.populations()
    cohorts = {k: cohorts[k] for k in PLAN["cohorts"]}
    summaries = {}
    outcomes = {}
    for name, player in readings.items():
        reference = expected[name]
        stats = {
            "timing": player.summary(),
            "drift": differences(reference, player.actor, player.live),
        }
        for key, actor, live in (
            (name, player.actor, player.live),
            (name + ".reference", reference["actor"], reference["listener"]),
        ):
            outcomes[key] = {
                domain: grading.measure(
                    actor[pop.select], live[pop.select], pop.votes, pop.y, pop.majority
                )
                for domain, pop in cohorts.items()
            }
            if key == name:
                for domain, result in outcomes[key].items():
                    stats[domain] = {metric: float(np.nanmean(x)) for metric, x in result.items()}
        summaries[name] = stats
    contrasts = [PLAN["primary"], *PLAN["secondary"]]
    ratios = {
        a + "-" + b: clock.relative(readings[a].costs, readings[b].costs) for a, b in contrasts
    }
    pairs = grading.comparisons(
        contrasts + [(name, name + ".reference") for name in ARMS], outcomes, cohorts
    )
    key = "-".join(PLAN["primary"])
    checks = gates(ratios[key], summaries[PLAN["primary"][0]]["timing"], pairs[key])
    write_once(
        TEST,
        {
            "models": summaries,
            "capture": digest(CAPTURE),
            "ratios": ratios,
            "paired": pairs,
            "gates": checks,
            "passes": all(checks.values()),
        },
    )
    print(ratios[key], pairs[key]["source_risk"], checks)


if __name__ == "__main__":
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("preview", "prepare", "capture", "score"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage == "preview":
        for name in ARMS[:2]:
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp) / "dev"
                record = preview(name, folder) | {"inputs": {}}
                check_artifact(name, folder, record, {})
                print(name, record["layers"], record["int8"]["deviation"], flush=True)
    elif args.stage == "prepare":
        prepare()
    elif args.stage == "capture":
        with torch.inference_mode():
            capture()
    else:
        score()
