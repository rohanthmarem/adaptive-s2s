import argparse
import itertools
import json
import math
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from adaptive_s2s.affect_depth import TAPS, DepthReader
from adaptive_s2s.affect_runtime import AffectRuntime, load_model
from scripts import v6_affect_depth as trial
from scripts import v6_transfer_runtime as runtime
from scripts.v6_cache import digest

ARMS = ("guided_medium232.last", "wide.last", "wide.middle")
ROOT = trial.ROOT / "runtime"
LOCK = trial.EXP / "depth_runtime_dev.json"
TEST = trial.EXP / "depth_runtime_test.json"
BLOCK = 8
SEED = 716891


def package(state, heads, view, calibration):
    if view not in TAPS or set(calibration) != {"temperature", "bias", "listener_weight"}:
        raise ValueError("Expected a single depth and a fitted calibration")
    source = load_model(state)
    prefix = DepthReader(source, view)
    layers = len(prefix.layers)
    source.layers = prefix.layers
    source.pool.adapter = None
    with torch.no_grad():
        for param in source.pool.score.parameters():
            param.zero_()
        source.pool.output.reset_parameters()
        for name, module in (("actor", source.head), ("listener", source.listener)):
            for field in ("weight", "bias"):
                value = torch.from_numpy(heads[f"{view}.{name}.{field}"])
                original = getattr(module[-1], field)
                if (
                    value.shape != original.shape
                    or value.dtype != original.dtype
                    or not torch.isfinite(value).all()
                ):
                    raise ValueError("Invalid selected head")
                original.copy_(value)
    config = state["config"] | {"layers": layers, "pool_width": 0}
    if not math.isfinite(calibration["temperature"]) or not calibration["temperature"] > 0:
        raise ValueError("Invalid temperature")
    AffectRuntime(source, calibration)
    return {"config": config, "weights": source.state_dict(), "calibration": calibration}


def blocks(n, size, seed):
    orders = list(itertools.permutations(ARMS))
    if n < 1 or size < 1 or n % (size * len(orders)):
        raise ValueError("Require whole counterbalanced groups")
    random = np.random.default_rng(seed)
    groups = random.permutation(n).reshape(-1, len(orders), size)
    for group in groups:
        for indices, position in zip(group, random.permutation(len(orders)), strict=True):
            yield indices, orders[position]


def relative(a, b):
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    period = math.factorial(len(ARMS))
    if (
        x.ndim != 1
        or x.shape != y.shape
        or x.size < period
        or x.size % period
        or not np.isfinite([x, y]).all()
        or min(x.min(), y.min()) <= 0
    ):
        raise ValueError("Expected paired whole timing groups")
    total = np.stack([x, y]).reshape(2, -1, period).sum(axis=2)
    n = total.shape[1]
    weights = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=10000)
    left, right = total @ weights.T
    return {
        "ratio": float(x.sum() / y.sum()),
        "interval": np.quantile(left / right, [0.025, 0.975]).tolist(),
        "groups": n,
        "blocks_faster": int((x < y).sum()),
        "blocks": len(x),
    }


def checkpoint(name):
    arm, view = name.split(".")
    dev = trial.votes.committed(trial.DEV)[arm]
    weights = trial.ROOT / arm / "heads.npz"
    selection = dev["selection"]
    record = selection["grid"][selection["selected"][view]]
    if (
        digest(weights) != dev["heads"]
        or any(dev[k] != v for k, v in trial.stamp(arm).items())
        or trial.choose(selection["grid"]) != selection["selected"]
        or record["view"] != view
        or (view == "middle" and selection["selected"]["exit"] != selection["selected"][view])
    ):
        raise ValueError("Unverified depth or development selection")
    parent = torch.load(trial.release.pinned(arm), map_location="cpu", weights_only=True)
    with np.load(weights, allow_pickle=False) as z:
        return package(parent, z, view, record["calibration"])


def metadata():
    files = (
        Path(__file__),
        trial.DEV,
        trial.PREDICTIONS,
        trial.EXP / "runtime_wide.json",
        Path("scripts/export_v6.py"),
        Path("src/adaptive_s2s/affect_runtime.py"),
        Path("src/adaptive_s2s/affect_onnx.py"),
        Path("src/adaptive_s2s/streaming_affect.py"),
        Path("scripts/v6_transfer_runtime.py"),
        Path("scripts/v6_affect_depth_score.py"),
    )
    return {str(path): digest(path) for path in files}


def identities(folder):
    return {name: digest(folder / name) for name in ("ticks.onnx", "readout.pt")}


def waveform(row):
    from train_causal_v4 import _load_audio_16k

    x = _load_audio_16k(Path(row["path"]))
    n = row["n_ticks"]
    if n < 1 or len(x) // 1280 != n or x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Unexpected waveform clock")
    return x[: n * 1280].reshape(n, 1280)


def replay(model, audio):
    stream = model.stream()
    times = []
    for piece in audio:
        start = time.perf_counter_ns()
        stream.push(piece)
        times.append((time.perf_counter_ns() - start) * 1e-6)
    start = time.perf_counter_ns()
    values = np.asarray(list(stream.predict(len(audio))["probs"].values()), dtype=float)
    final = (time.perf_counter_ns() - start) * 1e-6
    if (
        not np.all(values > 0)
        or not np.isclose(values.sum(), 1.0)
        or len(values) != 8
        or len(stream.segments) != len(audio)
    ):
        raise ValueError("Invalid streaming output")
    hidden = torch.cat(stream.segments, 1)
    mask = torch.ones(hidden.shape[:2], dtype=torch.bool)
    actor = model.model.head(model.model.pool(hidden, mask))[0].numpy()
    return actor, np.log(values), times, final


class Playback:
    def __init__(self, model, counts):
        self.model = model
        self.counts = counts
        self.actor = np.full((len(counts), 8), np.nan, dtype=np.float32)
        self.live = np.full((len(counts), 8), np.nan)
        self.times = []
        self.ends = []
        self.costs = []
        self.wall = []

    def play(self, indices, audios):
        total = 0
        start = time.perf_counter()
        for i, audio in zip(indices, audios, strict=True):
            if len(audio) != self.counts[i] or not np.isnan(self.actor[i]).all():
                raise ValueError("Repeated or length-mismatched sample")
            self.actor[i], self.live[i], times, final = replay(self.model, audio)
            self.times.extend(times)
            self.ends.append(final)
            total += sum(times) + final
        self.costs.append(total)
        self.wall.append((time.perf_counter() - start) * 1000)

    def summary(self):
        if not np.isfinite(self.live).all() or not np.isfinite(self.actor).all():
            raise ValueError("Incomplete replay")
        return runtime.tick_report(self.times, self.ends, self.counts) | {
            "push_and_predict_s": float(sum(self.costs) / 1000),
            "with_actor_audit_s": float(sum(self.wall) / 1000),
        }


@torch.inference_mode()
def preview(rows, name, bundle):
    from adaptive_s2s.causal_prosody import extract_causal_frames
    from scripts import export_v6

    state = checkpoint(name)
    bundle.mkdir(parents=True)
    arm, view = name.split(".")
    parent = AffectRuntime.from_checkpoint(state)
    if view == "last":
        folder = trial.release.WORK / arm / "graph"
        existing = folder / "ticks.onnx"
        reference = trial.votes.committed(trial.EXP / "runtime_wide.json")["models"][arm]
        if reference["files"]["graph/ticks.onnx"] != digest(existing):
            raise ValueError("Full graph differs from the measured release")
        shutil.copyfile(existing, bundle / "ticks.onnx")
        readout = {
            key: getattr(parent.model, key).state_dict() for key in ("pool", "head", "listener")
        }
        readout.update(config=state["config"], calibration=state["calibration"], layered_cache=True)
        torch.save(readout, bundle / "readout.pt")
    else:
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint_path = Path(tmp) / "encoder.pt"
            torch.save(state, checkpoint_path)
            export_v6.export(checkpoint_path, bundle)
    del state
    model = AffectRuntime.load(bundle)
    evidence = trial.reader(arm)
    samples = [waveform(row) for row in rows]
    counts = [len(x) for x in samples]
    result = {}
    actors = []
    live = []
    for key, net in (("fp32", parent), ("int8", model)):
        replay(net, samples[0])
        measurement = Playback(net, counts)
        measurement.play(range(len(rows)), samples)
        result[key] = measurement.summary()
        actors.append(measurement.actor)
        live.append(measurement.live)
    errors = []
    for sample in samples:
        audio = sample.reshape(-1)
        inputs, _, _ = extract_causal_frames(audio)
        frames = torch.as_tensor(inputs, dtype=torch.float32)[None]
        reference = evidence(frames)[0][view]
        actual = torch.cat(parent.stream().complete(audio).segments, dim=1)
        torch.testing.assert_close(actual, reference, atol=3e-5, rtol=3e-5)
        errors.append(float((actual - reference).abs().max()))
    files = identities(bundle)
    return result | {
        "model": name,
        "files": files,
        "layers": len(parent.model.layers),
        "parameters": sum(p.numel() for p in parent.model.parameters()),
        "bytes": sum((bundle / f).stat().st_size for f in files),
        "fp32_prefix_max_error": max(errors),
        "actor": runtime.changes(*actors),
        "listener": runtime.changes(*live),
    }


def prepare():

    from scripts.v6_rav_ratings_runtime import development

    trial.check()
    rows = development()
    records = {}
    if LOCK.exists():
        raise FileExistsError(LOCK)
    ROOT.mkdir(exist_ok=True, parents=True)
    for name in ARMS:
        folder = ROOT / name
        if folder.exists():
            result = json.loads((folder / "dev.json").read_bytes())
        else:
            with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
                source = Path(tmp) / "bundle"
                result = preview(rows, name, source) | {"inputs": metadata()}
                trial.votes.write_once(source / "dev.json", result)
                shutil.move(source, folder)
        if (
            result["inputs"] != metadata()
            or result["files"] != identities(folder)
            or result["model"] != name
            or result["int8"]["files"] != 32
            or result["fp32"]["ticks"] != result["int8"]["ticks"]
        ):
            raise ValueError("Changed depth runtime preparation")
        print(name, result["int8"]["ticks"], result["listener"], flush=True)
        records[name] = result
    trial.votes.write_once(
        LOCK, {"models": records, "seed": SEED, "per_block": BLOCK, "inputs": metadata()}
    )


def replay_models(lock):
    if (
        lock["inputs"] != metadata()
        or lock["per_block"] != BLOCK
        or lock["seed"] != SEED
        or set(lock["models"]) != set(ARMS)
    ):
        raise ValueError("Timing protocol changed")
    models = {}
    for name in ARMS:
        bundle = ROOT / name
        if lock["models"][name]["files"] != identities(bundle):
            raise ValueError("Unexpected graph")
        models[name] = AffectRuntime.load(bundle)
    return models


def report(observed):
    from scripts import v6_affect_depth_score as score

    expected = trial.votes.committed(trial.PREDICTIONS)
    cohorts, _ = score.populations()
    source = {k: cohorts[k] for k in ("cremad", "ravdess")}
    aggregate = {}
    outcomes = {}
    timing = {}
    for name, record in observed.items():
        arm, view = name.split(".")
        path = trial.ROOT / arm / "source.npz"
        if digest(path) != expected["arrays"][arm + "/source.npz"]:
            raise ValueError("Source reference changed")
        with np.load(path, allow_pickle=False) as z:
            reference = [z[view + "." + k] for k in ("actor", "live")]
        compact = [record.actor, record.live]
        current = aggregate[name] = {
            "timing": record.summary(),
            "drift_from_archived_features": {
                key: runtime.changes(a, b)
                for key, a, b in zip(("actor", "listener"), reference, compact, strict=True)
            },
        }
        for label, (actor, live) in [(name, compact), (name + ".reference", reference)]:
            values = outcomes[label] = {}
            for domain, pop in source.items():
                values[domain] = score.measure(
                    actor[pop.select], live[pop.select], pop.votes, pop.y, pop.majority
                )
            if label == name:
                for domain, scores in values.items():
                    current[domain] = {key: float(np.nanmean(v)) for key, v in scores.items()}
                current["risk"] = float(np.mean([current[k]["listener_ce"] for k in source]))
    small, full, exit_name = ARMS
    contrasts = [(exit_name, full), (exit_name, small), (full, small)]
    for arm, reference in contrasts:
        timing[arm + "-" + reference] = relative(observed[arm].costs, observed[reference].costs)
    comparisons = score.comparisons(
        contrasts + [(key, key + ".reference") for key in ARMS], outcomes, source
    )
    return {
        "inputs": digest(LOCK),
        "scope": "offline_sequential_80ms_stream_repeated_english_test",
        "inclusive": "causal_features_cache_tick_and_endpoint_listener_exclusive_of_io",
        "reference": "archived_half_inputs_batched_float_model",
        "timing": "paired_total_push_and_predict_ratio_bootstrap_whole_6_order_cycles",
        "models": aggregate,
        "ratios": timing,
        "paired": comparisons,
    }


@torch.inference_mode()
def evaluate():
    from scripts import v6_rav_ratings_score as rav
    from scripts.v6_rav_ratings_runtime import development

    if TEST.exists():
        raise FileExistsError(TEST)
    trial.check()
    lock = trial.votes.committed(LOCK)
    models = replay_models(lock)
    rows = rav.held()
    if trial.votes.committed(trial.PREDICTIONS)["ids"] != digest(trial.votes.META):
        raise ValueError("Held audio rows changed")
    counts = [r["n_ticks"] for r in rows]
    readings = {k: Playback(model, counts) for k, model in models.items()}
    warm = waveform(development()[0])
    for model in models.values():
        replay(model, warm)
    for k, (indices, order) in enumerate(blocks(len(rows), BLOCK, SEED), 1):
        audio = [waveform(rows[i]) for i in indices]
        for name in order:
            readings[name].play(indices, audio)
        if k % 24 == 0:
            print(
                k * BLOCK,
                round(sum(sum(record.costs) for record in readings.values()) / 1000, 2),
                flush=True,
            )
    observations = report(readings)
    trial.votes.write_once(TEST, observations)
    print(observations["ratios"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "replay"))
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    else:
        evaluate()
