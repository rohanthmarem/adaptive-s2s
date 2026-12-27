import json
from dataclasses import dataclass
from pathlib import Path

import action_transfer_contour as contour
import action_transfer_draft as draft
import action_transfer_readout as readout
import action_transfer_support as support
import action_transfer_value as v
import numpy as np
from action_transfer_icsi import digest
from action_transfer_replay import TRACE_FRAMES
from action_transfer_stage import CACHE, atomic, audio_path, fold, identifier
from action_transfer_stream import FRAME_MS, HISTORY, ON

FOLDER = CACHE / "value"
LOCK = FOLDER / "train_lock.json"
MODELS = FOLDER / "weights.npz"
ARMS = v.TRAIN["arms"]
BLOCKS = tuple(dict.fromkeys(part for parts in ARMS.values() for part in parts))
WIDTH = v.TRAIN["landmarks"]
RIDGE = v.TRAIN["ridge"]
CHUNK = 256


def past_windows(trace, keys):
    ends = keys[:, 1] // FRAME_MS
    offsets = ends[:, None] + np.arange(-TRACE_FRAMES, 0)
    if np.any(keys[:, 1] % FRAME_MS) or np.any(ends > trace.shape[1]) or np.any(ends < draft.QUIET + 4):
        raise ValueError("Gate outside trace")
    return np.where(offsets >= 0, trace[keys[:, 0, None], np.maximum(0, offsets)], 0)


def acoustic(clock, strength, past, frames=None):
    if (
        clock.shape != (len(past), 16)
        or strength.shape != (len(past), 3)
        or past.shape != (len(clock), TRACE_FRAMES)
        or np.any(past > 200)
        or np.any(past[:, -draft.QUIET :] >= ON)
        or np.any(past[:, -draft.QUIET - 1] < contour.OFF)
    ):
        raise ValueError("Incomplete turn context")
    keys = np.column_stack([np.arange(len(clock)), np.full(len(clock), TRACE_FRAMES * FRAME_MS)])
    rhythm = contour.rhythm(past, keys, clock)
    binary = (past[:, :HISTORY] >= ON).astype(np.float32)
    level = past.astype(np.float32) / 200
    voiced = level[:, :HISTORY]
    duration = [
        clock[:, [0, 1, 4, 7, 10, 13]],
        rhythm[:, [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20]],
    ]
    envelope = [
        clock[:, [2, 3, 5, 6, 8, 9, 11, 12, 14, 15]],
        rhythm[:, [5, 11, 13, 15, 17, 19]],
        strength[:, 1:],
        level[:, -draft.QUIET :],
    ]
    for size in (4, 8, 16, 32, 64, HISTORY):
        active, cells = binary[:, -size:], voiced[:, -size:]
        peaks = cells.max(axis=1)
        duration.extend((active.mean(1), np.abs(np.diff(active, axis=1)).mean(axis=1)))
        envelope.extend((cells.mean(1), cells.std(1), peaks, strength[:, 2] - peaks))
    for end in (4, 8, 12, 16, 20, 24):
        phase = voiced[:, -end : None if end == 4 else 4 - end]
        envelope.extend((phase.mean(axis=1), phase.max(axis=1)))
    result = {
        "duration": np.column_stack(duration).astype(np.float32),
        "envelope": np.column_stack(envelope).astype(np.float32),
    }
    if frames is not None:
        if frames.shape != (len(clock), contour.T, 42):
            raise ValueError("Wrong frame shape")
        result["raw"] = np.hstack([draft.pool(frames, 4), contour.edge(frames, clock)]).astype(np.float32)
    return result


def units(pool):
    if pool.ndim != 2 or pool.shape[1] != 1280 or not np.isfinite(pool).all():
        raise ValueError("Expected the registered unit232 pool")
    mean, deviation, four, last = np.split(pool, 4, axis=1)
    return np.hstack([mean, deviation, (four - mean) * 30 / 26, (last - four) * 4 / 3]).astype(np.float32)


def versions():
    paths = [
        Path(__file__),
        Path(v.__file__),
        v.PROTOCOL,
        Path(__file__).with_name("action_transfer_value_study.py"),
    ]
    return {p.name: digest(p) for p in paths} | contour.fingerprints() | support.provenance()


def feature_path(part, name):
    if part not in ("train", "dev") or name not in BLOCKS:
        raise ValueError("Unreleased data")
    return FOLDER / f"{part}-{name}.npy"


def cache_ledger(part, expected, phases, stream):
    grouped = sorted({r["source"] for r in phases.rows})
    turn_counts = np.zeros(len(grouped), int)
    source, resume, seen, censored = [], [], [], []
    grade = np.full(phases.report["gates"], -1, int)
    observed = 0
    size = 0
    signatures = []
    keys = []
    activity = []
    annotation_counts = {}
    anchors = set()
    for row, ids, ix in zip(phases.rows, phases.clip_ids, phases.selections, strict=True):
        if fold(row["clip"]) != part:
            raise ValueError("Wrong session")
        labels = json.loads(audio_path(row).with_suffix(".labels").read_text())
        spans = labels["spans"]
        r = grouped.index(row["source"])
        turn_counts[r] += sum(x[4] == "complete" for x in spans)
        for item in spans:
            annotation_counts[item[4]] = annotation_counts.get(item[4], 0) + 1
        n = len(ids)
        raw_path = draft.cache_path(row, "raw")
        encoded_path = draft.cache_path(row, "unit232")
        signatures.append(digest(encoded_path))
        with np.load(raw_path, allow_pickle=False) as raw, np.load(encoded_path, allow_pickle=False) as z:
            if z["signature"].item() != draft.stamp(row, "unit232", digest(raw_path)) or not np.array_equal(
                ids, z["ids"]
            ):
                raise ValueError("Stale unit232 input")
            if not n:
                continue
            trace = raw["trace"]
            clock = raw["timing"]
            strength = support.trigger_strength(clock, trace, ids)
            data = acoustic(clock, strength, past_windows(trace, ids), raw["frames"])
            data["unit"] = units(z["ordered"])
            data["last"] = z["ordered"][:, -320:]
            data["shuffled"] = units(z["shuffled"])
            stream(size, data)
        for ch, cut in ids[ix].tolist():
            hit = [
                i
                for i, x in enumerate(spans)
                if x[2] == ch and abs(x[1] - (cut - v.SILENCE_MS)) <= draft.SPEC["action"]["end_tolerance_ms"]
            ]
            if len(hit) != 1 or (row["audio"], hit[0]) in anchors:
                raise ValueError("Repeated human reference or changed alignment")
            anchors.add((row["audio"], hit[0]))
        for ch, cut in ids.tolist():
            onset, available = v.observe(trace[ch], cut)
            resume.append(onset)
            seen.append(available)
            censored.append(cut + readout.HORIZON > labels["samples"] * 1000 // labels["rate"])
            source.append(r)
            keys.append([row["audio"], ch, cut])
            activity.append(
                any(
                    x[2] == ch and x[0] < cut + v.HORIZON and x[1] > cut and x[4] != "unlabeled"
                    for x in spans
                )
            )
        grade[size + ix] = phases.safe[observed : observed + len(ix)]
        size += n
        observed += len(ix)
    if (
        size != expected["gates"]
        or observed != expected["scored"]
        or len(anchors) != observed
        or identifier(signatures) != expected["feature_digests"]["unit232"]
        or np.count_nonzero(grade == 1) != expected["safe"]
        or np.count_nonzero(grade == 0) != expected["unsafe"]
    ):
        raise ValueError("Incomplete observation ledger")
    tape = v.Tape(
        grade, np.asarray(resume), np.asarray(seen), np.asarray(source), turn_counts, np.asarray(censored)
    )
    if int(tape.censored.sum()) != expected["excluded"]["right_censored"]:
        raise ValueError("Changed right-censored population")
    return (
        tape,
        {
            "source_digest": identifier(grouped),
            "all_gate_digest": identifier(keys),
            "labels_sha256": expected["label_digest"],
            "raw_sha256": expected["feature_digests"]["raw"],
            "unit_sha256": identifier(signatures),
            "annotations": annotation_counts,
            "data": tape.summary(),
        },
        np.asarray(activity),
    )


def prepare(part):
    if part not in ("train", "dev"):
        raise ValueError("Unavailable partition")
    expected = v.pinned("action_transfer_draft_dev")["development"][part]
    phases = readout.decisions(part)
    for k in ("decision_digest", "label_digest", "gates", "scored", "safe", "sources"):
        if phases.report[k] != expected[k]:
            raise ValueError("Changed decision population")
    if phases.report["feature_digests"]["raw"] != expected["feature_digests"]["raw"]:
        raise ValueError("Changed front end")

    def save(start, batch):
        for name in BLOCKS:
            x = batch[name]
            if not np.isfinite(x).all():
                raise ValueError("Nonfinite feature")
            path = feature_path(part, name)
            if not start:
                matrix = np.lib.format.open_memmap(
                    path, mode="w+", dtype=np.float32, shape=(expected["gates"], x.shape[1])
                )
            else:
                matrix = np.load(path, mmap_mode="r+", allow_pickle=False)
            matrix[start : start + len(x)] = x
            del matrix

    tape, report, activity = cache_ledger(part, expected, phases, save)
    report["features"] = {name: digest(feature_path(part, name)) for name in BLOCKS}
    ledger = FOLDER / f"{part}.npz"
    draft.save(ledger, report["all_gate_digest"], **vars(tape), activity=activity)
    report.update(code=versions(), tape_sha256=digest(ledger))
    atomic(FOLDER / f"{part}.json", report)
    return report


def replay_set(part):
    if part not in ("train", "dev"):
        raise ValueError("Unavailable partition")
    report = json.loads((FOLDER / f"{part}.json").read_text())
    ledger = FOLDER / f"{part}.npz"
    if report["code"] != versions() or digest(ledger) != report["tape_sha256"]:
        raise ValueError("Changed observation tape")
    for name in BLOCKS:
        if digest(feature_path(part, name)) != report["features"][name]:
            raise ValueError("Changed observation features")
    with np.load(ledger, allow_pickle=False) as z:
        if z["signature"].item() != report["all_gate_digest"]:
            raise ValueError("Wrong tape")
        tape = v.Tape(**{k: z[k] for k in v.Tape.__annotations__})
        activity = z["activity"]
    if tape.summary() != report["data"] or activity.shape != tape.grade.shape:
        raise ValueError("Changed population")
    return tape, report, activity


def kernel(x, anchors):
    dot = x @ anchors.T
    norm = np.einsum("ij,ij->i", x, x)[:, None] + np.einsum("ij,ij->i", anchors, anchors)[None, :]
    return dot + np.exp(np.minimum(dot - 0.5 * norm, 0))


@dataclass(frozen=True)
class Layer:
    mean: np.ndarray
    scale: np.ndarray
    anchors: np.ndarray
    projection: np.ndarray

    @classmethod
    def fit(cls, features, idx, landmarks):
        if not np.isin(landmarks, idx).all():
            raise ValueError("Out-of-fold landmark")
        mu, second = np.zeros((2, features.shape[1]))
        for start in range(0, len(idx), CHUNK):
            sample = features[idx[start : start + CHUNK]].astype(float)
            mu += sample.sum(0)
            second += np.einsum("ij,ij->j", sample, sample)
        mu /= len(idx)
        sd = np.sqrt(np.maximum(second / len(idx) - mu**2, 1e-8))
        mean = mu.astype(np.float32)
        scale = sd.astype(np.float32)
        reference = cls.normalize(features[landmarks], mean, scale)
        square = kernel(reference, reference).astype(float)
        chol = np.linalg.cholesky(square + np.eye(len(square)) * 1e-4)
        projection = np.linalg.solve(chol, np.eye(len(chol))).T.astype(np.float32)
        return cls(mean, scale, reference, projection)

    @staticmethod
    def normalize(x, mu, scale):
        z = np.clip((x - mu) / scale, -5.0, 5.0)
        return z / np.float32(np.sqrt(z.shape[1]))

    def transform(self, x):
        if x.ndim != 2 or x.shape[1] != len(self.mean) or not np.isfinite(x).all():
            raise ValueError("Wrong feature shape or nonfinite input")
        return kernel(self.normalize(x, self.mean, self.scale), self.anchors) @ self.projection

    def save(self, key):
        return {f"{key}_{k}": x for k, x in vars(self).items()}

    @classmethod
    def load(cls, name, arrays):
        return cls(**{k: arrays[f"{name}_{k}"] for k in cls.__annotations__})


def matrix(part, n, *, fitting=None, layers=None, seed=None, required=BLOCKS):
    if (fitting is None) == (layers is None):
        raise ValueError("Expected training rows or frozen layers")
    if fitting is not None:
        landmarks = np.random.default_rng(seed).choice(fitting, WIDTH, replace=False)
        layers = {}
    x = np.empty((n, len(required) * WIDTH), np.float32)
    for j, name in enumerate(required):
        block = np.load(feature_path(part, name), allow_pickle=False, mmap_mode="r")
        if len(block) != n:
            raise ValueError("Wrong feature count")
        if fitting is not None:
            layers[name] = Layer.fit(block, fitting, landmarks)
        for a in range(0, n, CHUNK):
            x[a : a + CHUNK, j * WIDTH : (j + 1) * WIDTH] = layers[name].transform(block[a : a + CHUNK])
        del block
    return x, layers


def design_columns(arm):
    return np.concatenate([np.arange(WIDTH) + BLOCKS.index(name) * WIDTH for name in ARMS[arm]])


def coefficients(x, fit, y, arms, regularization):
    width = x.shape[1]
    gram = np.zeros((width, width))
    rhs = np.zeros((width, v.K + 3))
    x_mean = np.zeros(width)
    y_mean = np.zeros(v.K + 3)
    for a in range(0, len(fit), CHUNK):
        at = fit[a : a + CHUNK]
        chunk = x[at]
        target = np.eye(v.K + 3)[y[at]]
        gram += chunk.T @ chunk
        rhs += chunk.T @ target
        x_mean += chunk.sum(axis=0, dtype=float)
        y_mean += target.sum(axis=0)
    x_mean /= len(fit)
    y_mean /= len(fit)
    gram -= len(fit) * np.outer(x_mean, x_mean)
    rhs -= len(fit) * np.outer(x_mean, y_mean)
    for arm in arms:
        columns = design_columns(arm)
        g = gram[np.ix_(columns, columns)]
        for ridge in regularization[arm]:
            weight = np.linalg.solve(g + np.eye(len(g)) * len(fit) * ridge, rhs[columns])
            bias = y_mean - x_mean[columns] @ weight
            yield arm, ridge, weight, bias


def expectation(inputs, weight, bias, returns):
    motion = np.maximum(inputs @ weight + bias, 0.002)
    prob = motion / motion.sum(axis=1, keepdims=True)
    return np.stack([prob @ component for component in returns])


def folds(tape):
    source_ids = np.arange(len(tape.turns))
    rng = np.random.default_rng(v.TRAIN["seed"])
    assignments = rng.permutation(source_ids) % v.TRAIN["folds"]
    return assignments[tape.source]


def crossfit(tape, service):
    assignment = folds(tape)
    n = len(tape.grade)
    predictions = {(arm, reg): np.full((3, n, v.K), np.nan, dtype=np.float32) for arm in ARMS for reg in RIDGE}
    fit_options = {key: RIDGE for key in ARMS}
    for group in range(v.TRAIN["folds"]):
        inside = np.flatnonzero((assignment != group) & ~tape.censored)
        outside = np.flatnonzero(assignment == group)
        if set(tape.source[inside]) & set(tape.source[outside]):
            raise ValueError("Source leak")
        returns = v.payoffs(tape, inside, service)
        x, layers = matrix("train", n, fitting=inside, seed=v.TRAIN["seed"] + group)
        for arm, reg, weight, bias in coefficients(x, inside, tape.outcomes(), ARMS, fit_options):
            inputs = x[np.ix_(outside, design_columns(arm))]
            predictions[arm, reg][:, outside] = expectation(inputs, weight, bias, returns)
        del x, layers, inputs
        print("fold", group + 1, len(outside), flush=True)
    if any(not np.isfinite(x).all() for x in predictions.values()):
        raise ValueError("Incomplete cross-fitting")
    return predictions, identifier(assignment.tolist())


def choose(tape, service, predictions):
    totals = tape.totals().sum(axis=0)
    grid = {}
    winners = {}
    for arm in ARMS:
        candidates = []
        for reg in RIDGE:
            values = predictions.pop((arm, reg)).astype(float)
            for price in v.TRAIN["penalty_ms"]:
                for schedule in v.TRAIN["schedules"]:
                    scores = v.priorities(values, price, schedule == "staged")
                    curve = v.Frontier.build(scores, tape, service)
                    threshold, stats = curve.operating_point(totals)
                    candidates.append(
                        {
                            "ridge": reg,
                            "price_ms": price,
                            "schedule": schedule,
                            "threshold": threshold,
                            "oof": v.describe(stats, int(totals[0])),
                        }
                    )
        grid[arm] = candidates

        def rank(choice):
            result = choice["oof"]
            return result["saved_ms"], -result["worker_ms"], -result["canceled"]

        best = max(candidates, key=rank)
        winners[arm] = dict(best)
        for phase in v.TRAIN["schedules"]:
            alt = next(
                row
                for row in candidates
                if row["ridge"] == best["ridge"]
                and row["price_ms"] == best["price_ms"]
                and row["schedule"] == phase
            )
            winners[arm][phase + "_threshold"] = alt["threshold"]
    return winners, grid


def refit(tape, service, winners, signature):
    idx = np.flatnonzero(~tape.censored)
    x, layers = matrix("train", len(tape.grade), fitting=idx, seed=v.TRAIN["seed"] + v.TRAIN["folds"])
    arrays = {"returns": np.stack(v.payoffs(tape, idx, service))}
    for name, layer in layers.items():
        arrays.update(layer.save(name))
    options = {arm: [winners[arm]["ridge"]] for arm in ARMS}
    for name, _, weight, bias in coefficients(x, idx, tape.outcomes(), ARMS, options):
        arrays[name + "_weight"] = weight
        arrays[name + "_bias"] = bias
    draft.save(MODELS, signature, **arrays)


def locked(expected):
    if not expected or digest(LOCK) != expected:
        raise ValueError("Wrong training lock")
    item = json.loads(LOCK.read_text())
    if item["code"] != versions() or item["weights"] != digest(MODELS):
        raise ValueError("Changed model or inputs")
    return item


@dataclass(frozen=True)
class Planner:
    arm: str
    rule: dict
    layers: dict
    weight: np.ndarray
    bias: np.ndarray
    returns: np.ndarray

    @classmethod
    def load(cls, expected, arm="unit"):
        item = locked(expected)
        if arm not in ARMS or arm == "shuffled":
            raise ValueError("Unsupported live features")
        with np.load(MODELS, allow_pickle=False) as z:
            if z["signature"].item() != item["inputs"]["all_gate_digest"]:
                raise ValueError("Mismatched source weights")
            layers = {name: Layer.load(name, z) for name in ARMS[arm]}
            return cls(
                arm, item["selection"][arm], layers, z[arm + "_weight"], z[arm + "_bias"], z["returns"]
            )

    def begin(self, event, frames=None, pool=None):
        history = np.frombuffer(event.history, dtype=np.uint8)
        if (
            not draft.QUIET + 4 <= len(history) <= TRACE_FRAMES
            or event.cut_ms % FRAME_MS
            or len(history) != min(TRACE_FRAMES, event.cut_ms // FRAME_MS)
        ):
            raise ValueError("Expected a bounded causal trigger")
        past = np.zeros((1, TRACE_FRAMES), np.uint8)
        past[0, -len(history) :] = history
        needs_raw = "raw" in self.layers
        if needs_raw and frames is None:
            raise ValueError("Missing acoustic window")
        data = acoustic(
            event.timing[None, :],
            event.strength[None, :],
            past,
            np.asarray(frames, dtype=np.float32)[None, ...] if needs_raw else None,
        )
        if self.arm in {"unit", "last"}:
            x = np.asarray(pool, dtype=np.float32)[None, ...]
            data["unit"] = units(x)
            data["last"] = x[:, -320:]
        features = np.hstack([layer.transform(data[name]) for name, layer in self.layers.items()])
        values = expectation(features, self.weight, self.bias, self.returns)
        scores = v.priorities(values, self.rule["price_ms"], self.rule["schedule"] == "staged")
        return v.PrivateDraft(scores[0], self.rule["threshold"])
