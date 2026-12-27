import argparse
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from adaptive_s2s.focus_cue import FocusCue
from adaptive_s2s.word_focus import FEATURES as TIMING
from adaptive_s2s.word_focus import (
    WordFocus,
    encoder_digest,
    overlaps,
)
from scripts.v6_cache import cached, digest, save
from scripts.v6_libri_data import CFG
from scripts.v6_libri_features import FEATURES, WORK, encoded, group, inventory
from scripts.v6_libri_score import affine, moment, spans
from scripts.v6_listener_calibrate import (
    CONFIG,
    DESIGN,
    budgets,
    fitted_timing,
    folds,
    replay_by_fold,
    split_stats,
    threshold,
)
from scripts.v6_listener_focus import FIT, LOCK, PRIMARY, scores, without


def observed(names, table, lengths):
    keep = []
    for name, length in zip(names, lengths, strict=True):
        if length < 4 or length % 4:
            raise ValueError("Invalid tick length")
        times = [(50 * a, 50 * b) for _, a, b in table[name]["words"]]
        keep.append(overlaps(times, max(0, length // 4 - FIT["lag"]), 4).any(1))
    return np.concatenate(keep)


@dataclass
class Dataset:
    readers: list[str]
    load: Callable

    def data(self, reader):
        x, valid, y, lengths = self.load(reader)
        if (
            x.ndim != 2
            or len(x) != len(valid)
            or valid.shape != y.shape
            or y.shape != (len(x),)
            or valid.dtype != bool
            or not valid.any()
            or not np.isfinite(x).all()
            or not np.all((y >= 0) & (y <= 1))
            or x.shape[1] <= TIMING
            or (x.shape[1] - TIMING) % 4
        ):
            raise ValueError("Invalid listener features or word geometry")
        spans(lengths, len(y))
        return x, valid, y, lengths

    def stats(self, readers):
        total = 0.0
        for r in readers:
            x, _, y, _ = self.data(r)
            total += moment(x, y)
        return total

    def replay(self, head, readers):
        rows = {}
        for r in readers:
            x, mask, y, lengths = self.data(r)
            rows[r] = split_stats(y, lengths, scores(head, x, mask))
        return rows


def fit_voice(stats):
    w, b = affine(stats, FIT["penalty"])
    return WordFocus(
        (len(w) - TIMING) // 4,
        w * FIT["slope"],
        (b - FIT["center"]) * FIT["slope"],
        FIT["lag"],
    )


def calibrate(dataset):
    groups = folds(dataset.readers)
    parts = [dataset.stats(names) for names in groups]
    total = sum(parts)
    output = []
    gaps = {}
    for i, readers in enumerate(groups):
        output.append(dataset.replay(fit_voice(without(total, parts[i])), readers))
        for j in range(i):
            head = fit_voice(without(total, parts[i] + parts[j]))
            for k in (i, j):
                rows = dataset.replay(head, groups[k])
                gaps[i, j, k] = np.array(
                    [g for turn in rows.values() for g, _, _ in turn]
                )
        print("Readers", i + 1, len(groups), flush=True)

    def inner(excluded, held):
        i, j = excluded
        if held != [j] or i == j:
            raise ValueError("Unexpected inner calibration fold")
        return gaps[max(i, j), min(i, j), j]

    cuts = [budgets(range(len(groups)), i, inner) for i in range(len(groups))]
    all_gaps = np.array(
        [g for fold in output for turns in fold.values() for g, _, _ in turns]
    )
    reports = {
        key: replay_by_fold(output, [cut[key] for cut in cuts])
        for key in CONFIG["rates"]
    }
    deploy = {key: threshold(all_gaps, rate) for key, rate in CONFIG["rates"].items()}
    head = fit_voice(total)
    return {PRIMARY: head, "timing": fitted_timing(head, total)}, {
        "folds": groups,
        "held_cuts": cuts,
        "deploy_cuts": deploy,
        "outer": reports,
    }


def save_profiles(graph, folder, heads, report):
    folder.mkdir(exist_ok=True, parents=True)
    voice = folder / "focus.npz"
    timing = folder / "timing.npz"
    heads[PRIMARY].save(voice, graph)
    heads["timing"].save(timing, graph)
    stamps = {path.name: digest(path) for path in (voice, timing)}
    for name, cut in report["deploy_cuts"].items():
        path = folder / f"{name}.json"
        data = {
            "version": 1,
            "projection": stamps[voice.name],
            "encoder": encoder_digest(graph),
            "training": digest(LOCK),
            "calibration": digest(DESIGN),
            "min_gap_exclusive": cut,
            "source": "reader_oof",
            "requested_coverage": CONFIG["rates"][name],
        }
        path.write_text(json.dumps(data, indent=2) + "\n")
        if FocusCue.load(path, graph).threshold != cut:
            raise ValueError("Changed coverage threshold after load")
        stamps[path.name] = digest(path)
    return stamps


def load_block(path, raw):
    with (
        np.load(path, allow_pickle=False) as block,
        np.load(raw, allow_pickle=False) as source,
    ):
        return np.column_stack(
            [source["shape"], source["duration"], block["chosen"]]
        ), block["valid"]


def prepare(encoder):
    import torch

    from adaptive_s2s.affect_runtime import AffectRuntime
    from scripts.v6_libri_bench import metadata, verify

    torch.set_num_threads(1)
    table, _, meta = inventory()
    readers = group(table)
    raw = verify(readers, meta, "raw", None)
    if raw != json.loads(LOCK.with_name("libri.json").read_bytes())["versions"]["raw"]:
        raise ValueError("Reader audio or labels changed")
    root = WORK / "profiles" / encoder_digest(encoder)
    features = root / "features"
    src = FEATURES / "raw"
    model = None
    hashes = {}
    identity = {
        "graph": encoder_digest(encoder),
        "readout": digest(encoder / "readout.pt"),
        "protocol": digest(DESIGN),
        "training": digest(LOCK),
        "feature_code": meta["features"],
        "batch": 1,
        "lag": FIT["lag"],
    }
    for name, stems in readers.items():
        path = features / f"{name}.npz"
        source = src / path.name
        inputs = {**identity, "reader": name, "audio": raw["features"][name]}
        if not cached(path, inputs):
            if model is None:
                model = AffectRuntime.load(encoder).model
            with np.load(source, allow_pickle=False) as arrays:
                mask = observed(stems, table, arrays["lengths"])
            with torch.inference_mode():
                block = encoded("chosen", stems, source, table, model, None, 1)
            if len(block["chosen"]) != len(mask):
                raise ValueError("Missing observed word")
            save(path, inputs, dict(**block, valid=mask))
            print("Encoded", name, len(mask), flush=True)
        hashes[name] = digest(path)

    def load(reader):
        path = features / f"{reader}.npz"
        x, mask = load_block(path, src / path.name)
        y, sizes, *_ = metadata(table, readers[reader])
        return x, mask, y, sizes

    if (
        len(readers) != CFG["speaker_ids"]
        or sum(len(table[key]["words"]) for key in table) != CFG["words"]
    ):
        raise ValueError("Incomplete listener set")
    return Dataset(list(readers), load), {
        **identity,
        "cache": hashes,
        "code": digest(Path(__file__)),
    }


def check_original():
    from scripts.v6_libri_bench import matrix
    from scripts.v6_listener_calibrate import inputs, read_heads

    readers = inputs()
    models, _ = read_heads()

    def load(name):
        with np.load(
            FEATURES / "alpha157" / f"{name}.npz", allow_pickle=False
        ) as archive:
            return matrix(name, "alpha157"), archive["focus"] > 0, *readers[name]

    heads, report = calibrate(Dataset(list(readers), load))
    old = json.loads(LOCK.with_name("listener_calibration.json").read_bytes())
    if old["calibration"] != report:
        raise ValueError("Historical calibration changed")
    for key, head in heads.items():
        if (
            not np.allclose(head.weights, models[key].weights, rtol=0, atol=1e-6)
            or abs(head.bias - models[key].bias) > 1e-6
        ):
            raise ValueError("Historical coefficients changed")
    print("Historical listener calibration reproduced", report["deploy_cuts"])


def run(encoder, folder):
    data, identity = prepare(encoder)
    heads, report = calibrate(data)
    profiles = save_profiles(encoder, folder, heads, report)
    evidence = {"inputs": identity, "heads": profiles, "calibration": report}
    path = folder / "calibration.json"
    path.write_text(json.dumps(evidence, allow_nan=False, indent=2) + "\n")
    print(
        path,
        report["deploy_cuts"],
        {k: (s["correct"], s["fired"]) for k, s in report["outer"].items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", type=Path, default=WORK.parent / "gamma232")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check-original", action="store_true")
    args = parser.parse_args()
    if args.check_original:
        check_original()
    else:
        run(args.encoder, args.out or WORK / "profiles" / args.encoder.name)
