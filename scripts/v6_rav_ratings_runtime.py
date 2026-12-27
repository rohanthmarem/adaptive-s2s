import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch

from adaptive_s2s.affect_runtime import AffectRuntime
from adaptive_s2s.event_stream import EventProfile, EventStream
from scripts import v6_rav_ratings_data as data
from scripts import v6_rav_ratings_fit as fit
from scripts import v6_transfer_runtime as runtime
from scripts import v6_transfer_score as release
from scripts.v6_cache import digest


NAME = "guided_medium232"
SOURCE = Path("out/encoder_v6/gamma232")
PACKAGE = SOURCE.with_name("gamma232_listeners")
REFERENCE = release.WORK / NAME
FILES = ("ticks.onnx", "readout.pt")
EVENTS = Path("out/encoder_v6/continuous/heads/event_head.json")
EVENT_FILES = (EVENTS.name, "small_temporal.pt")
LOCK = data.EXPERIMENT / "rav_ratings_runtime.json"


def same_state(left, right):
    return left.keys() == right.keys() and all(
        torch.equal(value, right[key]) and value.dtype == right[key].dtype
        for key, value in left.items()
    )


def patched(current, registered, arrays, calibration):
    if (
        current["config"] != registered["config"]
        or current.get("layered_cache", False) != registered.get("layered_cache", False)
        or not same_state(current["pool"], registered["pool"])
        or set(calibration) != {"temperature", "listener_weight", "bias"}
        or not {"speaker_change", "acoustic_units", "rank_fusion"} <= current.keys()
    ):
        raise ValueError("The event and listener packages must share one encoder and pool")
    result = dict(current, calibration={**current["calibration"], **calibration})
    for name in ("head", "listener"):
        layer = {}
        for field in ("weight", "bias"):
            key = "1." + field
            param = torch.from_numpy(arrays[f"fixed.{name}.{field}"]).clone()
            old = registered[name][key]
            if (
                param.shape != old.shape
                or param.dtype != old.dtype
                or not torch.isfinite(param).all()
            ):
                raise ValueError("Invalid development classifier")
            layer[key] = param
        result[name] = layer
    if not same_state(result["head"], registered["head"]):
        raise ValueError("Actor must equal the paired training baseline")
    return result


def float_reference(record, updated):
    weights = record["weights"].copy()
    for layer in ("pool", "head", "listener"):
        for name, value in updated[layer].items():
            key = f"{layer}.{name}"
            if key not in weights or weights[key].shape != value.shape:
                raise ValueError("Missing or mismatched reference layer")
            if layer != "listener" and not torch.equal(weights[key], value):
                raise ValueError("Reference changed outside the listener head")
            weights[key] = value
    return dict(record, weights=weights, calibration=updated["calibration"])


def hashes(folder, files=FILES):
    return {name: digest(folder / name) for name in files}


def package_events(source, destination, profile):
    original = EventProfile.load(profile, source)
    if original.encoder != digest(destination / "ticks.onnx"):
        raise ValueError("Cannot carry event calibration to a different graph")
    name = "small_temporal.pt"
    shutil.copyfile(profile.with_name(name), destination / name)
    stamp = EventProfile.record(destination, destination / name, original.cuts)
    target = destination / profile.name
    data.write_once(target, stamp)
    return original, EventProfile.load(target, destination)



def sources():
    links = data.committed(data.EXPERIMENT / "spoken_runtime.json")["assets"]
    source = hashes(SOURCE)
    events = hashes(EVENTS.parent, EVENT_FILES)
    if any(sha != links[str(EVENTS.parent / path)] for path, sha in events.items()):
        raise ValueError("Different event detector")
    if any(sha != links[str(SOURCE / path)] for path, sha in source.items()):
        raise ValueError("Different duplex package")
    baseline = data.committed(data.EXPERIMENT / "runtime_parent.json")["models"][NAME]
    if baseline["files"] != runtime.artifact_digests(REFERENCE):
        raise ValueError("Different reference package")
    if baseline["files"]["graph/ticks.onnx"] != source["ticks.onnx"]:
        raise ValueError("Different causal encoder")
    weights = fit.verified("initial")[NAME]
    return {
        "live": source,
        "events": events,
        "reference": baseline["files"],
        "listeners": weights["heads"],
        "dev": digest(fit.path("initial", "dev")),
        "program": digest(Path(__file__)),
    }


def read(folder):
    return torch.load(folder / "readout.pt", weights_only=True, map_location="cpu")


def assemble():
    info = fit.verified("initial")[NAME]
    current = read(SOURCE)
    registered = read(REFERENCE / "graph")
    params = info["grid"][info["chosen"]["fixed"]]
    if params["reader"] != "original":
        raise ValueError("Listener training changed pooling")
    with np.load(fit.weights_path(NAME), allow_pickle=False) as z:
        return patched(current, registered, z, params["calibration"])


def development():
    if digest(data.META) != data.INFO["metadata"]:
        raise ValueError("Changed development inventory")
    rows = json.loads(data.META.read_bytes())
    return [
        r for domain in ("cremad", "ravdess")
        for r in sorted(
            [v for v in rows if v["fold"] == 0 and v["corpus"] == domain],
            key=lambda row: row["id"],
        )[:16]
    ]


@torch.inference_mode()
def verify_stream(previous, updated, rows, profiles):
    from train_causal_v4 import _load_audio_16k

    if previous.tone_threshold != updated.tone_threshold:
        raise ValueError("Unexpected tone threshold")
    count = 0
    for item in rows:
        audio = _load_audio_16k(Path(item["path"]))
        a, b = [
            EventStream(model, profile, recent=True).complete(audio)
            for model, profile in zip((previous, updated), profiles, strict=True)
        ]
        if a.align([]) != b.align([]):
            raise ValueError("Event probabilities, acoustic unit codes or timing changed")
        for left, right in zip(a.bridge_ticks(), b.bridge_ticks(), strict=True):
            if not torch.equal(left, right):
                raise ValueError("Acoustic tokens or input clock changed")
        if a.change_probability() != b.change_probability():
            raise ValueError("Speaker-change head changed")
        count += len(audio) // 1280
    return count


def verify_package():
    result = json.loads((PACKAGE / "verification.json").read_bytes())
    if (
        result["inputs"] != sources()
        or result["artifacts"] != hashes(PACKAGE, FILES + EVENT_FILES)
        or result["artifacts"]["ticks.onnx"] != result["inputs"]["live"]["ticks.onnx"]
        or result["development_n"] != 32
    ):
        raise ValueError("Changed deployed listener")
    return result


def build():
    if PACKAGE.exists():
        return verify_package()
    parent = sources()
    reference = float_reference(fit.parent(NAME)[1], assemble())
    rows = development()
    if len(rows) != 32:
        raise ValueError("Incomplete development sample")
    with tempfile.TemporaryDirectory(dir=PACKAGE.parent) as folder:
        staged = Path(folder) / PACKAGE.name
        staged.mkdir()
        shutil.copyfile(SOURCE / "ticks.onnx", staged / "ticks.onnx")
        torch.save(assemble(), staged / "readout.pt")
        model = AffectRuntime.load(staged)
        previous = AffectRuntime.load(SOURCE)
        profiles = package_events(SOURCE, staged, EVENTS)
        matched = verify_stream(previous, model, rows, profiles)
        full, _ = runtime.replay(AffectRuntime.from_checkpoint(reference), rows)
        low, timing = runtime.replay(model, rows)
        drift = runtime.changes(full[1], low[1])
        if drift["argmax_agreement"] < .90 or drift["mean_probability_error"] > .01:
            raise ValueError("Development quantization guard failed")
        result = {
            "inputs": parent, "artifacts": hashes(staged, FILES + EVENT_FILES), "development_n": len(rows),
            "tone_threshold": previous.tone_threshold,
            "matching_ticks": matched, "runtime": timing,
            "bytes": sum((staged / name).stat().st_size for name in FILES),
            "event_bytes": sum((staged / name).stat().st_size for name in EVENT_FILES),
            **drift,
        }
        data.write_once(staged / "verification.json", result)
        staged.rename(PACKAGE)
    return verify_package()


def assess(rows, outputs):
    from scripts import v6_rav_ratings_score as score

    corpus, y, target = release.validate(rows)
    rav = corpus == "ravdess"
    speakers = np.array([r["speaker"] for r in rows])
    votes, _ = score.judgments([r for r in rows if r["corpus"] == "ravdess"])
    values, estimates = {}, {}
    for key, (actor, live) in outputs.items():
        facts, average = score.evaluate(actor[rav], live[rav], y[rav], votes)
        controls = release.values(live, corpus, y, target)
        other = {
            k: np.where(controls[k][1], controls[k][0], np.nan)[~rav]
            for k in ("listener_ce", "listener", "unrestricted")
        }
        values[key] = (facts, other)
        estimates[key] = {"ravdess": average, "cremad": score.summarize(other)}
    contrasts = {}
    for baseline in ("reference", "current"):
        result = {}
        for i, (domain, mask) in enumerate([("ravdess", rav), ("cremad", ~rav)]):
            result[domain] = {
                k: score.paired(arr - values[baseline][i][k], speakers[mask])
                for k, arr in values["updated"][i].items()
            }
        contrasts["updated_vs_" + baseline] = result
    return {"estimates": estimates, "contrasts": contrasts}


def verify():
    from scripts import v6_rav_ratings_predict as predict
    from scripts import v6_rav_ratings_score as score

    data.committed(LOCK)
    if verify_package() != data.committed(LOCK):
        raise ValueError("Unverified listener runtime")
    rows = score.held()
    prior = data.committed(data.EXPERIMENT / "runtime_parent.json")["models"][NAME]
    if prior["rows"] != release.labels_key(rows):
        raise ValueError("Held population changed")
    original = predict.read("initial", rows)[NAME + ".fixed"]
    with np.load(REFERENCE / "int8.npz", allow_pickle=False) as z:
        reference = z["actor"], z["live"]
    current, timing = runtime.replay(AffectRuntime.load(SOURCE), rows)
    updated, clock = runtime.replay(AffectRuntime.load(PACKAGE), rows)
    np.testing.assert_array_equal(updated[0], reference[0])
    result = {
        "package": digest(LOCK),
        "rows": prior["rows"],
        "ticks": {"current": timing, "updated": clock},
        "drift": {key: runtime.changes(x, y) for key, x, y in zip(
            ("actor", "live"), original, updated, strict=True
        )},
        **assess(rows, {"current": current, "reference": reference, "updated": updated}),
    }
    data.write_once(data.EXPERIMENT / "rav_ratings_runtime_test.json", result)
    return result["estimates"]["updated"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("build", "verify"))
    torch.set_num_threads(1)
    if parser.parse_args().step == "build":
        data.write_once(LOCK, build())
        print(PACKAGE, verify_package()["bytes"])
    else:
        print(verify())
