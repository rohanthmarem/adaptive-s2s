import argparse
import json
import os
import subprocess
from pathlib import Path

if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "1"

import numpy as np

from scripts import v6_expressive_audio as audio
from scripts import v6_expressive_capture as cap
from scripts import v6_expressive_pairs as pairs
from scripts import v6_expressive_scores as scores
from scripts.v6_cache import digest


INPUTS = pairs.PLAN.with_name("expressive_inputs.json")
RESULT = pairs.PLAN.with_name("expressive_test.json")


def committed(path):
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= audio.MAX_SEAL:
        raise ValueError(f"Missing or invalid file {path.name}")
    name = path.relative_to(cap.BASE).as_posix()
    saved = subprocess.check_output(
        ["git", "show", f"HEAD:{name}"], cwd=cap.BASE, stdin=subprocess.DEVNULL, timeout=10
    )
    if saved != path.read_bytes():
        raise ValueError(f"Uncommitted file {name}")
    return audio.sha(saved)


def provenance():
    protocol = pairs.SPEC["evaluation"]
    zero = protocol["zero_shot"]
    if (
        pairs.ACTORS != scores.probes.ACTORS
        or pairs.PANELS != {name: list(styles) for name, styles in scores.PANELS.items()}
        or zero["logits"] != list(scores.CODES) or zero["known"] != scores.KNOWN
        or zero["arms"] != list(cap.features.ARMS) or cap.VECTORS != scores.WIDTHS
        or protocol["learned_probe"]["seed"] != scores.probes.SEED
    ):
        raise ValueError("Score axes or shuffle seed differ from registration")
    paths = [
        pairs.PLAN, cap.features.PLAN, Path(pairs.__file__), Path(audio.__file__), Path(cap.features.__file__),
        Path(cap.__file__), Path(scores.probes.__file__), Path(scores.__file__), Path(__file__),
        cap.BASE / "tests/test_v6_expressive_report.py",
    ]
    return {path.relative_to(cap.BASE).as_posix(): committed(path) for path in paths}


def fresh_panels(root, source):
    raw = pairs.verified_transcripts(root / "read_transcriptions.txt", pairs.SPEC["transcripts"])
    if audio.sha(raw) != source["transcripts_sha256"]:
        raise ValueError("Different matched transcript source")
    takes, _ = pairs.collect(raw.decode("utf-8").splitlines())
    groups, summaries = {}, {}
    for name, styles in pairs.PANELS.items():
        panel, _ = pairs.matched(takes, styles)
        summary = pairs.summarize(takes, styles)
        actors = np.array([group.actor for group in panel], dtype="U4")
        families = [group.family for group in panel]
        for actor, fold in summary["folds"].items():
            train, held = scores.probes.split(actors, families, actor)
            for key, indexes in (("train", train), ("held", held)):
                if pairs.fingerprint(panel[i] for i in indexes) != fold[key + "_sha256"]:
                    raise ValueError("Inconsistent speaker or lexical split")
        groups[name] = panel
        summaries[name] = summary
    return groups, summaries


def read_arrays(job, parity, archive, allowed):
    n = len(job.keys)
    arrays = {
        key: np.empty((n, width), np.float32) if key in cap.VECTORS else np.empty(n, dtype=width)
        for key, width in cap.COLUMNS.items()
    }
    start = 0
    for i, rows in enumerate(job.shards):
        path = job.path(i)
        block = cap.read_block(path, rows, parity, i, allowed)
        if digest(path) != archive["shards"][i]["sha256"]:
            raise ValueError("Capture changed during assembly")
        stop = start + len(rows)
        for key, array in arrays.items():
            array[start:stop] = block[key]
        start = stop
    if start != n or arrays["pcm_sha256"].tolist() != [key.encode() for key in job.keys]:
        raise ValueError("Incomplete or reordered feature union")
    return arrays


def assemble(root, seal, parity, index):
    if not all(isinstance(pin, str) and scores.DIGEST.fullmatch(pin) for pin in (seal, parity, index)):
        raise ValueError("Three caller-supplied SHA-256 values required")
    files = provenance()
    job = cap.Capture(seal, root)
    job.finalize(parity, verify=index)
    archive = cap.read_json(job.folder / "index.json", index)
    if not isinstance(archive["weights"], str) or not scores.DIGEST.fullmatch(archive["weights"]):
        raise ValueError("Invalid listener weight fingerprint")
    allowed = job.gate(parity)["allow_batch"]
    manifest = cap.read_json(root / audio.SEAL, seal)
    groups, panels = fresh_panels(root, manifest["source"])
    arrays = read_arrays(job, parity, archive, allowed)
    scores.alignment(groups, manifest, arrays)
    inputs = {
        **archive,
        "study": pairs.SPEC["study"],
        "schema": 1,
        "scope": pairs.SPEC["scope"],
        "author_credit": pairs.SPEC["author_credit"],
        "license": pairs.SPEC["license"],
        "index_sha256": index,
        "implementation": files,
        "audio_source": manifest["source"],
        "allow_batch": allowed,
        "arrays": {
            key: {"dtype": array.dtype.str, "shape": list(array.shape), "sha256": audio.sha(array)}
            for key, array in arrays.items()
        },
        "panels": panels,
    }
    return inputs, groups, manifest, arrays


def replay(path, value):
    raw = (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
    pin = committed(path)
    if audio.sha(raw) != pin:
        raise ValueError(f"Reconstruction mismatch for {path.name}")
    return pin


def run(seal, parity, index, *, root=audio.ROOT, freeze=False, verify=False):
    path = INPUTS if freeze else RESULT
    if path.is_symlink() or path.exists() != verify or (verify and not path.is_file()):
        raise ValueError(f"Expected a {'committed' if verify else 'new'} file for {path.name}")
    inputs, groups, manifest, arrays = assemble(root, seal, parity, index)
    value = inputs
    if not freeze:
        frozen = replay(INPUTS, inputs)
        value = {
            "study": inputs["study"],
            "schema": 1,
            "scope": inputs["scope"],
            "inputs_sha256": frozen,
            "label_source": pairs.SPEC["evaluation"]["label_source"],
            "independence": pairs.SPEC["exposure"]["independence"],
            "unknown_interpretation": pairs.SPEC["evaluation"]["zero_shot"]["unknown_interpretation"],
            "default_interpretation": pairs.SPEC["evaluation"]["zero_shot"]["default_interpretation"],
            "promotion": False,
            "panels": scores.evaluate(groups, manifest, arrays),
        }
    pin = replay(path, value) if verify else audio.publish(path, value)
    return {"file": path.name, "sha256": pin, "recordings": inputs["recordings"], "verified": verify}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Seal or replay aggregate Expresso matched readings", allow_abbrev=False)
    parser.add_argument("--root", type=Path, default=audio.ROOT)
    parser.add_argument("--seal", required=True)
    parser.add_argument("--parity", required=True)
    parser.add_argument("--index", required=True)
    parser.add_argument("--freeze", action="store_true", help="Bind extraction and folds without scoring")
    parser.add_argument("--verify", action="store_true", help="Reconstruct the committed file without writing")
    args = parser.parse_args(argv)
    print(json.dumps(run(**vars(args)), sort_keys=True))


if __name__ == "__main__":
    main()
