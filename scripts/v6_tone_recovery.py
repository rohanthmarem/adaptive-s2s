import argparse
import hashlib
import json
import os
import tempfile
from functools import cache
from pathlib import Path

if __name__ == "__main__":
    for variable in (
        "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS",
        "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "RAYON_NUM_THREADS",
    ):
        os.environ[variable] = "1"
    os.environ.update(TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1")

from scripts import v6_tone_recovery_io as files
from scripts import v6_tone_recovery_metrics as metrics
from scripts.v6_tone_recovery_probe import CFG, PLAN


PLAN_BLOB = "257e384b5f6475d05d681728f64157f659078a57"
ROOT = Path(CFG["execution"]["output_directory"])
PROBE, SCORE = (ROOT / name for name in CFG["execution"]["write_once"])


def _serialize(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def publish(path, report):
    raw = _serialize(report)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.parent.is_symlink():
        raise ValueError("Unexpected output link")
    with tempfile.NamedTemporaryFile(dir=path.parent) as staged:
        staged.write(raw)
        staged.flush()
        os.link(staged.name, path)


def after_probe(saved, replay, measure):
    if saved["gate"]["passed"] is not True:
        raise ValueError("Abstaining because the reference gate did not pass")
    if _serialize(saved) != _serialize(replay()):
        raise ValueError("Reference results or provenance changed")
    return measure()


def _report(inputs):
    return {
        "study": CFG["study"],
        "scope": CFG["scope"],
        "target": CFG["target"],
        "excluded_claims": CFG["excluded_claims"],
        "attribution": CFG["sources"],
        "promote": False,
        "pins": inputs.pins,
        "labels": CFG["inputs"]["labels"],
        "metrics": CFG["metrics"],
    }


def _references(inputs):
    result = metrics.references(inputs.train, inputs.dev)
    body = result["views"]["body"]
    if any(body[k] != CFG["inputs"][k] for k in ("answers", "pairs")):
        raise ValueError("Unexpected reference denominators")
    return {**_report(inputs), "stage": "references", **result}


def _generations(inputs, receipt):
    panels, diagnostics, pins = files.load_generations(inputs)
    result = metrics.generations(inputs.train, inputs.dev, panels)
    if result["support"] != receipt["support"]:
        raise ValueError("The retained training sets changed")
    return {
        **_report(inputs),
        "stage": "generations",
        "reference_sha256": hashlib.sha256(_serialize(receipt)).hexdigest(),
        "predictions": pins,
        "comparison": CFG["comparison"],
        "diagnostics": diagnostics,
        **result,
    }


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--probe", action="store_true")
    group.add_argument("--score", action="store_true")
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    if hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() != PLAN_BLOB:
        raise ValueError("Preregistration changed")
    dest = PROBE if args.probe else SCORE
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    if args.probe:
        report = _references(files.load_inputs())
        publish(PROBE, report)
        print("reference gate", report["gate"]["passed"], PROBE, files.digest(PROBE))
        return
    if PROBE.is_symlink():
        raise ValueError("Unexpected reference receipt link")
    raw = PROBE.read_bytes()
    saved = json.loads(raw)
    if _serialize(saved) != raw:
        raise ValueError("Expected the original reference receipt")
    inputs = cache(files.load_inputs)
    report = after_probe(
        saved, lambda: _references(inputs()), lambda: _generations(inputs(), saved)
    )
    publish(SCORE, report)
    print("generation diagnostic", SCORE, files.digest(SCORE))


if __name__ == "__main__":
    main()
