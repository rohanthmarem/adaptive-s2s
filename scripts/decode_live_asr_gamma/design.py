from __future__ import annotations

import argparse
from importlib.metadata import version
from pathlib import Path

import decode_live_asr_panel as panel
from spoken_reasoning import digest

from . import exposure, hcrc

DEV, HELD = panel.SETS
EXTERNAL = "external"
PHASES = (DEV, HELD, EXTERNAL)
CONTROLS = ("live", "default")
CLOCKS = ("gamma_native", "gamma_text")
DIR = exposure.DIR
PLAN = DIR / "protocol.json"
SPEC = panel.read(PLAN)
SEAL = DIR / "implementation.json"
ARMS = tuple(SPEC["design"]["development_block"])


def stage_rows(phase):
    if phase == EXTERNAL:
        return panel.read(hcrc.DATA)["rows"]
    if phase not in panel.SETS:
        raise ValueError("Unknown stage")
    return panel.read(panel.DATA)["panels"][phase]["rows"]


def block_rows(phase, block):
    return stage_rows(phase)[block::2]


def order(phase, chosen):
    if phase not in PHASES or (chosen is not None if phase == DEV else chosen not in CLOCKS):
        raise ValueError("A frozen primary candidate is required after development")
    names = ARMS if phase == DEV else (*CONTROLS, chosen)
    return [(block, arm) for block, arms in enumerate((names, names[::-1])) for arm in arms]


def receipt(phase, block, arm):
    return DIR / phase / f"{block}_{arm}.jsonl"


def result(phase):
    return DIR / (phase + ".json")


def inputs(phase):
    pins = SPEC["prior"]
    if (
        digest(panel.ROOT / "development.json") != pins["development"]
        or digest(panel.SEAL) != pins["implementation"]
        or digest(exposure.OUT) != pins["exposure"]
        or panel.implementation() != panel.read(panel.SEAL)
    ):
        raise ValueError("Prior ASR selection changed")
    for component, stamp in panel.read(exposure.OUT)["paths"].items():
        if digest(Path(component)) != stamp:
            raise ValueError(f"Changed clock source {component}")
    if phase == EXTERNAL:
        if hcrc.inventory() != panel.read(hcrc.DATA):
            raise ValueError("Changed external transfer inputs")
    else:
        panel.confirm()
        if exposure.inventory() != panel.read(exposure.OUT):
            raise ValueError("Changed alignment inputs")
    panel.assets.verify()
    release = panel.read(panel.DATA)["whisper"]
    path = (
        Path.home()
        / ".cache/huggingface/hub/models--Systran--faster-whisper-base.en/snapshots"
        / release["revision"]
    )
    if digest(path / "model.bin") != release["sha256"]:
        raise ValueError("Changed Whisper checkpoint")


def implementation():
    dependent = (
        "affect_onnx",
        "affect_runtime",
        "acoustic_tokens",
        "causal_frontend",
        "causal_prosody",
        "streaming_affect",
        "speaker_change",
        "delivery_model",
        "word_focus",
        "tick_alignment",
        "types",
        "delivery_words",
        "asr",
    )
    paths = [
        PLAN,
        panel.DATA,
        panel.SEAL,
        exposure.OUT,
        hcrc.PROTOCOL,
        hcrc.DATA,
        panel.ROOT / "development.json",
        Path("scripts/maptask_download.py"),
        Path("scripts/maptask_source.py"),
        hcrc.files.SPEC.relative_to(hcrc.files.ROOT),
        Path("src/inkling_duplex/speech.py"),
        *Path("scripts/decode_live_asr_gamma").glob("*.py"),
        *Path("tests/test_decode_live_asr_gamma").glob("test_*.py"),
        *(Path("src/adaptive_s2s") / (name + ".py") for name in dependent),
    ]
    return {
        "files": {str(path): digest(path) for path in paths},
        "versions": {
            name: version(name)
            for name in (
                "numpy",
                "torch",
                "onnxruntime",
                "soxr",
                "faster-whisper",
                "ctranslate2",
                "tokenizers",
            )
        },
    }


def confirm():
    if implementation() != panel.read(SEAL) or panel.implementation() != panel.read(panel.SEAL):
        raise ValueError("Changed registered evaluation code")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("seal", "check"))
    args = parser.parse_args()
    inputs(DEV)
    inputs(EXTERNAL)
    if args.action == "seal":
        panel.freeze(SEAL, implementation())
    else:
        confirm()
        print("verified", digest(SEAL))
