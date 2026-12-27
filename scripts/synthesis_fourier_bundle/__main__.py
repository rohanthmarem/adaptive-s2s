from __future__ import annotations

import argparse
import hashlib
import shutil
import tempfile
from pathlib import Path

from inkling_duplex.synthesis_fourier import (
    ACCELERATE, MANIFEST, VOICES, BundleError, manifest_bytes, verify_accelerate, verify_asset, verify_primary,
)

SOURCE_VOCODER = "96fe493a3cf4b333ec5cea79aea0e2f161ba782a51c1df1f1fcf69fb195bd2a7"
NORMALIZED_VOCODER = "a4df439f52bea00816acdb0c083f53553193b160801701198fb4444ec15e88c2"
THRESHOLDS = {"1": 1921, "3": 1921, "5": 1921}


def _compile(stages: Path, output: Path) -> None:
    from scripts.synthesis_fourier.bundle import compile_library, rewrite, schema
    from scripts.synthesis_margin.graph import fuse

    original = stages / "vocoder.onnx"
    verify_asset(original, SOURCE_VOCODER)
    compile_library(output)
    with schema(output) as proto:
        model = proto.FromString(original.read_bytes())
        fuse(model)
        if hashlib.sha256(model.SerializeToString()).hexdigest() != NORMALIZED_VOCODER:
            raise BundleError("The uncropped source graph changed")
        rewrite(model, THRESHOLDS)
        (output / "vocoder.onnx").write_bytes(model.SerializeToString())


def _copy(source: Path, target: Path) -> None:
    if not source.is_file():
        raise BundleError(f"Missing Fourier build input {source.name}")
    shutil.copyfile(source, target)


def build(destination: Path, *, stages: Path, accelerate: Path, voices: Path, candidate: Path | None = None) -> Path:
    destination = destination.expanduser().absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".fourier-") as scratch:
        output = Path(scratch) / "bundle"
        output.mkdir(mode=0o700)
        fallback = output / "accelerate"
        fallback.mkdir(mode=0o700)
        for name in ACCELERATE:
            _copy(accelerate / name, fallback / name)
        verify_accelerate(fallback)
        _copy(voices, output / VOICES)
        _copy(stages / "utterance.onnx", output / "utterance.onnx")
        if candidate is None:
            _compile(stages, output)
        else:
            for name in ("vocoder.onnx", "synthesis.dylib"):
                _copy(candidate / name, output / name)
        manifest = output / MANIFEST
        manifest.write_bytes(manifest_bytes())
        verify_primary(manifest, output / VOICES)
        for file in (*output.iterdir(), *fallback.iterdir()):
            if file.is_file():
                file.chmod(0o500 if file.suffix == ".dylib" else 0o400)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        output.rename(destination)
    return destination / MANIFEST


def main():
    parser = argparse.ArgumentParser(description="Build a pinned, self-contained Kokoro CPU bundle from local files")
    parser.add_argument("--destination", type=Path, required=True, help="New directory for the completed bundle")
    parser.add_argument("--stages", type=Path, required=True, help="Unmodified local Kokoro split graphs")
    parser.add_argument("--accelerate", type=Path, required=True, help="Original Accelerate CPU bundle directory")
    parser.add_argument("--voices", type=Path, required=True, help="Kokoro v1.0 voice pack")
    parser.add_argument("--candidate", type=Path, help="Approved vocoder.onnx and synthesis.dylib instead of compiling")
    args = parser.parse_args()
    print(build(**{key: path.expanduser() if path else path for key, path in vars(args).items()}))


if __name__ == "__main__":
    main()
