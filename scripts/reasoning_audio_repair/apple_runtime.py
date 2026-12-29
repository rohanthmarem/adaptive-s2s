from __future__ import annotations

import sys
from contextlib import contextmanager
from importlib.machinery import PathFinder
from importlib.metadata import distribution
from pathlib import Path

from .common import ROOT, require
from .guard import git_blob
from .weight_header import PREDICATE, PREDICATE_BLOB


LIBRARY = ROOT / "out/encoder_v6/apple_inference/lib"
ENVIRONMENT = ROOT / ".venv/lib/python3.12/site-packages"
PRESERVE = ("mlx.core", "numpy", "transformers", "tokenizers", "jinja2", "torch", "safetensors", "huggingface_hub")


def origin(name, paths=None):
    parts = name.split(".")
    for index in range(1, len(parts) + 1):
        spec = PathFinder.find_spec(".".join(parts[:index]), paths)
        if spec is None:
            return None
        paths = spec.submodule_search_locations
        if paths is None and index < len(parts):
            return None
    return Path(spec.origin).resolve() if spec.origin else None


@contextmanager
def appended(roots, preserve, targets):
    paths = list(sys.path)
    protected = {key: origin(key) for key in preserve}
    try:
        for root in roots:
            require(root.resolve() == root and root.is_dir(), "runtime_root")
            if str(root) not in sys.path:
                sys.path.append(str(root))
        for key, initial in protected.items():
            require(initial is not None and initial == origin(key), "dependency_changed")
        for key, expected in targets.items():
            require(expected.resolve() == expected and origin(key) == expected, "runtime_origin")
        yield
    finally:
        sys.path[:] = paths


def source(path, digest):
    require(path.resolve() == path and path.stat().st_size <= 2**20 and git_blob(path) == digest, "runtime_pin")


def distributions(root, versions):
    for key, version in versions.items():
        installed = distribution(key)
        require(installed.version == version and Path(installed.locate_file("")).resolve() == root,
                "runtime_version")


def source_pins(root, files):
    for name, digest in files.items():
        path = root / name
        require(not Path(name).is_absolute() and path.is_relative_to(root) and ".." not in path.parts, "runtime_root")
        source(path, digest)


@contextmanager
def bound(config):
    require(not any(k == "mlx_lm" or k.startswith("mlx_lm.") for k in sys.modules), "model_preimport")
    require(config["roots"] == ["src", str(LIBRARY.relative_to(ROOT))], "runtime_roots")
    source_pins(LIBRARY, config["files"])
    source_pins(ENVIRONMENT, config["venv_metadata"])
    require(config["files"]["mlx_lm/models/qwen3_5.py"] == PREDICATE_BLOB, "runtime_predicate")
    targets = {
        "mlx_lm": LIBRARY / "mlx_lm/__init__.py",
        "mlx_lm.models": LIBRARY / "mlx_lm/models/__init__.py",
        "mlx_lm.models.qwen3_5": PREDICATE,
        "inkling_duplex.apple_generation": ROOT / "src/inkling_duplex/apple_generation.py",
    }
    with appended((ROOT / "src", LIBRARY), PRESERVE, targets):
        require(all(origin(name).is_relative_to(ENVIRONMENT) for name in PRESERVE), "runtime_dependency")
        distributions(ENVIRONMENT, config["venv_versions"])
        distributions(LIBRARY, config["versions"])
        yield
