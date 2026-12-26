import fcntl
import hashlib
import platform
import subprocess
from pathlib import Path

from inkling_decode import ARTIFACTS, RELEASE, ROOT, SERVER, download, install_server

NATIVE = ARTIFACTS / "native"
BINARY = NATIVE / "inkling"
HEADERS = {
    "ggml-alloc.h": "d759012aa9a7ec0bc9b23a690d17bb42d56d839b2131d7ac3e65d45f764eac84",
    "ggml-backend.h": "9c6ae50c00c698b4433166dc2e938863c84245a57ab2db4c99601466d8b80482",
    "ggml-cpu.h": "316279e004cdeb8e6ef78599acb602bf79a8abdf897fed9fd1914808c1518c6e",
    "ggml-opt.h": "3586de1bc8a934b5c72339e2b6937b0641e8f149b512231e666f67de0736eea2",
    "ggml.h": "08e576b8622d7b44f1c790ff0b64caa986c557e977c350a9e9df999ecd1ac159",
    "gguf.h": "108cb431b4e2c04e1ff1f1f21a8588a019da7d1f24ceca610d0d1ff0e24769fa",
    "llama.h": "159cbe46419de02dfaafe02d65c22664a25dddfd3653148e7b9886b5ee70e457",
}
LIBRARIES = {
    "llama": "dc85bc4192c27bdb7db7a30a2a4cb2a878aef9b596b86b7d5e024aed15c71e71",
    "ggml": "d6761ed15d56591962c45b2f09e62d6dc0dad1529d9f7edbc634ab5665279c21",
    "ggml-base": "22ced9185514b98cf79406c159cde14518daea229f322d5c128c313f47443783",
    "ggml-metal": "42fcf8d0f3c82bf5e674cb5a53facc1367e62720d39df7c472012bdacbda2cd2",
    "ggml-cpu": "d47f960dcf52635e2c2b6a91143f9d46cbcae0c99777056c56ee7eb46e1de5e6",
    "ggml-blas": "9efcc513016dfb65996c12e273a3b1b601b1de63d9bfe42f882c24a605efbeca",
    "ggml-rpc": "36e2ea47816ee35d75dd6c0b0833f9cfac814a4570c9876ff4bef3140a744a0e",
}


def file_sha256(path: Path):
    with path.open("rb") as source:
        if hasattr(fcntl, "F_NOCACHE") and path.stat().st_size >= 1 << 30:
            fcntl.fcntl(source.fileno(), fcntl.F_NOCACHE, 1)
        return hashlib.file_digest(source, "sha256").hexdigest()


def build():
    if (platform.system(), platform.machine(), RELEASE) != ("Darwin", "arm64", "b13718"):
        raise SystemExit("Native decoder requires the pinned Apple Silicon b13718 libraries")
    if not SERVER.is_file():
        install_server()
    lib = SERVER.parent
    for name, expected in LIBRARIES.items():
        link = lib / f"lib{name}.dylib"
        runtime = lib / f"lib{name}.1.dylib"
        if not link.samefile(runtime) or file_sha256(runtime) != expected:
            raise ValueError(f"Unexpected {name} library")
    include = NATIVE / "include"
    for name, expected in HEADERS.items():
        folder = "include" if name == "llama.h" else "ggml/include"
        url = f"https://raw.githubusercontent.com/ggml-org/llama.cpp/{RELEASE}/{folder}/{name}"
        download(url, expected, include / name)
    temporary = BINARY.with_suffix(".building")
    subprocess.run(
        [
            "clang++",
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-isystem",
            include,
            ROOT / "scripts/decode_native.cpp",
            "-L",
            lib,
            f"-Wl,-rpath,@executable_path/../{lib.name}",
            "-lllama",
            "-lggml",
            "-lggml-base",
            "-lggml-cpu",
            "-o",
            temporary,
        ],
        check=True,
        timeout=45,
        stdin=subprocess.DEVNULL,
    )
    temporary.replace(BINARY)
    return BINARY


if __name__ == "__main__":
    print(build())
