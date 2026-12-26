import hashlib
import subprocess
from pathlib import Path

STORE = Path("out/encoder_v6/odyssey")
ROOT = "3loi/SER-Odyssey-Baseline-WavLM-"
FILES = {
    "Multi-Attributes": ("00d0e12ba9bf957f5aeea36e8663c8c61cb50ac9", "557ba9b4aa8461a60bc7f5c5bd2e34b4de34d4c8ccfa684c438b6cbdc1893c9d"),
    "Categorical": ("50632bbc8b89cbaa45077f1404601d9776cfe387", "fb52f3f472b6a5a824ac238537fa60bf39a73d74b3fa5f4a4473c012cb3d18f4"),
}


def checksum(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def weights(name):
    revision, expected = FILES[name]
    STORE.mkdir(exist_ok=True, parents=True)
    target = STORE / f"{name}.safetensors"
    if not target.is_file():
        url = f"https://huggingface.co/{ROOT}{name}/resolve/{revision}/model.safetensors"
        tmp = target.with_suffix(".part")
        subprocess.run(["curl", "-fsSL", "--retry", "2", "--max-time", "900", "--connect-timeout", "8",
                        "-C", "-", url, "-o", str(tmp)], check=True)
        if checksum(tmp) != expected:
            raise ValueError(f"Unexpected weights for {name}")
        tmp.replace(target)
    elif checksum(target) != expected:
        raise ValueError(f"Invalid local {name} weights")
    return target


if __name__ == "__main__":
    for task in FILES:
        print(weights(task), flush=True)
