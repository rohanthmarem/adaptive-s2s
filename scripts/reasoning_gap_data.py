import hashlib
import json
from dataclasses import dataclass

from reasoning_floor_data import ARCHIVE, ROOT, SCENES, digest, line

EXPERIMENT = ROOT / "experiments/reasoning"
CACHE = ROOT / "out/reasoning/gap"
CONTINUOUS = ROOT / "out/encoder_v6/continuous"
PLAN_FILE = EXPERIMENT / "gap_plan.json"
PLAN_HASH = "3781f02f2aadec7b70c2a016a264525fb4346fdb356c08d8760065f4025883e2"
PLAN = json.loads(PLAN_FILE.read_bytes())
ACTIONS = tuple(PLAN["training"]["actions_quiet_frames"])
CLOCK = 32_000
TICK = 80_000
HORIZON = 1_600_000
SPLITS = ("train", "validation", "test")


def require(valid, message):
    if not valid:
        raise ValueError(message)


def checked(path, expected):
    require(digest(path) == expected, f"Changed input at {path.name}")


def fingerprint(rows):
    return hashlib.sha256(line(rows).rstrip().encode()).hexdigest()


def verify():
    checked(PLAN_FILE, PLAN_HASH)
    for path, expected in PLAN["sources"].items():
        checked(ROOT / path, expected)


def annotation_archive():
    checked(ARCHIVE, PLAN["annotation_sha256"])
    return ARCHIVE


@dataclass(frozen=True, slots=True)
class Recording:
    meeting: str
    team: str
    split: str
    channels: tuple[str, ...]
    samples: int
    ticks: int

    @property
    def audio(self):
        return SCENES / "audio_samples" / f"{self.meeting}.Mix-Headset.wav"

    @property
    def frames(self):
        return SCENES / "causal" / f"{self.meeting}.npy"

    @property
    def count(self):
        return self.samples // 512

    @property
    def length(self):
        return self.samples * 1_000_000 // 16_000

    def file(self, stage, suffix=".npz"):
        return CACHE / stage / self.split / (self.meeting + suffix)


def sessions(*splits):
    verify()
    require(set(splits) <= set(SPLITS) and splits, "Unknown split")
    pop = PLAN["population"]
    trains = json.loads(
        (ROOT / "experiments/encoder_v6/conversations.json").read_bytes()
    )
    training = set(trains["train"])
    people, teams, records = {}, {}, {}
    for row in json.loads((SCENES / "manifest.json").read_bytes()):
        name, group, part = row["meeting"], row["team"], row["split"]
        if part == "train" and name not in training:
            continue
        require((part == "train") == (name in training), "Misassigned training meeting")
        require(name not in records and part in SPLITS, "Invalid split or recording")
        require(teams.setdefault(group, part) == part, "Team leakage")
        for speaker in row["speakers"].values():
            require(
                speaker and people.setdefault(speaker, group) == group,
                "Speaker leakage",
            )
        records[name] = Recording(
            name,
            group,
            part,
            tuple(sorted(row["speakers"])),
            row["samples"],
            row["ticks"],
        )
    ordered = sorted(records.values(), key=lambda r: r.meeting)
    for part in SPLITS:
        items = [r for r in ordered if r.split == part]
        groups = {r.team for r in items}
        subjects = sum(g in groups for g in people.values())
        require(
            [len(items), len(groups), subjects] == pop[part],
            "Unexpected AMI population",
        )
    rows = sorted((r.split, r.team, r.meeting, r.samples, r.ticks) for r in ordered)
    require(
        fingerprint(rows) == pop["sorted_split_team_meeting_samples_ticks_sha256"]
        and sum(r.count for r in ordered) == pop["whole_32ms_frames"],
        "Continuous study mismatch",
    )
    return [r for r in ordered if r.split in splits]


def atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    with temp.open("wb") as dest:
        writer(dest)
    if path.exists():
        require(digest(path) == digest(temp), f"Refusing to replace {path}")
        temp.unlink()
    else:
        temp.replace(path)


def write_json(path, payload):
    data = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    atomic(path, lambda stream: stream.write(data.encode()))


def manifest(paths):
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(paths)}


def validate_manifest(paths):
    for path, expected in paths.items():
        checked(ROOT / path, expected)


def script_hashes(*names):
    return manifest([ROOT / "scripts" / f"reasoning_gap_{name}.py" for name in names])
