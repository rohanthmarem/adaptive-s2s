from pathlib import Path

from scripts import policy_delivery_common as prior
from scripts.policy_reply_audit import committed, git
from scripts.policy_reply_mask import fingerprint, parse, require, sha

DIRECTORY = Path("experiments/policy/grid")
PROTOCOL = DIRECTORY / "protocol.json"
PLAN = parse(PROTOCOL.read_bytes())
ROOT = Path(PLAN["release"]["root"])
PHASES = ("content", "affect")
ARMS = tuple(PLAN["conditions"])
WIDE, HARD = ARMS[:2]
LABELS = prior.LABELS
POOL = parse(prior.receipt("pool_plan").read_bytes())
PREDICTORS = tuple(k + ".original" for k in prior.PLAN["recognition"]["models"]) + tuple(
    f"{name}.{mode}" for name in POOL["sources"] for mode in POOL["models"]
)
FILES = tuple(PLAN["release"]["private"])
SOURCES = (PROTOCOL,) + tuple(
    Path("scripts") / f"policy_grid{suffix}.py"
    for suffix in ("", "_common", "_export", "_score")
)
LOCKS = (
    "pool_posteriors", "pool_dev", "predictions", "requested", "test", "pool_plan",
    "duplicate_check",
)
PRODUCERS = (
    "scripts/v6_delivery_pool_grid.py", "scripts/v6_delivery_pool.py",
    "scripts/v6_duplicate_score.py",
)


def registration():
    sources = list(map(str, SOURCES))
    head = git("rev-parse", *(f"HEAD:{name}" for name in sources)).splitlines()
    local = git("hash-object", "--no-filters", "--", *sources).splitlines()
    original = prior.registration()
    study = POOL["primary"]
    require(
        len(head) == len(SOURCES) and head == local
        and sha(prior.receipt("pool_plan").read_bytes()) == PLAN["pool_design"]
        and sha(prior.PROTOCOL.read_bytes()) == PLAN["prior"]["protocol"]
        and POOL["design_sha256"] == original["design"]
        and (WIDE, HARD) == (study["arm"], study["control"])
        and ARMS[2] == POOL["width_control"]
        and len(ARMS) == len(set(ARMS)) == 8 and ARMS[-1] == "oracle"
        and set(ARMS[:-1]) <= set(PREDICTORS) and len(PREDICTORS) == 21
        and PLAN["mask"]["repeats"] == prior.RULES["mask"]["repeats"]
        and PLAN["scoring"]["draws"] == study["bootstrap"] == prior.PLAN["primary"]["bootstrap"]
        and PLAN["scoring"]["seed"] == study["seed"] == prior.PLAN["primary"]["seed"]
        and PLAN["panel"]["pairs"] == study["denominator"] == prior.RULES["inclusion"]["pairs"]
        and PLAN["panel"]["codes"] == len(LABELS),
        "Uncommitted or inconsistent audit design",
    )
    return {
        "schema": PLAN["schema"],
        "prior_score": PLAN["prior"]["score"],
        "prior_sources": original,
        "sources": {str(path): sha(path.read_bytes()) for path in SOURCES},
    }


def archive():
    raw = committed(prior.DIRECTORY / "score.json")
    require(sha(raw) == PLAN["prior"]["score"], "Different original semantic scores")
    old = parse(raw)
    binding = old["binding"]
    require(
        binding["release"] == PLAN["prior"]["release"]
        and all(
            sha(committed(prior.DIRECTORY / f"{phase}.jsonl")) == binding[phase]
            for phase in prior.PHASES
        ),
        "Unsealed prior ballots",
    )
    projection = prior.read_linkage(binding)
    cases = old["case_support"]
    require(
        projection["pairs"] == cases["panel"]
        and projection["training"] == old["training"]
        and projection["reservations"] == old["reservations"]
        and set(projection["arms"]) == set(prior.ARMS),
        "Changed prior panel",
    )
    return old, projection


def ledger_binding(digest):
    raw = committed(prior.receipt("pool_grid"))
    require(prior.digest(digest) and sha(raw) == digest, "Expected owner-released grid receipt")
    record = parse(raw)
    require(
        record["locks"] == {name: sha(committed(prior.receipt(name))) for name in LOCKS}
        and record["code"] == {name: sha(committed(Path(name))) for name in PRODUCERS}
        and record["design"] == POOL["design_sha256"]
        and record["locks"]["pool_plan"] == PLAN["pool_design"]
        and record["stops"] == parse(committed(prior.receipt("language")))["stops"]
        and all(prior.digest(record[k]) for k in ("digest", "grid", "assignment", "sources"))
        and record["logical"] == 2 * PLAN["panel"]["cells"]
        and record["selected"] == len(PREDICTORS) * PLAN["panel"]["recordings"],
        "Unbound or incomplete grid receipt",
    )
    return record


def release(manifest_sha):
    raw = (ROOT / "manifest.json").read_bytes()
    require(prior.digest(manifest_sha) and sha(raw) == manifest_sha, "Changed owner release")
    manifest = parse(raw)
    require(
        set(manifest) == {"files", "evidence", "pool_grid"}
        and manifest["evidence"] == registration()
        and prior.digest(manifest["pool_grid"])
        and set(manifest["files"]) == set(FILES)
        and all(map(prior.digest, manifest["files"].values())),
        "Invalid release binding",
    )
    return manifest | {"release": manifest_sha}


def read_file(binding, name):
    require(
        name in FILES and (name == "novel" or all(phase in binding for phase in PHASES)),
        "Missing ballot locks",
    )
    raw = (ROOT / f"{name}.json").read_bytes()
    require(sha(raw) == binding["files"][name], "Changed sealed projection")
    return parse(raw)


def sequence(wording, row):
    return fingerprint([wording, row["tokens"]]) if row["tokens"] is not None else None


def identity(wording, row):
    return sequence(wording, row) if row["key"] is not None else None


def mask(novel, phase):
    require(
        phase in PHASES and isinstance(novel, dict) and len(novel) <= PLAN["panel"]["cells"]
        and all(
            prior.digest(digest) and isinstance(pair, list) and len(pair) == 2
            and all(isinstance(x, str) and x.strip() for x in pair)
            for digest, pair in novel.items()
        ),
        "Invalid masked inventory",
    )

    def order(salt, key):
        return fingerprint([PLAN["schema"], phase, salt, key])

    keys = sorted(novel, key=lambda key: order("order", key))
    repeat = sorted(keys, key=lambda key: order("repeat", key))[:PLAN["mask"]["repeats"]]
    rows = []
    for i, key in enumerate(keys):
        rows.append(key)
        other = keys[(i + len(keys) // 2) % len(keys)]
        if other in repeat:
            rows.append(other)
    return {f"{phase[0].upper()}{i:04d}": key for i, key in enumerate(rows, 1)}


def unmask(rows, phase, codes):
    first, agreement = prior.unmask(rows, phase, codes)
    return {key: first[fingerprint(key)] for key in rows.values()}, agreement
