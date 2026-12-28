from pathlib import Path
from types import SimpleNamespace

from scripts import policy_delivery_common as prior
from scripts import policy_grid_common as grid
from scripts import policy_grid_export as previous
from scripts.policy_reply_audit import committed, git
from scripts.policy_reply_mask import fingerprint, parse, require, sha

DIRECTORY = Path("experiments/policy/guidance")
PROTOCOL = DIRECTORY / "protocol.json"
PLAN = parse(PROTOCOL.read_bytes())
ROOT = Path(PLAN["release"]["root"])
PHASES = grid.PHASES
MODES = tuple(PLAN["modes"])
NEW = ("direct", "steered")
SELECTORS = tuple(PLAN["selectors"])
MAIN, WIDE = SELECTORS[:2]
ARMS = tuple(PLAN["conditions"])
FOCUS, CONTROL = PLAN["scoring"]["primary"]
FILES = tuple(PLAN["release"]["private"])
SOURCES = (PROTOCOL,) + tuple(
    Path("scripts") / f"policy_guidance{suffix}.py"
    for suffix in ("", "_common", "_export", "_score")
)
RECEIPTS = ("guidance_predictions", "guidance_test")
LOCKS = ("tables", "language", "pool_grid", "pool_posteriors", "pool_test", "guidance_dev")
TEST_LOCKS = ("guidance_plan", "guidance_predictions", "pool_grid", "pool_test", "test")


def registration():
    paths = [*map(str, SOURCES), *PLAN["pins"]]
    head = git("rev-parse", *(f"HEAD:{name}" for name in paths)).splitlines()
    local = git("hash-object", "--no-filters", "--", *paths).splitlines()
    spec = parse(prior.receipt("guidance_plan").read_bytes())
    require(
        len(head) == len(paths) and head == local
        and all(sha(Path(name).read_bytes()) == pin for name, pin in PLAN["pins"].items())
        and SELECTORS == (spec["main"], spec["wide"], *spec["others"], "requested", "swapped")
        and set(SELECTORS[:-2]) <= set(grid.PREDICTORS)
        and MAIN == grid.ARMS[2] and WIDE == grid.WIDE
        and ARMS == tuple(f"{m}.{s}" for m in MODES for s in SELECTORS)
        + ("text", "plain", "uniform")
        and (FOCUS, CONTROL) == ("steered." + MAIN, "existing." + MAIN)
        and MODES == ("steered", "existing", "direct") and len(set(ARMS)) == 27
        and grid.LABELS[0] == "neutral" and PLAN["mask"]["repeats"] == grid.PLAN["mask"]["repeats"]
        and all(
            PLAN["scoring"][k] == grid.PLAN["scoring"][k]
            for k in ("bounds", "draws", "seed", "overlap", "ceiling_diagnosis")
        ),
        "Inconsistent or uncommitted guidance review",
    )
    return {
        "schema": PLAN["schema"], "prior": grid.registration(),
        "sources": {str(path): sha(path.read_bytes()) for path in SOURCES},
    }


def ledger_binding(predictions, test):
    names = set(LOCKS + TEST_LOCKS + RECEIPTS)
    raw = {name: committed(prior.receipt(name)) for name in names}
    digests = {name: sha(data) for name, data in raw.items()}
    record, result = (parse(raw[name]) for name in RECEIPTS)
    stamp = record["inputs"]
    require(
        [digests[k] for k in RECEIPTS] == [predictions, test]
        and stamp["plan"] == digests["guidance_plan"]
        and stamp["locks"] == {k: digests[k] for k in LOCKS}
        and stamp["stops"] == parse(raw["language"])["stops"]
        and stamp["rows"] == PLAN["panel"]["pairs"]
        and 0 <= record["failures"] <= stamp["physical"] <= PLAN["panel"]["scheduled"]
        and prior.digest(stamp["schedule"]) and prior.digest(record["digest"])
        and result["locks"] == {k: digests[k] for k in TEST_LOCKS}
        and record["design"] == result["design"] == grid.POOL["design_sha256"]
        and set(result["arms"]) == set(ARMS) - {"uniform"}
        and result["families"] == PLAN["panel"]["families"]
        and result["promotion"] is result["semantic_review"] is False
        and stamp["code"]["scripts/v6_delivery_guidance.py"]
        == PLAN["pins"]["scripts/v6_delivery_guidance.py"]
        and result["code"]["scripts/v6_delivery_guidance_score.py"]
        == PLAN["pins"]["scripts/v6_delivery_guidance_score.py"],
        "Unreleased or inconsistent guidance ledger",
    )
    return record, result


def archive(receipt):
    raw = committed(grid.DIRECTORY / "score.json")
    require(sha(raw) == PLAN["prior"]["score"], "Changed prior grid score")
    report = parse(raw)
    binding = grid.release(PLAN["prior"]["release"])
    for phase in PHASES:
        binding[phase] = sha(committed(grid.DIRECTORY / f"{phase}.jsonl"))
    require(
        report["binding"] == binding
        and binding["pool_grid"] == receipt["inputs"]["locks"]["pool_grid"],
        "Prior report and generation locks disagree",
    )
    original, link = grid.archive()
    history = grid.read_file(binding, "linkage")
    cases = report["case_support"]
    require(
        cases["pairs"] == link["pairs"] and cases["cells"] == history["cells"]
        and cases["wording"] == original["case_support"]["wording"]
        and cases["input_overlap"] == history["input_overlap"]
        and len(history["choices"]) == PLAN["panel"]["recordings"]
        and all(
            cases["choices"][arm] == [row[arm] for row in history["choices"]]
            for arm in grid.ARMS[:-1]
        ),
        "Panel words or saved decisions changed",
    )
    known = previous.previous(link)
    initial = {v[0]: v for v in original["case_support"]["responses"]}
    grades = {
        ident: initial[state["key"]] for ident, state in known.items() if state["key"]
    }
    for meta, row in zip(link["pairs"], history["cells"], strict=True):
        for cell in row:
            ident = grid.sequence(meta["wording"], cell)
            state = previous.status(cell)
            if ident:
                require(known.setdefault(ident, state) == state, "Old token identity changed")
            if state["key"]:
                response = cases["responses"][ident][:5]
                require(
                    response[0] == state["key"] and grades.setdefault(ident, response) == response,
                    "Different prior grades on the same identity",
                )
    return SimpleNamespace(
        original=original, link=link, history=history, report=report, known=known, grades=grades,
        panel=link["pairs"], wording=cases["wording"],
    )


def release(manifest_sha):
    raw = (ROOT / "manifest.json").read_bytes()
    require(prior.digest(manifest_sha) and sha(raw) == manifest_sha, "Unreleased guidance export")
    manifest = parse(raw)
    require(
        set(manifest) == {"files", "evidence", *RECEIPTS}
        and manifest["evidence"] == registration()
        and all(prior.digest(manifest[k]) for k in RECEIPTS)
        and set(manifest["files"]) == set(FILES)
        and all(map(prior.digest, manifest["files"].values())),
        "Unbound guidance export",
    )
    return manifest | {"release": manifest_sha}


def read_file(binding, name):
    require(
        name in FILES and (name == "novel" or all(phase in binding for phase in PHASES)),
        "Two ballot locks required for linkage",
    )
    raw = (ROOT / f"{name}.json").read_bytes()
    require(sha(raw) == binding["files"][name], "Projection changed after release")
    return parse(raw)


def mask(novel, phase):
    require(
        phase in PHASES and isinstance(novel, dict) and len(novel) <= PLAN["panel"]["scheduled"]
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
    repeat = set(sorted(keys, key=lambda key: order("repeat", key))[:PLAN["mask"]["repeats"]])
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
