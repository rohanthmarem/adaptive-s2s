from __future__ import annotations

import json
from pathlib import Path

from scripts.decode_d56 import contract as prior
from scripts.reasoning_audio_repair.common import ROOT, require, sha

from .primitive import SIZES
from .score import ARMS, ORDER, PAIRS


PLAN = Path("experiments/decode/d58/plan.json")
PROTOCOL = PLAN.with_name("protocol.json")
PROTOCOL_SHA = "67743dd9e6538bbf33fcc529e97224077b30f47dbd8c923af76332047b12bf65"
RESULT = PLAN.with_name("result.json")
OUTPUT = ROOT / "out/decode/d58"
STAGES = ("synthetic", "primitive", "screen", "export", "verify")
SOURCE = Path("scripts/decode_d58")
GUARD = prior.GUARD
committed, raw, read, save = prior.committed, prior.raw, prior.read, prior.save


def protocol():
    data = raw(PROTOCOL)
    require(sha(data) == PROTOCOL_SHA, "changed_protocol")
    return json.loads(data)


def registration():
    require(Path.cwd() == ROOT and OUTPUT.resolve() == OUTPUT and RESULT.absolute().resolve() == ROOT / RESULT,
            "workspace")
    payload = committed(PLAN)
    spec, plan = protocol(), read(PLAN)
    require(spec["study"] == plan["study"] == "D58" and plan["protocol_sha256"] == PROTOCOL_SHA
            and spec["attempts"]["order"] == list(STAGES) and spec["limits"] == plan["limits"]
            and spec["measurement"]["d56_pairs"] == list(map(list, PAIRS))
            and spec["measurement"]["warm"] == list(map(list, ORDER))
            and spec["measurement"]["first_separate"] == list(ARMS)
            and spec["primitive"]["pairs_k_out"] == list(map(list, SIZES)), "registration")
    paths = {str(p) for p in SOURCE.rglob("*.py")} | {str(PROTOCOL)}
    paths.update(str(p) for p in Path("tests").glob("test_decode_d58*.py"))
    require(plan["sources"].keys() == paths, "d58_coverage")
    for path, digest in plan["sources"].items():
        require(sha(committed(Path(path))) == digest, "source_pin")
    pins = spec["authority"]
    require(prior.registration() == pins["d56_plan"] and sha(committed(prior.NATIVE)) == pins["d56_native"]
            and sha(committed(prior.RESULT)) == pins["d56_result"], "prior_authority")
    return sha(payload)


def baseline():
    spec = protocol()["authority"]
    original = raw(prior.RESULT)
    require(sha(original) == spec["d56_result"], "d56_digest")
    result = json.loads(original)
    require(result["study"] == "D56" and result["matched"] is True and result["public_inputs"] == 1
            and result["plan_sha256"] == spec["d56_plan"] and result["native_sha256"] == spec["d56_native"]
            and result["generated_count"] == 69 and result["prompt_tokens"] == 44
            and result["warm_pairs"] == 4 and result["origin"] == "scheduled_end_of_input"
            and result["ready"] == "queue_release" and result["playback"] is False, "d56_scope")
    return result
