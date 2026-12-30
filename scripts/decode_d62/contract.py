from __future__ import annotations

import json
from pathlib import Path

from scripts.decode_d56 import contract as prior
from scripts.reasoning_audio_repair.common import ROOT, checkpoint, require, sha
from scripts.reasoning_audio_repair.weight_header import unique

PROTOCOL = Path("experiments/decode/d62/protocol.json")
RESULT = Path("experiments/decode/d62/result.json")
OUTPUT = ROOT / "out/decode/d62"
SOURCE = Path("scripts/decode_d62")
TEST_FILE = Path("tests/test_decode_d62.py")
GUARD = prior.GUARD
STAGES = ("synthetic", "run", "score", "verify")
ARMS = ("tiles", "tiles_clip")
ORDER = ("tiles", "tiles", "tiles_clip", "tiles_clip", "tiles", "tiles_clip", "tiles", "tiles", "tiles_clip")
PAIRS = ((1, 2), (4, 3), (6, 5), (7, 8))
ASR_CAPACITY = 8
OFFER = 34
FRAMES = 436_896
RATE = 24_000
CACHE_LIMIT_BYTES = 67_108_864
D56_CONTROL_MEDIAN_NS = 1_676_872_125
D56_CONTROL_WARM_NS = (1_685_593_375, 1_664_050_208, 1_668_150_875, 1_743_448_208)
PAIRED_TILES_LIMIT_NS = -80_000_000
PAIRED_CONTROL_LIMIT_NS = -200_000_000
WARM_MEDIAN_LIMIT_NS = 1_489_400_000
STRICT_REFERENCE_NS = 1_200_000_000
LAST_RELEASE_LIMIT_NS = 80_000_000
LIMITS = {"synthetic": [256, 45], "run": [6144, 360], "score": [256, 60], "verify": [256, 60]}
committed, raw, read, save = prior.committed, prior.raw, prior.read, prior.save


def protocol_path():
    return ROOT / PROTOCOL


def protocol():
    data = raw(protocol_path())
    spec = json.loads(data, object_pairs_hook=unique)
    require(spec["study"] == "D62" and spec["asr_queue_capacity"] == ASR_CAPACITY
            and spec["input"]["asr_queue_capacity"] == ASR_CAPACITY
            and spec["input"]["frozen_d48_modified"] is False
            and spec["attempts"]["order"] == list(STAGES) and spec["limits"] == LIMITS
            and spec["panel"]["arms"] == list(ARMS)
            and spec["panel"]["order"] == list(ORDER)
            and spec["panel"]["pairs"] == list(map(list, PAIRS))
            and spec["panel"]["audit_before_timed"] is True
            and spec["panel"]["audit_arm"] == "tiles_clip"
            and spec["panel"]["audit_scalar_shadow"] is True
            and spec["panel"]["mtp_retire_at_offer_after"] == OFFER
            and spec["panel"]["mtp_retire_before_preview_synthesis"] is True, "d62_protocol")
    eq = spec["gates"]["equivalence"]
    require(eq["offer_after"] == OFFER and eq["frames"] == FRAMES
            and eq["projected_stall_ns"] == 0 and eq["wav_readback"] is True
            and eq["verify_shadow_exact_on_audit"] is True
            and all(eq[k] is True for k in (
                "identical_token_sha256", "identical_text_sha256", "identical_sentence_sha256",
                "identical_signature_sha256", "identical_pcm_sha256",
            )), "d62_equivalence_gate")
    lat = spec["gates"]["latency"]
    require(lat["all_earlier_vs_tiles"] == 4
            and lat["paired_median_vs_tiles_at_most_ns"] == PAIRED_TILES_LIMIT_NS
            and lat["paired_median_vs_control_at_most_ns"] == PAIRED_CONTROL_LIMIT_NS
            and lat["warm_median_at_most_ns"] == WARM_MEDIAN_LIMIT_NS
            and lat["strict_reference_below_ns"] == STRICT_REFERENCE_NS
            and lat["d56_control_median_ns"] == D56_CONTROL_MEDIAN_NS, "d62_latency_gate")
    guard = spec["guard"]
    require(guard["pressure"] == 1 and guard["new_swapouts"] == 0 and guard["swap_growth_mib"] == 0
            and guard["free_swap_mib"] == 810 and guard["stable_seconds"] == 6
            and guard["max_retained_bytes"] == CACHE_LIMIT_BYTES
            and guard["MLX_ENABLE_TF32"] == "0" and guard["HF_HUB_OFFLINE"] == "1", "d62_guard_floors")
    return spec


def protocol_sha256():
    return sha(raw(protocol_path()))


def source_digests():
    files = [protocol_path(), *(sorted((ROOT / SOURCE).glob("*.py")))]
    test_path = ROOT / TEST_FILE
    if test_path.is_file():
        files.append(test_path)
    return {str(p.relative_to(ROOT)): checkpoint(p) for p in files}


def baseline():
    spec = protocol()["authority"]
    original = raw(ROOT / prior.RESULT)
    require(sha(original) == spec["d56_result"], "d56_digest")
    result = json.loads(original, object_pairs_hook=unique)
    require(result["study"] == "D56" and result["matched"] is True and result["public_inputs"] == 1
            and result["plan_sha256"] == spec["d56_plan"] and result["native_sha256"] == spec["d56_native"]
            and result["candidate_sha256"] == spec["d56_candidate_sha256"]
            and result["signature_sha256"] == spec["signature_sha256"]
            and result["pcm_sha256"] == spec["pcm_sha256"]
            and result["samples"] == FRAMES and result["sample_rate"] == RATE
            and result["generated_count"] == 69 and result["prompt_tokens"] == 44
            and result["warm_pairs"] == 4 and result["playback"] is False, "d56_scope")
    return result


def registration():
    require(Path.cwd().resolve() == ROOT and OUTPUT.resolve() == OUTPUT, "workspace")
    spec = protocol()
    auth = spec["authority"]
    require(sha(raw(ROOT / prior.RESULT)) == auth["d56_result"]
            and sha(raw(ROOT / prior.NATIVE)) == auth["d56_native"], "d56_authority")
    return protocol_sha256()
