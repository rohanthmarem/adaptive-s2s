import argparse
import json
import re
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from struct import unpack_from

from benchmark_decode_placement import frozen_inputs
from decode_gguf import HEADERS, read_index
from inkling_decode import ARTIFACTS, Q2, RELEASE, cached_model
from pilot_dataset import _to_tml_messages, build_heldout_eval_rows, make_inkling2_renderer

from inkling_duplex.llm import TinkerInkling, Turn, render_prompt


def template(path):
    header, _ = read_index(path, HEADERS[path.name])
    key = b"tokenizer.chat_template"
    offset = header.index(key) + len(key)
    kind, size = unpack_from("<IQ", header, offset)
    if kind != 8 or offset + 12 + size > HEADERS[path.name].directory_offset:
        raise ValueError("Expected a GGUF chat template string")
    return header[offset + 12 : offset + 12 + size]


def inspect_effort(examples, effort):
    renderer = make_inkling2_renderer(effort)
    local = TinkerInkling(tokenizer=renderer.tokenizer)
    markers = {
        name: renderer.tokenizer.encode_special(name)
        for name in ("message_model", "content_text", "content_thinking", "end_message", "content_model_end_sampling")
    }
    if renderer.stop() != [markers["content_model_end_sampling"]]:
        raise ValueError("The native sampling boundary changed")
    inputs = []
    for example in examples:
        messages = _to_tml_messages(example, include_target=False)
        spans, _ = renderer.render_for_completion(messages)
        ids = [token for span in spans for token in span.span.tokens]
        turns = [Turn(h["role"], h["text"]) for h in example.history]
        turns.append(Turn("user", example.user_text, example.cue_suffix))
        if ids[-1] != markers["end_message"]:
            raise ValueError("Unexpected native prefix boundary")
        for think in (True, False):
            forced = [markers["message_model"]] + ([] if think else [markers["content_text"]])
            existing = local.tokenize(render_prompt(example.system, turns, effort=effort, think=think))
            if existing != ids + forced:
                raise ValueError(f"Prompt mismatch at effort {effort} for {example.example_id}")
        inputs.append(ids)
    if local._client is not None:
        raise RuntimeError("The offline renderer unexpectedly initialized an inference client")
    return markers, sha256(json.dumps(inputs).encode()).hexdigest()


def audit(controls):
    q2, q4 = template(Q2), template(cached_model())
    if q2 != q4:
        raise ValueError("The two GGUFs encode different effort protocols")
    presets = json.loads(re.search(rb"set effort_map = (\{[^}]+\})", q2)[1])
    cases, _ = frozen_inputs(controls)
    cases.extend(build_heldout_eval_rows())
    ordered = {}
    for effort in sorted(set(presets.values())):
        markers, checksum = inspect_effort(cases, effort)
        ordered[str(effort)] = checksum
    if len(set(ordered.values())) != len(ordered):
        raise ValueError("Different effort settings rendered identical inputs")
    upstream = f"https://github.com/ggml-org/llama.cpp/blob/{RELEASE}"
    return {
        "tml_renderers": version("tml-renderers"),
        "gguf_template_sha256": sha256(q2).hexdigest(),
        "gguf_presets": presets,
        "inputs_per_effort": len(cases),
        "unique_efforts": len(ordered),
        "ordered_input_ids_sha256": ordered,
        "special_tokens": markers,
        "native_prompt_ends_in": "end_message",
        "native_stop": ["content_model_end_sampling"],
        "project_extra_prompt_tokens": {
            "think_true": ["message_model"],
            "think_false": ["message_model", "content_text"],
        },
        "generated_tokens": 0,
        "server_source_audit": {
            "release": RELEASE,
            "budget_per_thinking_block": True,
            "privacy_guaranteed_by_reasoning_format": False,
            "inference_tested": False,
        },
        "sources": [
            "https://tinker-docs.thinkingmachines.ai/cookbook/inkling/thinking-effort/",
            "https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/chat_template.jinja",
            f"{upstream}/common/parsers/inkling.cpp#L84-L133",
            f"{upstream}/common/reasoning-budget.cpp#L71-L153",
            f"{upstream}/tools/server/server-common.cpp#L1709-L1755",
            f"{upstream}/tools/server/README.md",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description="Check only input token boundaries and effort settings offline.")
    parser.add_argument("--controls", type=Path, default=ARTIFACTS / "phase4-rows.json")
    args = parser.parse_args()
    print(json.dumps(audit(args.controls), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
