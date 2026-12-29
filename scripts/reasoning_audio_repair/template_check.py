from __future__ import annotations

import os

from .common import WORK, Rejected, offline, require, seal, show
from .generation import DECODER, messages, safe_ids, tokenizer


def examples():
    for turns in range(3, 9):
        for sparse in (False, True):
            slot = turns - 1 if sparse else None
            prior = [f"reply {i}" if i != slot else None for i in range(1, turns)]
            for mode in ("plain", "empty_previous", "empty_final", "repeated"):
                users = [f"request {i}" for i in range(1, turns + 1)]
                if mode == "repeated":
                    users[-1] = users[-2]
                elif mode != "plain":
                    users[-1 if mode == "empty_final" else -2] = ""
                for history in (False, True):
                    prompt = messages(users, prior, history, slot)
                    dialogue = prompt[1:]
                    require([m["content"] for m in dialogue if m["role"] == "user"]
                            == (users if history else users[-1:]), "changed_turns")
                    require([m["content"] for m in dialogue if m["role"] == "assistant"]
                            == ([a for a in prior if a is not None] if history else []), "changed_answers")
                    yield prompt, sparse and history


def verify(vocab):
    prompts = adjacent = 0
    for prompt, sparse in examples():
        ids = safe_ids(vocab, prompt)
        template = vocab.apply_chat_template(prompt, tokenize=True, return_dict=False, add_generation_prompt=True,
                                             enable_thinking=DECODER["enable_thinking"])
        require(ids and list(template) == ids, "tokenizer_disagreement")
        prompts += 1
        adjacent += int(sparse)
    return {"prompts": prompts, "adjacent": adjacent, "files": len(DECODER["tokenizer"])}


def main():
    offline()
    os.environ.update(USE_TORCH="0", USE_TF="0", USE_FLAX="0", TRANSFORMERS_VERBOSITY="error")
    result = verify(tokenizer())
    show({"pin": seal(WORK / "template_check.json", "template", result), **result})


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        show({"rejected": str(error) if isinstance(error, Rejected) else type(error).__name__})
        raise SystemExit(1) from None
