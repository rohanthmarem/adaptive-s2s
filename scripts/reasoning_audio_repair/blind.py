from __future__ import annotations

import json


def model_messages(instruction, row):
    if set(row) != {"id", "dialogue", "candidate", "criteria"}:
        raise ValueError("unexpected_fields")
    dialogue = row["dialogue"]
    if type(dialogue) is not list or len(dialogue) % 2 != 1:
        raise ValueError("invalid_dialogue")
    for i, value in enumerate(dialogue):
        if (type(value) is not dict or set(value) != {"role", "content"}
                or value["role"] != ("user" if i % 2 == 0 else "assistant")
                or type(value["content"]) is not str):
            raise ValueError("invalid_turn")
    criteria = row["criteria"]
    if (type(row["candidate"]) is not str or type(criteria) is not list
            or not criteria or not all(type(s) is str and s.strip() for s in criteria)):
        raise ValueError("invalid_question")
    fields = {"dialogue": dialogue, "candidate": row["candidate"], "criteria": criteria}
    payload = json.dumps(fields, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
    if row["id"] in payload:
        raise ValueError("join_key_visible")
    payload = payload.replace("<", "\\u003c").replace(">", "\\u003e")
    return [{"role": "system", "content": instruction}, {"role": "user", "content": payload}]
