from __future__ import annotations

import json


def model_messages(instruction, row):
    if set(row) != {"id", "dialogue", "candidate", "criteria"}:
        raise ValueError("unexpected_fields")
    dialogue = row["dialogue"]
    if type(dialogue) is not list or not dialogue or len(dialogue) == 2:
        raise ValueError("invalid_dialogue")
    for i, value in enumerate(dialogue):
        role = "user" if i % 2 == 0 or i == len(dialogue) - 1 else "assistant"
        if (type(value) is not dict or set(value) != {"role", "content"}
                or value["role"] != role
                or type(value["content"]) is not str or not value["content"].strip()):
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
