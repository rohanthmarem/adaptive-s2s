from __future__ import annotations

import json
import os
import time
from importlib.metadata import version
from pathlib import Path

from . import generation, recognition
from .audio_only import AUDIO, audio_projection
from .common import CONFIG, check_id, checkpoint, encoded, ordered, pin, require, seal
from .cost import times
from .measure_asr import local_file
from .prefix import envelope


def selected_tasks(prepared):
    path = recognition.PREPARED
    local_file(path)
    require(path.stat().st_size <= 128 * 1024**2, "preparation_size")
    raw = path.read_bytes()
    tasks = audio_projection(raw, check_id(prepared))
    keys = recognition.keys_for(tasks, True)
    require(len(keys) == 6, "pilot_size")
    suffix = b'}},"kind":"prepared","protocol":' + encoded(checkpoint(CONFIG)) + b',"sha256":' + encoded(prepared) + b"}\n"
    require(raw.endswith(suffix), "preparation_footer")
    offsets = list(AUDIO.finditer(raw))
    require([item[2].decode("ascii") for item in offsets] == list(tasks), "pilot_offsets")
    for i, match in enumerate(offsets):
        key = match[2].decode("ascii")
        if key not in keys:
            continue
        start = match.start() + 1 + len(encoded(key)) + 1
        end = offsets[i + 1].start() if i + 1 < len(offsets) else len(raw) - len(suffix)
        body = raw[start:end]
        row = json.loads(body)
        fields = {"reference", "prior", "audio"}
        require(set(row) in (fields, fields | {"absent_prior"}) and encoded(row) == body
                and row["audio"] == tasks[key]["audio"] and len(row["reference"]) == len(row["audio"])
                and all(isinstance(text, str) and text.strip() for text in row["reference"]), "pilot_task")
        tasks[key] = row
    return tasks, keys


def requests(prepared, pilot):
    tasks, keys = selected_tasks(prepared)
    raw, _ = envelope(recognition.recognition_path(True), "asr", checkpoint(CONFIG), check_id(pilot))
    speech = json.loads(raw)
    require(encoded(speech) == raw and speech["prepared"] == prepared and speech["pilot"] is True, "pilot_asr")
    clips = recognition.speech_refs(tasks, keys)
    entries = speech["entries"]
    require(set(entries) == set(clips), "pilot_clips")
    engine = pin(speech["engine"])
    for key, clip in clips.items():
        recognition.validate_entry(entries[key], clip, engine)
    result = []
    for key in keys:
        task = tasks[key]
        batch = generation.arms(task, entries)
        for view in ("asr", "reference"):
            current, history = batch[view + "_current"], batch[view + "_history"]
            users = [entries[clip["sha256"]]["text"] for clip in task["audio"]] if view == "asr" else task["reference"]
            answers = [text for text in task["prior"] if text is not None]
            require(len(current) == 2 and current == [history[0], history[-1]]
                    and history[0] == {"role": "system", "content": generation.DECODER["system"]}
                    and history[-1] == {"role": "user", "content": users[-1]}, "unpaired_current")
            roles = ["system"]
            for answer in task["prior"]:
                roles.append("user")
                if answer is not None:
                    roles.append("assistant")
            roles.append("user")
            require([m["role"] for m in history] == roles, "role_order")
            require([m["content"] for m in history if m["role"] == "user"] == users
                    and [m["content"] for m in history if m["role"] == "assistant"] == answers
                    and len(history) == 1 + len(users) + len(answers), "unaligned_prompt")
        result.extend((key, arm, batch[arm]) for arm in ordered(batch, "arms_" + key))
    return tasks, entries, result


def identities(vocab):
    stops = [vocab.convert_tokens_to_ids(marker) for marker in generation.DECODER["stops"]]
    require(len(stops) == len(set(stops)) == 2 and set(stops) <= set(vocab.all_special_ids)
            and all(type(k) is int and k >= 0 for k in [vocab.pad_token_id, *stops]), "stop_ids")
    return {"pad": vocab.pad_token_id, "stops": stops}


def prompt_record(vocab, prompt):
    ids = generation.safe_ids(vocab, prompt)
    official = vocab.apply_chat_template(prompt, tokenize=True, return_dict=False, add_generation_prompt=True,
                                         enable_thinking=generation.DECODER["enable_thinking"])
    require(ids and ids == list(official) and vocab.pad_token_id not in ids
            and all(type(k) is int and k >= 0 for k in ids), "template_drift")
    return {"messages": pin(prompt), "ids": pin(ids), "length": len(ids)}


def prompt_path():
    return recognition.WORK / "pilot_prompts.json"


def environment():
    return {"generation": checkpoint(Path(generation.__file__)),
            "decoder": pin(generation.DECODER),
            "software": {name: version(name) for name in ("transformers", "tokenizers", "jinja2")}}


def prepare(prepared, pilot, full, vocab):
    _, clips, items = requests(prepared, pilot)
    rows = [{"key": key, "arm": arm, **prompt_record(vocab, prompt)} for key, arm, prompt in items]
    require(len(rows) == len({(row["key"], row["arm"]) for row in rows}) == 24, "pilot_schedule")
    return {"prepared": prepared, "pilot_asr": pilot, "full_asr": check_id(full), "environment": environment(),
            "clips": len(clips), "rows": rows, **identities(vocab)}


def prompt_summary(record):
    sizes = [row["length"] for row in record["rows"]]
    maximum = generation.DECODER["max_prompt_tokens"]
    eligible = sum(value <= maximum for value in sizes)
    return {"tasks": len({row["key"] for row in record["rows"]}), "clips": record["clips"],
            "requests": len(sizes), "total_tokens": sum(sizes), "lengths": times(sizes),
            "eligible": eligible, "overflow": len(sizes) - eligible,
            "maximum_new_tokens": eligible * generation.DECODER["new_tokens"]}


def run(prepared, pilot, full):
    start = time.perf_counter_ns()
    path = prompt_path()
    require(path.resolve() == recognition.WORK.resolve() / path.name and not path.exists() and not path.is_symlink(), "existing_prompt_receipt")
    os.environ.update(USE_TORCH="0", USE_TF="0", USE_FLAX="0", TRANSFORMERS_VERBOSITY="error")
    vocab = generation.tokenizer()
    loaded = time.perf_counter_ns()
    record = prepare(prepared, pilot, full, vocab)
    digest = seal(path, "prompt_gate", record)
    raw, _ = envelope(path, "prompt_gate", checkpoint(CONFIG), digest)
    require(raw == encoded(record), "changed_prompt_receipt")
    return {"pin": digest, **prompt_summary(record), "tokenizer_ns": loaded - start,
            "total_ns": time.perf_counter_ns() - start}
