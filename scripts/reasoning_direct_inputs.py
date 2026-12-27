from __future__ import annotations

import importlib.util
from collections import Counter
from importlib.metadata import distribution

from reasoning_direct import ARMS, FORCED_TEXT, SECOND_READING, order, prepare
from reasoning_direct_data import clips
from reasoning_direct_store import digest, file_hash, frozen, implementation, rank, read, require, save


def inputs(study, phase):
    selected = clips(study, phase)
    sources = study.load(phase + "_asr", ("audio",))
    data = {(r["clip"], r["view"]): r["text"] for r in sources}
    expected = {(clip["id"], "raw") for clip in selected}
    if phase == "dev":
        expected |= {(clip["id"], "prefix") for clip in selected}
    require(len(sources) == len(data) and set(data) == expected, "Incomplete ASR views")
    if phase == "dev":
        allowed = {r["id"] for r in selected}
        script = {r["id"]: r["question"] for r in study.load("questions", ()) if r["id"] in allowed}
        require(set(script) == allowed, "Missing script control")
        data.update({(key, "script"): value for key, value in script.items()})
    return data


def schedule(data):
    for view in ("raw", "script", "prefix"):
        keys = sorted(key for key, name in data if name == view)
        for position, clip in enumerate(keys):
            for arm in order(position):
                if view != "prefix" or arm.name in ("brief", "native"):
                    yield clip, view, arm


def validate_plan(rows, data):
    expected = list(schedule(data))
    lookup = {}
    for i, (row, (clip, view, arm)) in enumerate(zip(rows, expected, strict=True)):
        require(row["index"] == i and row["clip"] == clip and row["view"] == view
                and row["arm"] == arm.name and row["mode"] == ("native" if arm.native else "direct")
                and row["key"] == rank("request", f"{clip}/{view}/{arm.name}")
                and row["text_sha256"] == digest(data[clip, view]), "Request identity drift")
        require(row["status"] in ("ready", "empty", "reserved_marker", "too_long", "too_short"),
                "Unknown request state")
        ids, n = row["ids"], row["prefix"]
        if row["status"] != "ready":
            require(not ids, "Unavailable prompt was serialized")
            continue
        require(n > 1 and n + 3 <= len(ids) == row["length"] <= 256 and ids[n-2:n] == [200000, 200004],
                "Decoder input boundary error")
        suffix = [200010] if arm.native else [200010, *FORCED_TEXT]
        require(ids[-len(suffix):] == suffix and all(type(t) is int and 0 <= t < 199998
                for t in ids[n:-len(suffix)]), "Nonordinary content or wrong opener")
        lookup[clip, view, arm.name] = ids
    for clip, view in data:
        native, blocked = (lookup.get((clip, view, name)) for name in ("native", "blocked"))
        if native and blocked:
            require(native + list(FORCED_TEXT) == blocked, "Private channel pair mismatch")


def build(data, vocab):
    planned = []
    for idx, (clip, view, arm) in enumerate(schedule(data)):
        text = data[clip, view]
        request = prepare(text, arm, vocab)
        key = rank("request", f"{clip}/{view}/{arm.name}")
        mode = "native" if arm.native else "direct"
        if request.status == "ready":
            _, mode, _, _ = request.decoder_record(key)
        planned.append({
            "index": idx, "key": key, "clip": clip, "view": view, "arm": arm.name, "mode": mode,
            "status": request.status, "prefix": request.prefix_tokens, "length": request.input_tokens,
            "text_sha256": digest(text), "ids": list(request.ids),
        })
    validate_plan(planned, data)
    return planned


def tokens(study, phase):
    from reasoning_branch_tokens import Vocabulary

    frozen("scripts/reasoning_direct.py", "scripts/reasoning_branch_tokens.py", "src/inkling_duplex/llm.py")
    data = inputs(study, phase)
    rows = build(data, Vocabulary())
    save(study.local(phase + "_candidate"), {
        "asr": file_hash(study.public(phase + "_asr")), "code": implementation("inputs"),
        "requests": rows,
    })
    print({"scheduled": len(rows)})


def official_runtime():
    package = distribution("tml-renderers")
    require(package.version == "0.5.2", "Unexpected official renderer version")
    binary = package.locate_file("tml_renderers/_tml_renderers.abi3.so")
    spec = importlib.util.spec_from_file_location("_tml_renderers", binary)
    require(spec is not None and spec.loader is not None, "No official TML extension")
    runtime = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime)
    return runtime, {"version": package.version, "extension_sha256": file_hash(binary)}


def official_ids(runtime, renderer, arm, text):
    def message(kind, value):
        return runtime.Message(author=runtime.Author(kind=kind), content=runtime.Text(text=value))

    body = text + SECOND_READING + text if arm.repeat else text
    messages = [message(runtime.AuthorKind.System, arm.system), message(runtime.AuthorKind.User, body)]
    spans, _ = renderer.render_for_completion(messages)
    ids = [int(t) for span in spans for t in span.span.tokens]
    require(ids[-1:] == [200010] and renderer.stop() == [200006], "Official renderer boundary changed")
    return ids if arm.native else ids + list(FORCED_TEXT)


def parity(study, phase):
    frozen("scripts/reasoning_direct.py", "src/inkling_duplex/llm.py")
    data = inputs(study, phase)
    draft = read(study.local(phase + "_candidate"))
    require(draft["asr"] == file_hash(study.public(phase + "_asr"))
            and draft["code"] == implementation("inputs"), "Stale candidate plan")
    rows = draft["requests"]
    validate_plan(rows, data)
    runtime, version = official_runtime()
    verified = 0
    for effort in sorted({arm.effort for arm in ARMS}):
        renderer = runtime.Inkling2(effort=effort)
        for row, (clip, view, arm) in zip(rows, schedule(data), strict=True):
            if arm.effort != effort or row["status"] in ("empty", "reserved_marker"):
                continue
            ids = official_ids(runtime, renderer, arm, data[clip, view])
            require(len(ids) == row["length"], "Official input length changed")
            if row["status"] == "ready":
                require(ids == row["ids"], "TML token mismatch")
                verified += 1
            else:
                require(len(ids) > 256 or len(ids) < row["prefix"] + 3, "Unexplained exclusion")
        del renderer
    summary = {
        "requests": len(rows), "verified": verified, "status": Counter(r["status"] for r in rows),
        "renderer": version, "code": draft["code"],
    }
    require(verified == summary["status"]["ready"], "Incomplete parity check")
    study.seal(phase + "_plan", rows, summary, (phase + "_asr",))
    print({"requests": len(rows), "parity_verified": verified})
