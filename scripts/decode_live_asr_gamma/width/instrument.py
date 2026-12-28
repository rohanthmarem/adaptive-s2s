from __future__ import annotations

from shutil import copyfile

from ..pool.instrument import replace_once
from ..prefix.instrument import one
from .plan import CODE, GRAPHS, TARGETS


def rewrite(text):
    text = one(text, '#include "ort-utils.h"', '#include "session.hpp"\n#include "meter.hpp"')
    for index, name in enumerate(TARGETS):
        line = f"ort_api, ort_env, ort_session_options, {name}_path.c_str(),"
        anchor = "  RETURN_ON_ERROR(ort_session_from_path(\n      " + line
        options = name + "_width_options"
        configure = f"  auto {options} = width_session::configure(ort_api, ort_session_options, {index});"
        scoped = anchor.replace("ort_session_options,", options + ".get(),")
        text = replace_once(text, anchor, configure + "\n" + scoped)
    for index, stage in enumerate(GRAPHS):
        anchor = "ORT_RUN(ort_api, " + stage + "_session,"
        if text.count(anchor) != 1:
            raise ValueError("Ambiguous stage")
        start = text.index(anchor)
        original = text[start:text.index(";", start)]
        text = replace_once(text, original, f"width_meter::measure({index}, [&] {{ return {original}; }})")
    return text


def install(folder):
    model = folder / "moonshine-streaming-model.cpp"
    model.write_text(rewrite(model.read_text()))
    for name in ("meter.hpp", "session.hpp"):
        copyfile(CODE / name, folder / name)


def timeline(source):
    anchor = '                    "first": first, "stop": stop, "last_voice": round(taker.last_voice * RATE),'
    return one(source, anchor, '                    "clock_ns": [origin, due, began, entry, returned, drained],')
