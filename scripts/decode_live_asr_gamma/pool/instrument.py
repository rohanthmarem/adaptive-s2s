from __future__ import annotations

from pathlib import Path
from shutil import copyfile

from ..efficient.native import ANCHOR
from ..prefix.instrument import one
from .plan import SPEC

CODE = Path(__file__).resolve().parent


def replace_once(text, original, replacement):
    if text.count(original) != 1:
        raise ValueError("Missing or ambiguous pinned native anchor " + original)
    return text.replace(original, replacement)


def rewrite(text):
    text = one(text, '#include "ort-utils.h"', '#include "session.hpp"\n#include "meter.hpp"')
    text = replace_once(text, "ort_create_env(ort_api,", "pool_session::create(ort_api,")
    text = one(text, ANCHOR, "  pool_session::configure(ort_api, ort_session_options);")
    release = "ort_api->ReleaseEnv(ort_env);"
    text = replace_once(text, release, "if (!pool_session::shared()) " + release)
    text = one(text, "  delete ort_allocator;", "  if (pool_session::shared()) " + release, before=True)
    for index, stage in enumerate(SPEC["runtime"]["graphs"]):
        anchor = "ORT_RUN(ort_api, " + stage + "_session,"
        if text.count(anchor) != 1:
            raise ValueError("Ambiguous ORT timing site")
        start = text.index(anchor)
        stop = text.index(";", start)
        original = text[start:stop]
        text = replace_once(text, original, f"pool_meter::measure({index}, [&] {{ return {original}; }})")
    return text


def install(folder):
    path = folder / "moonshine-streaming-model.cpp"
    path.write_text(rewrite(path.read_text()))
    for name in ("session.hpp", "meter.hpp"):
        copyfile(CODE / name, folder / name)
