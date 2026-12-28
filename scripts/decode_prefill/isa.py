from __future__ import annotations

import struct

from decode_kernels import streaming
from decode_kernels.analysis import valid
from decode_kernels.isa import text_range


def outer_word(word):
    return word & 0xFFE0001C == 0x80800000


def audit(disassembly, image):
    start, size = text_range(image)
    code = image[start:start + size]
    raw = sum(outer_word(word) for word, in struct.iter_unpack("<I", code))
    names = {"_d16_vector_bytes:": streaming.WIDTH + ":", "_d16_outer:": streaming.KERNEL + ":"}
    commands = "\n".join(names.get(row, row) for row in disassembly.splitlines())
    bodies = streaming.parse(commands, code)
    outer = bodies[streaming.KERNEL]
    tiles = []
    for pc, (word, op, args) in outer.items():
        if op == "bl" and args.endswith("; symbol stub for: ___arm_tpidr2_save"):
            outer[pc] = word, op, "___arm_tpidr2_save"
        if outer_word(word):
            valid(op == "fmopa", "not_single_precision_outer")
            tiles.append(word & 3)
        elif op == "fmopa":
            raise ValueError("widening_outer")
    valid(raw == len(tiles) and set(tiles) == set(range(4)), "partial_fp32_program")
    width = streaming.walk(bodies[streaming.WIDTH])
    body = streaming.walk(outer)
    valid(width["rdsvl"] == 1 and width["starts"] == width["abi_tpidr2_save"] == 0, "streaming_width")
    valid(body["starts"] and body["stops"] and not body["umopa"], "streaming_bounds")
    return {"fmopa": raw, "outer": body, "vector_bytes": width, "negative_controls": streaming.self_check()}
