from __future__ import annotations

import re
import struct
from collections import deque

from .analysis import valid

WIDTH = "__Z15streaming_bytesv"
KERNEL = "__Z13outer_productPKhS0_Pjmmm"
SM = 1
ZA = 2
START = {0xD503437F: SM, 0xD503457F: ZA, 0xD503477F: SM | ZA}
STOP = {0xD503427F: SM, 0xD503447F: ZA, 0xD503467F: SM | ZA}
RETURN = {0xD65F03C0, 0xD65F0BFF, 0xD65F0FFF}
HINTS = {0xD503201F, 0xD503233F, 0xD503237F, 0xD50323BF, 0xD50323FF, 0xD503245F}
LINE = re.compile(r"^([0-9a-fA-F]{8,16})\s+([0-9a-fA-F]{8})\s+(\S+)(?:\s+(.*))?$")


def parse(text, image):
    symbols = {WIDTH: {}, KERNEL: {}}
    active = None
    for line in text.splitlines():
        if line.endswith(":"):
            active = symbols.get(line[:-1])
            continue
        if active is None or not line.strip():
            continue
        match = LINE.fullmatch(line.strip())
        valid(match is not None, "unparsed_instruction")
        address, code, op, args = match.groups()
        pc = int(address, 16)
        valid(pc not in active and pc % 4 == 0, "bad_address")
        valid(not op.startswith(".") and "unknown" not in op.lower(), "unknown_opcode")
        active[pc] = int(code, 16), op, (args or "").strip()
    for symbol, body in symbols.items():
        valid(body and sorted(body) == list(range(min(body), max(body) + 4, 4)), "incomplete_" + symbol)
        raw = b"".join(struct.pack("<I", body[pc][0]) for pc in sorted(body))
        valid(raw in image, "disassembly_image_mismatch")
    valid(max(symbols[WIDTH]) < min(symbols[KERNEL]), "invalid_function_layout")
    return symbols


def destination(pc, word, bits, shift):
    field = word >> shift & ((1 << bits) - 1)
    if field & (1 << (bits - 1)):
        field -= 1 << bits
    return pc + 4 * field


def walk(body):
    work = deque([(min(body), 0)])
    visited = {}
    starts = stops = returns = branches = helper = umopa = width = 0
    while work:
        pc, state = work.popleft()
        valid(pc in body, f"out_of_symbol_{pc:x}")
        if pc in visited:
            valid(visited[pc] == state, f"ambiguous_mode_{pc:x}")
            continue
        visited[pc] = state
        word, op, args = body[pc]
        major = word >> 25 & 15
        if word in RETURN:
            valid(state == 0, f"unbalanced_return_{pc:x}")
            returns += 1
            continue
        if word in START:
            bits = START[word]
            valid(state & bits == 0, f"duplicate_start_{pc:x}")
            state |= bits
            starts += 1
        elif word in STOP:
            bits = STOP[word]
            valid(state & bits == bits, f"duplicate_stop_{pc:x}")
            state &= ~bits
            stops += 1
        elif word & 0xFC000000 == 0x94000000:
            valid(op == "bl" and args == "___arm_tpidr2_save" and not (state & ZA), f"unknown_call_{pc:x}")
            helper += 1
        elif word & 0xFC000000 == 0x14000000:
            work.append((destination(pc, word, 26, 0), state))
            branches += 1
            continue
        elif word & 0xFF000000 == 0x54000000 or word & 0x7E000000 == 0x34000000:
            work.append((destination(pc, word, 19, 5), state))
            branches += 1
        elif word & 0x7E000000 == 0x36000000:
            work.append((destination(pc, word, 14, 5), state))
            branches += 1
        elif word in HINTS or word & 0xFFFFFFE0 in (0xD53BD0A0, 0xD51BD0A0):
            pass
        elif major in (1, 3, 10, 11):
            raise ValueError(f"unknown_control_{pc:x}_{word:x}")
        elif word & 0xFFFFF800 == 0x04BF5800:
            valid(op == "rdsvl", "unexpected_svl")
            width += 1
        elif major == 2:
            valid(state & SM, f"sve_outside_streaming_{pc:x}_{word:x}")
        elif major == 0:
            valid(word >> 31 and state == SM | ZA, f"matrix_without_za_{pc:x}")
            if word & 0xFFE0001C == 0xA1A00000:
                umopa += 1
        elif state & SM:
            valid(major not in (7, 15), f"simd_in_stream_{pc:x}")
            valid(not (major in (4, 6, 12, 14) and word & (1 << 26)), f"simd_transfer_{pc:x}")
        work.append((pc + 4, state))
    valid(returns > 0, "no_exit")
    valid(all(pc in visited or record[0] in HINTS for pc, record in body.items()), "unclassified_path")
    return dict(
        reachable=len(visited), returns=returns, starts=starts, stops=stops, direct_branches=branches,
        abi_tpidr2_save=helper, umopa=umopa, rdsvl=width,
    )


def audit(text, image, expected_umopa):
    bodies = parse(text, image)
    width = walk(bodies[WIDTH])
    kernel = walk(bodies[KERNEL])
    valid(width["rdsvl"] == 1 and not width["starts"] and not width["abi_tpidr2_save"], "width_contract")
    valid(kernel["umopa"] == expected_umopa and expected_umopa >= 4, "incomplete_umopa")
    valid(kernel["starts"] and kernel["stops"], "missing_streaming_edges")
    return {"streaming_bytes": width, "outer_product": kernel}


def self_check():
    def decode(words):
        return walk({4 * i: (word, "instruction", "") for i, word in enumerate(words)})

    start, stop, ret = 0xD503477F, 0xD503467F, 0xD65F03C0
    cntd, dot = 0x04E0E3E9, 0xA1A10000
    accepted = decode([start, cntd, dot, 0x54FFFFE1, stop, ret])
    valid(accepted["umopa"] == 1 and accepted["direct_branches"] == 1, "valid_loop_rejected")
    cases = [
        ([cntd, start, stop, ret], "sve_outside"),
        ([start, stop, cntd, ret], "sve_outside"),
        ([0xB4000040, start, cntd, stop, ret], "sve_outside"),
        ([0x36000040, start, cntd, stop, ret], "sve_outside"),
        ([0x54000040, start, cntd, stop, ret], "sve_outside"),
        ([start, ret], "unbalanced_return"),
        ([0xD503437F, dot, stop, ret], "matrix_without"),
        ([0xD61F0000, ret], "unknown_control"),
        ([0x94000002, ret], "unknown_call"),
        ([0x14000004, ret], "out_of_symbol"),
        ([start, 0x14000002, stop, ret], "unbalanced_return"),
        ([0xB4000040, start, 0xD503201F, ret], "ambiguous_mode"),
    ]
    for words, reason in cases:
        try:
            decode(words)
        except ValueError as exc:
            valid(str(exc).startswith(reason), "unexpected_guard_diagnosis_" + str(exc))
        else:
            raise ValueError("unsafe_path_accepted")
    return len(cases) + 1
