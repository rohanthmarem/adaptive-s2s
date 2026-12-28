from __future__ import annotations

import mmap
import struct
from pathlib import Path

from .analysis import valid

ARM64 = 0x0100000C


def text_range(data):
    magic, count = struct.unpack_from(">II", data)
    offset, size = 0, len(data)
    if magic in (0xCAFEBABE, 0xCAFEBABF):
        wide = magic == 0xCAFEBABF
        valid(0 < count <= 32, "fat_arch_count")
        for index in range(count):
            cpu, _, start, extent = struct.unpack_from(
                ">IIQQ" if wide else ">IIII", data, 8 + index * (32 if wide else 20),
            )
            if cpu == ARM64:
                offset, size = start, extent
                break
    magic, cpu, _, _, commands, header = struct.unpack_from("<6I", data, offset)
    valid(magic == 0xFEEDFACF and cpu == ARM64 and 0 < commands < 1024, "arm64_image")
    valid(32 + header < size and offset + size <= len(data), "mach_header")
    start = offset + 32
    for _ in range(commands):
        kind, length = struct.unpack_from("<II", data, start)
        valid(length >= 8 and start + length <= offset + 32 + header, "load_command")
        if kind == 0x19:
            sections, = struct.unpack_from("<I", data, start + 64)
            valid(72 + 80 * sections <= length, "section_count")
            for index in range(sections):
                name, segment, _, extent, at = struct.unpack_from("<16s16sQQI", data, start + 72 + 80 * index)
                if (name.rstrip(b"\0"), segment.rstrip(b"\0")) == (b"__text", b"__TEXT"):
                    valid(at + extent <= size and extent > 0 and extent % 4 == 0, "text_bounds")
                    return offset + at, extent
        start += length
    raise ValueError("missing_text")


def instructions(data, check):
    start, size = text_range(data)
    counts = dict(text_bytes=size, umopa=0, other_i8_mopa=0, udot=0)
    for offset in range(start, start + size, 65536):
        check()
        for word, in struct.iter_unpack("<I", data[offset:min(start + size, offset + 65536)]):
            opcode = word & 0xFFE0001C
            if opcode == 0xA1A00000:
                counts["umopa"] += 1
            elif opcode in (0xA0800000, 0xA0A00000, 0xA1800000):
                counts["other_i8_mopa"] += 1
            elif word & 0xFFE0FC00 == 0x6E809400 or word & 0xFFC0F400 == 0x6F80E000:
                counts["udot"] += 1
    return counts


def inspect(path, check):
    with Path(path).open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        return instructions(data, check)
