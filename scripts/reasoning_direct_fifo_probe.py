from __future__ import annotations

import hashlib
import json
import math
import os
import resource
import select
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime
from pathlib import Path

from reasoning_direct_fifo import FIRST_FILL, REFILL, FramedLink, frame
from reasoning_direct_native import Expired, Link, packet, timer
from reasoning_direct_records import LIMIT_S
from reasoning_direct_store import ROOT, file_hash, parse, read, require, sha

REGISTRATION = ROOT / "experiments/reasoning/direct_fifo_probe.json"


def report(stage, **values):
    print(json.dumps({"stage": stage, **values}, sort_keys=True), flush=True)


def compile_echo(folder):
    original = (ROOT / "scripts/decode_native.cpp").read_text()

    def section(start, stop):
        begin = original.index(start)
        return original[begin:original.index(stop, begin)]

    request = section("struct Request {", "double seconds(")
    loop = section("        while ((input >> std::ws)", "    }\n    llama_backend_free();")
    code = r'''
#include "decode_native_gate.hpp"
#include <clocale>
#include <cstdlib>
#include <fstream>
using llama_token = int32_t;
''' + section("constexpr int budget", "void quiet(") + request + r'''
struct Echo {
    void run(const Request & request, std::ostream & output) {
        output << "[" << request.index << "," << request.direct << "," << request.prefix
               << "," << request.prompt.size();
        for (auto id : request.prompt) output << "," << id;
        output << "]" << std::endl;
        require(output.good(), 41);
    }
};
int main(int argc, char ** argv) {
    require(argc == 5 && std::setlocale(LC_CTYPE, "en_US.UTF-8") != nullptr, 3);
''' + section("    std::ifstream input(", "    llama_backend_init();") + "    Echo decoder;\n" + loop + "}\n"
    require("llama_" not in code.replace("llama_token", "") and "ggml" not in code, "Unexpected runtime import")
    source = folder / "echo.cpp"
    source.write_text(code)
    executable = folder / "echo"
    started = time.monotonic()
    subprocess.run([
        "/usr/bin/clang++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
        "-I", ROOT / "scripts", source, "-o", executable,
    ], check=True, timeout=25, stdin=subprocess.DEVNULL)
    report("build", elapsed_s=time.monotonic() - started,
           max_child_mib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20,
           source_sha256=sha(code.encode()), request_sha256=sha(request.encode()),
           input_loop_sha256=sha(loop.encode()), binary_sha256=file_hash(executable))
    return [executable, "unused", "unused"]


def synthetic(index, length, prefix, direct):
    ids = [(index * 997 + i * 7919) % 199998 for i in range(length)]
    ids[prefix - 2:prefix] = [200000, 200004]
    tail = [200010, 200001, 200004] if direct else [200010]
    ids[-len(tail):] = tail
    return {"index": index, "status": "ready", "prefix": prefix, "ids": ids,
            "mode": "direct" if direct else "native"}


def fields(row):
    return [row["index"], int(row["mode"] == "direct"), row["prefix"], len(row["ids"]), *row["ids"]]


def reference(command, folder, rows):
    source, target = folder / "regular.in", folder / "regular.out"
    source.write_bytes(b"\n" + b"".join(map(packet, rows)))
    subprocess.run([*command, source, target], check=True, timeout=3, stdin=subprocess.DEVNULL)
    replies = [parse(line) for line in target.read_bytes().splitlines()]
    require(replies == list(map(fields, rows)), "Regular-file control failed")
    report("regular_file", count=len(replies), identity=True)


@contextmanager
def connection(command, folder, transport=Link):
    with ExitStack() as stack:
        link = transport(stack, folder)
        proc = subprocess.Popen([*command, link.source, link.target], stdin=subprocess.DEVNULL)
        link.stop = proc.kill

        def alive():
            require(proc.poll() is None, "Echo exited early")

        try:
            link.startup(alive, 2)
            yield link, proc, alive
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=2)


def send(link, wire, split=False):
    if not split:
        require(os.write(link.send, wire) == len(wire), "Short atomic test write")
        return
    start = 0
    for end in (1, 3, 7, 13, *range(81, len(wire), 251), len(wire)):
        piece = wire[start:end]
        require(os.write(link.send, piece) == len(piece), "Short fragmented write")
        start = end


def readable(link, wait=0):
    return bool(select.select([link.receive], [], [], wait)[0])


def check_reply(link, row):
    data = bytearray()
    with timer(2):
        while not data.endswith(b"\n"):
            require(readable(link, 2), "Missing reply")
            chunk = os.read(link.receive, 65536)
            require(chunk and len(data) + len(chunk) < 65536, "Invalid response length")
            data.extend(chunk)
    require(data.count(b"\n") == 1 and parse(bytes(data)) == fields(row), "Response differs from request")


def close_input(link, proc):
    os.dup2(link.pending, link.send)
    require(proc.wait(timeout=2) == 0, "Unclean reader shutdown")


def unframed(command, folder, row):
    with connection(command, folder) as (link, proc, alive):
        started = time.monotonic()
        try:
            link.exchange(row, alive)
        except Expired:
            duration = time.monotonic() - started
            require(proc.wait(timeout=2) == -signal.SIGKILL and not readable(link) and link.ready(),
                    "A stall must leave no pending bytes or reply")
            report("original_exchange", expired=True, deadline_s=LIMIT_S, elapsed_s=duration,
                   packet_bytes=len(packet(row)), pending_bytes=0, exit=proc.returncode)
        else:
            raise ValueError("Original exchange completed. Reproduction failed")
    with connection(command, folder) as (link, proc, alive):
        eof_row = synthetic(496, 103, 47, True)
        send(link, packet(eof_row))
        require(not readable(link, 0.5) and link.ready(), "Expected empty kernel queue and no reply")
        alive()
        close_input(link, proc)
        check_reply(link, eof_row)
        require(not readable(link), "Extra response after EOF")
        report("unframed_eof", kernel_queue_empty=True, reply_before_close=False, identity_after_close=True)


def boundaries(command, folder, rows):
    with connection(command, folder) as (link, proc, alive):
        for row, size in zip(rows, (FIRST_FILL - 1, REFILL), strict=True):
            wire = packet(row).ljust(size)
            send(link, wire[:-1], True)
            require(not readable(link, 0.15) and link.ready(), "Unexpected completion one byte short")
            alive()
            send(link, wire[-1:])
            check_reply(link, row)
            require(link.ready(), "Input not drained at boundary")
        close_input(link, proc)
        require(not readable(link), "Extra response on clean shutdown")
        report("boundaries", initial_including_handshake=FIRST_FILL, refill=REFILL,
               blocked_one_byte_short=2, released_by_one_space=2, shutdown=proc.returncode)


def corrected(command, folder, rows, *, stress):
    sent = 1
    sizes = []
    durations = []
    identity = hashlib.sha256()
    crossings = (4094, 4095, 4096, 4097, 8193)
    with connection(command, folder, Link if stress else FramedLink) as (link, proc, alive):
        for index, row in enumerate(rows):
            message = packet(row)
            if stress and index < len(crossings):
                message = message.rjust(crossings[index])
            wire = frame(message, sent)
            if stress and index == 5:
                wire += b" " * 37
            require(wire.split() == packet(row).split() and wire.startswith(message),
                    "Whitespace adapter altered a field")
            require(link.ready() and not readable(link), "Stale data before request")
            if stress:
                started = time.monotonic()
                send(link, wire, split=True)
                check_reply(link, row)
                if index == 5:
                    link.startup(alive, 1)
                elapsed = time.monotonic() - started
            else:
                echo, elapsed = link.exchange(row, alive)
                require(echo == fields(row) and link.sent_bytes == sent + len(wire), "Framed exchange mismatch")
            require(link.ready(), "Undrained input after response")
            durations.append(elapsed)
            identity.update(packet(row))
            sizes.append(len(wire))
            sent += len(wire)
        close_input(link, proc)
        require(not readable(link), "Unexpected response after last complete request")
        durations.sort()
        report("fragmented" if stress else "aligned", count=len(rows), identity=True, single_connection=True,
               unframed_lengths=sorted({len(packet(r)) for r in rows}), wire_lengths=sorted(set(sizes)),
               boundary_cases=crossings if stress else [], overshoot_bytes=37 if stress else 0,
               echoed_sha256=identity.hexdigest(), p50_echo_s=durations[math.ceil(0.50 * len(rows)) - 1],
               p95_echo_s=durations[math.ceil(0.95 * len(rows)) - 1], max_echo_s=durations[-1],
               shutdown=proc.returncode)


def stopped_reader(command, folder, row):
    with connection(command, folder, FramedLink) as (link, proc, alive):
        with timer(2, proc.kill):
            proc.send_signal(signal.SIGSTOP)
            _, status = os.waitpid(proc.pid, os.WUNTRACED)
            require(os.WIFSTOPPED(status), "Reader did not stop")
        started = time.monotonic()
        try:
            link.exchange(row, alive)
        except Expired:
            require(proc.wait(timeout=2) == -signal.SIGKILL and not readable(link), "Unexpected stall handling")
            report("stopped_reader", timeout_s=LIMIT_S, elapsed_s=time.monotonic() - started,
                   exit=proc.returncode, replies=0)
        else:
            raise ValueError("Stopped reader did not time out")


def run():
    config = read(REGISTRATION)
    now = datetime.now(UTC)
    require(os.environ.get("REASONING_FIFO_GUARD") == str(os.getppid())
            and datetime.fromisoformat(config["start_utc"]) <= now < datetime.fromisoformat(config["end_utc"]),
            "Require guarded synthetic window")
    shapes = [(103, 47), (140, 84), (167, 47), (63, 49), (6, 2), (179, 47), (256, 84), (109, 49)]
    rows = [synthetic(400 + i, *shapes[i % len(shapes)], i % 3 != 2) for i in range(96)]
    with tempfile.TemporaryDirectory() as location:
        folder = Path(location)
        command = compile_echo(folder)
        reference(command, folder, rows)
        unframed(command, folder, rows[0])
        boundaries(command, folder, rows[:2])
        corrected(command, folder, rows, stress=False)
        corrected(command, folder, rows, stress=True)
        stopped_reader(command, folder, rows[-1])
    sys.path.insert(0, str(ROOT / "tests"))
    suite = unittest.defaultTestLoader.loadTestsFromNames(["test_reasoning_direct_forward", "test_reasoning_direct_fifo"])
    require(suite.countTestCases() == 12 and unittest.TextTestRunner().run(suite).wasSuccessful(),
            "Synthetic unit checks failed")
    report("tests", cases=suite.countTestCases(), success=True)


if __name__ == "__main__":
    require(sys.flags.no_site and sys.platform == "darwin", "Use local Python -S")
    run()
