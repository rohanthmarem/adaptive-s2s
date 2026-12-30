import math
import re
import stat
import struct
import unicodedata
import zipfile
from pathlib import PurePosixPath

from scripts.v6_aeq_source import normalized

from . import RULES, check, decode, digest, sha


def path_name(value):
    check(type(value) is str and 0 < len(value) <= 2048 and value.isprintable(), "unsafe_path")
    check("\\" not in value and ":" not in value and value == value.strip(), "unsafe_path")
    name = value.removeprefix("./")
    check(all(part not in {"", ".", ".."} for part in name.split("/")), "unsafe_path")
    return name


def members(z, answers=False):
    limit = RULES["answer_expansion_bytes" if answers else "total_expanded_bytes"]
    check(0 < len(z.infolist()) <= RULES["member_limit"], "member_count")
    mapping = {}
    seen = set()
    for item in z.infolist():
        check(item.orig_filename == item.filename and not item.flag_bits & 1, "unsafe_zip")
        check(item.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED), "unsupported_zip")
        folder = item.is_dir()
        kind = stat.S_IFMT(item.external_attr >> 16)
        check(kind in (0, stat.S_IFDIR if folder else stat.S_IFREG), "unsafe_member")
        check(0 <= item.file_size <= limit and (not folder or item.file_size == 0), "zip_size")
        limit -= item.file_size
        raw = item.filename.removesuffix("/") if folder else item.filename
        name = path_name(raw)
        folded = unicodedata.normalize("NFC", name).casefold()
        check(folded not in seen, "duplicate_path")
        seen.add(folded)
        if not folder:
            mapping[name] = item
    return mapping


def content(z, item, bound, guard):
    check(0 < item.file_size <= bound, "member_size")
    with z.open(item) as file:
        result = bytearray()
        while len(result) < item.file_size:
            guard()
            chunk = file.read(min(131072, item.file_size - len(result)))
            check(chunk, "short_member")
            result.extend(chunk)
        check(not file.read(1), "long_member")
    return result


def signature(kind, channels, rate, bits, frames, samples):
    return digest([kind, channels, rate, bits, frames, samples])


def wave(raw):
    check(12 < len(raw) <= RULES["audio_bytes"] and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE", "wave_header")
    check(struct.unpack_from("<I", raw, 4)[0] == len(raw) - 8, "wave_length")
    parts = {}
    pos = 12
    while pos < len(raw):
        check(pos + 8 <= len(raw), "chunk_header")
        tag, n = struct.unpack_from("<4sI", raw, pos)
        pos += 8
        end = pos + n
        check(end + n % 2 <= len(raw), "chunk_length")
        if tag in (b"fmt ", b"fact", b"data"):
            check(tag not in parts and (tag != b"data" or b"fmt " in parts), "duplicate_chunk")
            parts[tag] = memoryview(raw)[pos:end]
        pos = end + n % 2
    fmt, pcm = parts.get(b"fmt "), parts.get(b"data")
    check(fmt and len(fmt) in (16, 18, 40) and pcm, "wave_format")
    kind, channels, rate, speed, step, bits = struct.unpack_from("<HHIIHH", fmt)
    if kind == 65534:
        check(len(fmt) == 40, "extension_size")
        size, valid, mask, kind = struct.unpack_from("<HHII", fmt, 16)
        check(size == 22 and valid == bits and (mask == 0 or mask.bit_count() == channels), "extension_format")
        check(fmt[28:] == bytes.fromhex("00001000800000aa00389b71"), "extension_guid")
    else:
        check(len(fmt) == 16 or len(fmt) == 18 and fmt[16:] == b"\0\0", "wave_extension")
    check(1000 <= rate <= 384000 and channels in (1, 2), "wave_geometry")
    check(bits in {1: (8, 16, 24, 32), 3: (32, 64)}.get(kind, ()), "wave_codec")
    check(channels * (bits // 8) == step and speed == step * rate and len(pcm) % step == 0, "wave_stride")
    frames = len(pcm) // step
    if b"fact" in parts:
        fact = parts[b"fact"]
        check(len(fact) == 4 and struct.unpack_from("<I", fact)[0] == frames, "fact_frames")
    if kind == 3:
        samples = struct.iter_unpack("<f" if bits == 32 else "<d", pcm)
        check(all(math.isfinite(x) for x, in samples), "nonfinite_wave")
    return {
        "id": signature(kind, channels, rate, bits, frames, sha(pcm)), "kind": kind,
        "channels": channels, "rate": rate, "bits": bits, "frames": frames,
    }


def key_id(raw):
    if type(raw) is int or type(raw) is str and raw and raw.strip() == raw and raw.isprintable():
        return digest(str(raw))
    return None


def letter(label):
    if type(label) is str:
        result = re.fullmatch(r"(?:opt[-_])?([AB])", label.strip(), re.I | re.ASCII)
        if result:
            return result[1].upper()
    return None


def text_id(raw):
    if type(raw) is str and (plain := normalized(raw)):
        return digest(plain)
    return None


def context_id(raw):
    if type(raw) is str:
        raw = raw.strip()
    if type(raw) in (dict, list, str) and raw:
        return digest(raw)
    return None


def declarations(row):
    options = row.get("options")
    if type(options) is not dict or len(options) != 2:
        return None
    keyed = {letter(k): v for k, v in options.items()}
    if keyed.keys() != {"A", "B"}:
        return None
    files = []
    texts = []
    for key in ("A", "B"):
        value = keyed[key]
        if type(value) is dict:
            texts.append(text_id(value.get("text")))
            value = value.get("audio")
        files.append(value)
    reply = text_id(row.get("response"))
    if texts and any(texts):
        if len(texts) != 2 or not texts[0] or texts[0] != texts[1] or reply and reply != texts[0]:
            return files, None, "different"
        return files, texts[0], "parallel"
    return files, reply, "common" if reply else "unknown"


class Reader:
    def __init__(self, z, phase, guard):
        self.z = z
        self.guard = guard
        self.index = members(z)
        name = f"phase{phase}-test_emovdb_release.json"
        picks = [k for k in self.index if PurePosixPath(k).name.casefold() == name]
        check(len(picks) == 1, "release_member")
        self.release = picks[0]
        self.cache = {}
        self.phase = phase

    def audio(self, raw):
        try:
            name = path_name(raw)
        except ValueError:
            return None, "invalid_path"
        parent = PurePosixPath(self.release).parent
        matches = {name, str(parent / name)}.intersection(self.index)
        if len(matches) != 1:
            return None, "ambiguous_path" if matches else "missing_member"
        target = matches.pop()
        if target not in self.cache:
            item = self.index[target]
            result = None
            if 0 < item.file_size <= RULES["audio_bytes"]:
                source = content(self.z, item, RULES["audio_bytes"], self.guard)
                try:
                    result = wave(source)
                except ValueError:
                    pass
            self.cache[target] = result
        return self.cache[target], None if self.cache[target] else "unsupported_wave"

    def row(self, raw):
        self.guard()
        row = raw if type(raw) is dict else {}
        issues = []
        qid = key_id(row.get("question_id"))
        context = context_id(row.get("context"))
        group = key_id(row.get("group_id"))
        if not qid:
            issues.append("question_id")
        if not context:
            issues.append("context")
        if "group_id" in row and not group:
            issues.append("group_id")
        user, error = self.audio(row.get("utterance_audio"))
        if error:
            issues.append("input_" + error)
        menu = []
        leaks = 0
        reply, provenance = None, "unknown"
        fields = declarations(row)
        if fields:
            paths, reply, provenance = fields
            for value in paths:
                if type(value) is str and "goodpara" in value.casefold():
                    leaks += 1
                candidate, error = self.audio(value)
                if error:
                    issues.append("menu_" + error)
                menu.append(candidate)
            if all(menu) and menu[0]["id"] == menu[1]["id"]:
                issues.append("identical_options")
        else:
            issues.append("binary_menu")
        return {
            "phase": self.phase, "id": qid, "context": context, "group": group,
            "utterance": text_id(row.get("utterance")), "reply": reply, "provenance": provenance,
            "user": user, "menu": menu, "issues": sorted(set(issues)),
            "path_hints": leaks, "embedded": bool({"answer", "correct_option", "correct"} & row.keys()),
        }

    def rows(self):
        raw = content(self.z, self.index[self.release], RULES["json_bytes"], self.guard)
        records = parse_records(raw, self.release)
        if type(records) is dict:
            records = unwrap(records, ("data", "items", "questions"))
        check(type(records) is list and 0 < len(records) <= RULES["row_limit"], "release_rows")
        return [self.row(record) for record in records]


def unwrap(raw, fields):
    parts = [raw[k] for k in fields if k in raw and type(raw[k]) in (list, dict)]
    check(len(parts) == 1, "container_shape")
    return parts[0]


def parse_records(raw, name):
    text = raw.decode("utf-8-sig")
    if name.casefold().endswith(".jsonl"):
        return [decode(line) for line in text.splitlines() if line.strip()]
    return decode(text)


def namespace(name, phase=0):
    phases = set(re.findall(r"(?:phase|stage)[-_ ]?([12])(?!\d)", name.casefold()))
    if phase:
        phases.add(str(phase))
    check(len(phases) <= 1, "answer_phase")
    return int(next(iter(phases))) if phases else 0


def target(name):
    folded = name.casefold()
    if "emovdb" in folded or "emov-db" in folded:
        return True
    return bool(re.fullmatch(
        r"(?:(?:phase|stage)[-_ ]?[12](?:[-_]test)?[-_ ]?)?(?:answers?|keys?)(?:\.jsonl?)?",
        PurePosixPath(folded).name,
    )) and not any(part in folded for part in ("meld", "giga", "iemocap", "neutral", "nonverbal"))


def answer_rows(raw, phase, depth=0):
    check(depth <= 4, "key_depth")
    if type(raw) is list:
        for row in raw:
            yield from answer_rows(row, phase, depth + 1)
        return
    check(type(raw) is dict, "key_format")
    if "question_id" in raw:
        yield phase, key_id(raw.get("question_id")), letter(raw.get("answer"))
    elif any(k in raw and type(raw[k]) in (list, dict) for k in ("data", "items", "answers")):
        yield from answer_rows(unwrap(raw, ("data", "items", "answers")), phase, depth + 1)
    elif all(type(v) is str or v is None or type(v) is dict and "answer" in v for v in raw.values()):
        for key, value in raw.items():
            yield phase, key_id(key), letter(value["answer"] if type(value) is dict else value)
    else:
        selected = [k for k in raw if target(k) or re.fullmatch(r"(?:phase|stage)[-_ ]?[12]", k, re.I)]
        check(selected, "key_scope")
        for key in selected:
            yield from answer_rows(raw[key], namespace(key, phase), depth + 1)


def keys(z, guard):
    out = []
    selected = 0
    for name, item in members(z, answers=True).items():
        if not name.casefold().endswith((".json", ".jsonl")) or not target(name):
            continue
        selected += 1
        raw = content(z, item, RULES["json_bytes"], guard)
        for record in answer_rows(parse_records(raw, name), namespace(name)):
            check(len(out) < 4 * RULES["row_limit"], "key_limit")
            out.append(record)
    check(selected > 0, "key_members")
    return out
