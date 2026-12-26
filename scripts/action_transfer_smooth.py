import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import urlopen

from action_transfer import Observation, contrast_pairs
from action_transfer_icsi import Outcome, Reference, Span
from action_transfer_stream import FRAME_MS, HISTORY, SILENCE_MS

REPO = "qualialabsAI/SmoothConv"
REVISION = "cd74b4fca285a66d6ac8c16228d0953ff1e0cda2"
SOURCE = f"https://huggingface.co/datasets/{REPO}"
INDEX = f"https://huggingface.co/api/datasets/{REPO}/revision/{REVISION}?blobs=true"
ACTS = {"complete", "incomplete", "backchannel"}
HORIZON = 640


def conversation(path):
    return path.rsplit("/", 1)[-1].split("_seg", 1)[0]


def partition(path):
    data = ("inkling-conversation-v1:" + conversation(path)).encode()
    return int(hashlib.sha256(data).hexdigest(), 16) % 8


def catalog(body):
    if (
        body["private"]
        or body["gated"]
        or body["sha"] != REVISION
        or body["cardData"]["license"] != "cc-by-nc-4.0"
    ):
        raise ValueError("Changed SmoothConv release or permissions")
    files = {x["rfilename"]: x for x in body["siblings"]}
    metadata = [k for k in files if k.endswith(".json")]
    usage = Counter()
    fragments = {}
    for k in metadata:
        match = re.fullmatch(r"[\w-]+/[\w-]+_seg(\d+(?:_\d+)*)_active\.json", k)
        if not match or k[:-5] + ".wav" not in files:
            raise ValueError("Missing SmoothConv signal or malformed clip path")
        fragments[k] = [(conversation(k), s) for s in match[1].split("_")]
        usage.update(fragments[k])
    eligible = [k for k in metadata if all(usage[seg] == 1 for seg in fragments[k])]
    chosen = [files[k] for k in sorted(eligible) if partition(k) == 0]
    pilot_bytes = sum(x["size"] for x in chosen)
    if pilot_bytes > 15_000_000 or len({files[k]["blobId"] for k in metadata}) != len(metadata):
        raise ValueError("Changed metadata budget or duplicate clip")
    return chosen, {
        "annotation_files": len(metadata),
        "source_roots": len({conversation(k) for k in metadata}),
        "overlap_excluded": len(metadata) - len(eligible),
        "unopened": len(eligible) - len(chosen),
        "pilot_files": len(chosen),
        "pilot_bytes": pilot_bytes,
        "pilot_roots": len({conversation(x["rfilename"]) for x in chosen}),
        "pilot_audio_bytes": sum(files[x["rfilename"][:-5] + ".wav"]["size"] for x in chosen),
        "pilot_manifest_sha256": hashlib.sha256(json.dumps(chosen, sort_keys=True).encode()).hexdigest(),
    }


def fetch(url, cap):
    with urlopen(url, timeout=8) as response:
        data = response.read(cap + 1)
        if len(data) > cap:
            raise ValueError("Unexpected annotation size")
        return data


def annotation(item, get=fetch):
    k = item["rfilename"]
    if not k.endswith("_active.json") or partition(k) != 0 or not 0 < item["size"] <= 250000:
        raise ValueError("Only the registered pilot annotations may be accessed")
    raw = get(f"{SOURCE}/resolve/{REVISION}/{quote(k, safe='/')}", item["size"])
    git = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\x00" + raw)
    if len(raw) != item["size"] or git.hexdigest() != item["blobId"]:
        raise ValueError("Invalid annotation digest")
    return json.loads(raw)["instances"]


def reference(instances):
    spans = []
    channels = {}
    for x in instances:
        attrs = x.get("attributes") or {}
        a, b = x["start"], x["end"]
        channel = x["channelIndex"]
        if not 0 <= a < b or not math.isfinite(b) or type(channel) != int or channel < 0:
            raise ValueError("Invalid segment clock or channel")
        actor = attrs.get("speaker") or "unknown"
        category = attrs.get("turn")
        if (
            actor == "unknown"
            or "unknown turn" in (attrs.get("other_turn") or ())
            or "echo" in (attrs.get("speech event") or ())
        ):
            category = None
        text = (x.get("text") or "").strip(" \t\r\n，。！？；?!.,…")
        token = hashlib.sha256(text.encode()).hexdigest() if re.fullmatch(r"[\u3400-\u9fff]+", text) else ""
        key = f"{channel}/{actor}"
        channels[key] = channel
        spans.append(Span(round(1000 * a), round(1000 * b), key, token, category or "unlabeled"))
    return Reference(spans, channels)


def inspect_clip(clip, instances, counts, isolated):
    ref = reference(instances) if not isinstance(instances, Reference) else instances
    result = []
    for x in ref.spans:
        counts["segments"] += 1
        if x.act not in ACTS:
            counts["wait" if x.act == "wait" else "unlabeled_or_uncertain"] += 1
            continue
        cut = x.end + SILENCE_MS
        if x.start < SILENCE_MS or not 4 * FRAME_MS <= x.end - x.start <= HISTORY * FRAME_MS - SILENCE_MS:
            counts["duration_or_warmup"] += 1
            continue
        if cut + HORIZON > ref.ends[-1]:
            counts["right_censored"] += 1
            continue
        spans = ref.between(x.start, cut + HORIZON)
        if any(
            y is not x and y.start < cut and (not isolated or ref.channel[y.actor] == ref.channel[x.actor])
            for y in spans
        ):
            counts["overlap_or_no_silence"] += 1
            continue
        reentry = any(y.actor == x.actor and y.start >= cut and y.act in ACTS for y in spans)
        target = None if x.act == "backchannel" else int(x.act == "incomplete")
        feedback = None if x.act == "incomplete" else int(x.act == "backchannel")
        result.append((Observation(clip, x, Outcome(target=target, manual_contrast=feedback), None), reentry))
    counts["eligible"] += len(result)
    return result


def report(cases):
    rows = [row for row, _ in cases]
    classes = Counter(r.cue.act for r in rows)
    reentry = Counter(r.cue.act for r, returns in cases if returns)
    lexical = [r for r in rows if r.cue.word]
    out = {
        "classes": classes,
        "same_person_starts_again_in_640ms": reentry,
        "plain_transcripts": len(lexical),
        "clips": len({r.meeting for r in rows}),
        "source_roots": len({conversation(r.meeting) for r in rows}),
    }
    for name, task in [("complete_incomplete", "target"), ("complete_backchannel", "manual_contrast")]:
        pairs = contrast_pairs(lexical, task)
        timing = defaultdict(Counter)
        words = defaultdict(Counter)
        for row in rows:
            target = getattr(row.result, task)
            if target is None:
                continue
            timing[row.meeting, row.cue.actor, row.duration // 80][target] += 1
            if row.cue.word:
                words[row.meeting, row.cue.actor, row.cue.word][target] += 1
        out[name] = {
            "same_track_speaker_duration_bin_without_word_control": sum(
                min(x[0], x[1]) for x in timing.values()
            ),
            "exact_transcript_pairs_before_timing": sum(min(x[0], x[1]) for x in words.values()),
            "pairs": len(pairs),
            "within_one_frame": sum(abs(p.duration - n.duration) <= FRAME_MS for p, n in pairs),
            "source_roots": len({conversation(p.meeting) for p, n in pairs}),
        }
    return out


def inventory(check=lambda: None):
    selected, summary = catalog(json.loads(fetch(INDEX, 2_000_000)))
    groups = defaultdict(list)
    counts = defaultdict(Counter)
    invalid = Counter()
    for item in selected:
        check()
        clip = item["rfilename"]
        try:
            examples = annotation(item)
        except HTTPError as exc:
            if exc.code < 500:
                raise
            examples = annotation(item)
        except (URLError, TimeoutError):
            examples = annotation(item)
        try:
            ref = reference(examples)
        except (KeyError, TypeError, ValueError, AttributeError):
            invalid["malformed_clips"] += 1
            continue
        for mode in ("mixed", "participant_track"):
            groups[mode].extend(inspect_clip(clip, ref, counts[mode], mode == "participant_track"))
    return {
        "source": SOURCE,
        "revision": REVISION,
        "catalog": summary,
        "excluded": invalid,
        "coverage": dict(counts),
        "projected": {k: report(v) for k, v in groups.items()},
    }


if __name__ == "__main__":
    print(json.dumps(inventory(), sort_keys=True, indent=2, allow_nan=False))
