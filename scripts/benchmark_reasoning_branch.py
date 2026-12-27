from __future__ import annotations

import ctypes
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from itertools import groupby
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns

from reasoning_branch import SNAPSHOT_LIMIT, Identity, Primer, Request, erase, ids
from reasoning_branch_clocks import (
    PROTO_SHA,
    ROOT,
    SUMMARY,
    digest,
    exposed,
    frozen_rows,
    protocol,
    recorded,
    stats,
)
from reasoning_branch_replay import isolation, replay
from reasoning_branch_tokens import Vocabulary

from inkling_duplex.llm import (
    MODEL,
    RANKING_GUIDANCE,
    TEXT,
    USER,
    VOICE_PERSONA,
    Turn,
    render_prompt,
)
from inkling_duplex.phrases import PhraseSplitter
from inkling_duplex.policy import POLICY_GUIDANCE, plan_reply

DECODE = "out/decode/q4-append-ab"
CUES = "out/encoder_v6/dev_replay/int8_v6/validation_cues.jsonl"
AMI = "out/policy/planner/ami_validation.jsonl"
POLICY = VOICE_PERSONA + POLICY_GUIDANCE
RANKED = VOICE_PERSONA + RANKING_GUIDANCE
ARMS = ("policy", "raw", "guarded")
CLOCKS = ("append", "checkpoint")


def lines(path):
    with path.open() as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def hashed(data):
    return sha256(data.encode()).hexdigest()


def settings():
    cfg = protocol()["settings"]
    if cfg["max_full_snapshot_bytes"] != SNAPSHOT_LIMIT or cfg["tml_renderers"] != "0.5.2":
        raise ValueError("Wrong checkpoint budget or reference tokenizer version")
    return cfg


def footprint(tokens):
    return (4 << 20) + tokens * (192 << 10)


def owner(session, arm, i):
    return Identity(session, "offline-replay", "q4-loop4", "paired@1", "tml-0.5.2", arm, "greedy", 0, i)


def common(left, right):
    return next((i for i, (a, b) in enumerate(zip(left, right)) if a != b), min(len(left), len(right)))


def planned(session, index, arm, history, user, encode, saved=None):
    if arm not in ARMS:
        raise ValueError("Unknown policy")
    envelope = RANKED if arm != "policy" else POLICY
    key = owner(session, arm, index)
    primer = Primer.prepare(key, envelope, history, encode)
    current = user
    if arm != "raw":
        action = plan_reply(user.text, user.cue_suffix, history=[h.text for h in history])
        if action.direct_reply:
            if saved is not None and saved["direct_reply"] != action.direct_reply:
                raise ValueError("Direct reply changed")
            return None
        if arm == "policy":
            current = Turn("user", action.rendered_text)
    req = Request.build(
        key, envelope, history, user, current, retain_cues=arm == "raw", encode=encode, primer=primer
    )
    if req.tokens != tuple(encode(req.prompt)):
        raise ValueError("Current request failed whole-prompt token comparison")
    if saved is not None and req.prompt != saved["prompt"]:
        raise ValueError("Current policy did not reproduce the recorded prompt")
    return req


def measure_encoding(request, spoken, encode, n):
    text = request.prompt if spoken is None else request.next_primer(spoken)
    dynamic = text[len(request.anchor) :]
    elapsed = [[], []]
    for step in range(n):
        for arm in (1, 0) if step % 2 else (0, 1):
            start = perf_counter_ns()
            if arm:
                incremental = request.base + (
                    ids(encode, dynamic) if spoken is None else request.tail(spoken, encode)
                )
            else:
                whole = tuple(encode(text))
            elapsed[arm].append(perf_counter_ns() - start)
        if whole != incremental:
            raise ValueError("Post-release token boundary moved")
    return tuple(median(values) / 1000 for values in elapsed)


def costs(measurements):
    return {
        arm: {
            "whole_us": stats(x for x, _ in pairs),
            "tail_us": stats(y for _, y in pairs),
            "whole_minus_tail_us": stats(x - y for x, y in pairs),
        }
        for arm, pairs in sorted(measurements.items())
    }


def saved_inputs(encode):
    source = json.loads((ROOT / "experiments/decode/live_prompts.json").read_text())
    plans = {item["id"]: item for item in lines(ROOT / "out/policy/live_plans.jsonl")}
    requests = {}
    direct = []
    for i, row in enumerate(source["live_e2e_audio_demos"]):
        key = row["sentence_code"]
        user = Turn("user", row["asr_text"], row["cue_suffix"])
        identifier = row["speaker"] + "_" + key
        requests["live", identifier] = planned(identifier, i, "raw", [], user, encode)
        name = "live_" + key
        req = planned(name, i, "policy", [], user, encode, plans[name])
        if req:
            requests["policy", name] = req
        else:
            direct.append(name)
    cue = source["duplex_engine"]["cue_suffix"]
    text = json.JSONDecoder().raw_decode(cue)[0]
    requests["engine", "duplex_engine"] = planned("engine", 0, "raw", [], Turn("user", text, cue), encode)
    return requests, direct


def spoken_text(row):
    splitter = PhraseSplitter()
    spoken = [s for piece in row["pieces"] for s in splitter.feed(piece)]
    return " ".join(spoken + splitter.flush())


def server_event(log, task, event):
    found = re.findall(
        rf"^(\d+)\.(\d+)\.(\d+)\.(\d+) I slot .*? task {task} \| {re.escape(event)}",
        log,
        re.MULTILINE,
    )
    if not found:
        return None
    if len(found) != 1:
        raise ValueError("Ambiguous server time")
    minute, second, ms, us = map(int, found[0])
    return ((minute * 60 + second) * 1000 + ms) * 1000 + us


def archived_row(request, row, record, passes, encode):
    primer, decoded, follow = passes
    spoken = spoken_text(row)
    reference = request.next_primer(spoken)
    following = tuple(encode(reference))
    projected = request.base + request.tail(spoken, encode)
    if following != projected:
        raise ValueError("Next history token mismatch")
    extra = 4 if row["mode"] == "checkpoint" else 0
    n = len(request.base)
    remaining = len(request.tokens) - n
    if not (
        row["prompt_sha256"] == record["prompt_sha256"] == hashed(request.prompt)
        and record["reply_sha256"] == hashed(row["text"])
        and row["prefix_tokens"] == n == decoded["cache_n"] == row["server"]["cache_n"]
        and len(request.tokens) == int(record["cache_n"]) + int(record["prompt_n"])
        and decoded["prompt_n"] == remaining == row["server"]["prompt_n"]
        and decoded["passes"] == int(record["passes"])
        and primer["retained_n"] == n + extra
        and follow["prompt_n"] == row["next_prime_prompt_n"]
        and follow["cache_n"] + follow["prompt_n"] == len(following) + extra
        and follow["retained_n"] == len(following) + extra
        and (follow["cache_n"] == decoded["retained_n"]) == row["next_extension"]
        and (record["next_extension"] == str(row["next_extension"]))
        and abs(row["next_prime_s"] - float(record["next_prime_s"])) < 1e-6
    ):
        raise ValueError(f"Unreconciled captured request {row['id']}")
    retokenized = tuple(encode(request.prompt + row["text"]))
    candidate = replay(request, encode, spoken, eligible=footprint(n) <= SNAPSHOT_LIMIT)
    if candidate == "primed" and (row["next_extension"] or follow["cache_n"] > n):
        raise ValueError("New branch would discard a longer extension")
    count = len(following) - n if candidate == "primed" else follow["prompt_n"] - extra
    return {
        "base": n,
        "current_tail": remaining,
        "current_cache": decoded["cache_n"],
        "retained_at_end": decoded["retained_n"],
        "retokenized_reply_length_agrees": len(retokenized) == decoded["retained_n"],
        "next_tokens": len(following),
        "next_sha256": hashed(reference),
        "retokenized_lcp": common(retokenized, following),
        "observed_next_cache": follow["cache_n"],
        "observed_next_input": follow["prompt_n"],
        "rehearsal": candidate,
        "projected_input": count,
        "always_restore_input": len(following) - n,
        "estimated_full_bytes": footprint(n),
    }


def decode(encode, sources, meter, repeats):
    requests, direct = saved_inputs(encode)
    rows = frozen_rows()
    stages = {}
    checked = Counter()
    measured_state = defaultdict(set)
    rolling_ms = []
    for mode in CLOCKS:
        for i in (0, 1):
            folder = Path(DECODE) / f"{i}-{mode}"
            for name in ("rows.jsonl", "timings.json", "server.log", "settings.json"):
                sources[str(folder / name)] = digest(ROOT / folder / name)
            path = ROOT / folder
            log = (path / "server.log").read_text()
            matches = re.findall(
                r"task (\d+) \| restored context checkpoint .*?n_past = (\d+), size = ([\d.]+) MiB", log
            )
            restored = {int(task): (int(n), float(mb)) for task, n, mb in matches}
            observations = list(lines(path / "rows.jsonl"))
            timings = json.loads((path / "timings.json").read_text())
            if len(observations) != len(requests) or len(timings) != 3 * len(requests):
                raise ValueError("Incomplete primer, reply and follow-up transactions")
            for j, row in enumerate(observations):
                key = (mode, i, row["suite"], row["id"])
                if key in stages or row["round"] != i or row["mode"] != mode:
                    raise ValueError("Duplicate or swapped paired run")
                req = requests[key[2:]]
                passes = timings[j * 3 : j * 3 + 3]
                entry = archived_row(req, row, rows[key], passes, encode)
                task = passes[2]["task"]
                if mode == "checkpoint" and req.transient:
                    n, mb = restored[task]
                    if n != entry["base"] or n != passes[2]["cache_n"]:
                        raise ValueError("Checkpoint restored another prefix")
                    measured_state[n].add(mb)
                    elapsed = server_event(log, task, "restored context checkpoint") - server_event(
                        log, task, "new prompt"
                    )
                    if elapsed < 0:
                        raise ValueError("Clock went backwards")
                    rolling_ms.append(elapsed / 1000)
                if mode == "append":
                    reset = server_event(log, task, "forcing full prompt re-processing")
                    if req.transient != (reset is not None):
                        raise ValueError("History mismatch did not explain the forced server reset")
                    entry["observed_full_reset"] = reset is not None
                    spoken = spoken_text(row)
                    if req.transient:
                        checked.update(isolation(req, encode, spoken))
                    if repeats:
                        meter["q4_" + row["suite"]].append(measure_encoding(req, spoken, encode, repeats))
                        meter["q4_current"].append(measure_encoding(req, None, encode, repeats))
                stages[key] = entry
    if set(rows) != set(stages):
        raise ValueError("Missing frozen traces")
    pairs = []
    for (mode, i, suite, name), a in stages.items():
        if mode != "append":
            continue
        c = stages["checkpoint", i, suite, name]
        same = (
            rows[mode, i, suite, name]["reply_sha256"] == rows["checkpoint", i, suite, name]["reply_sha256"]
        )
        if same and a["next_sha256"] != c["next_sha256"]:
            raise ValueError("Equal answers did not produce the same spoken history")
        pairs.append(
            {
                "round": i,
                "suite": suite,
                "case": name,
                "same_next_primer": a["next_sha256"] == c["next_sha256"],
                "append": a,
                "checkpoint_input": c["observed_next_input"],
                "checkpoint_cache": c["observed_next_cache"],
            }
        )
    result = {}
    for mode in ("raw", "policy"):
        arm = [p["append"] for p in pairs if (p["suite"] == "policy") == (mode == "policy")]
        result[mode] = {
            name: sum(e[name] for e in arm)
            for name in ("observed_next_input", "projected_input", "always_restore_input")
        } | {
            "n": len(arm),
            "primed": sum(e["rehearsal"] == "primed" for e in arm),
            "retokenized_length_agrees": sum(e["retokenized_reply_length_agrees"] for e in arm),
            "replayed_token_reduction_per_transition": stats(
                e["observed_next_input"] - e["projected_input"] for e in arm
            ),
        }
    return result | {
        "excluded_direct": direct,
        "adversarial": dict(checked),
        "pairs": pairs,
        "observed_rolling_new_prompt_to_partial_restore_ms": stats(rolling_ms),
        "observed_rolling_partial_checkpoint_mib": {str(k): sorted(v) for k, v in measured_state.items()},
    }


@dataclass(frozen=True)
class Event:
    key: str
    speaker: str | None
    start: float
    end: float
    text: str

    @classmethod
    def load(cls, row):
        if row["split"] != "validation":
            raise ValueError("Only validation turns are eligible")
        text = " ".join(" ".join(w[0] for w in row["words"]).split())
        return cls(row["da_id"], row["global_speaker"], row["start"], row["end"], text)

    def follows(self, event):
        return bool(
            self.text
            and self.speaker
            and self.speaker != event.speaker
            and event.end <= self.start < self.end
        )


def preceding(events, i):
    current = events[i]
    prior = []
    partner = None
    for j in range(i - 1, max(-1, i - 9), -1):
        item = events[j]
        if not item.text or not item.speaker or not events[j + 1].follows(item):
            break
        partner = partner or item.speaker
        if item.speaker not in (current.speaker, partner):
            break
        role = "user" if item.speaker == current.speaker else "assistant"
        prior.append(Turn(role, item.text))
    return prior[::-1], partner


def following(events, i, partner):
    if i + 1 >= len(events) or not events[i + 1].follows(events[i]):
        return None, None
    reply = events[i + 1]
    if partner and reply.speaker != partner:
        return None, None
    if i + 2 >= len(events):
        return reply.text, None
    next_user = events[i + 2]
    if next_user.speaker != events[i].speaker or not next_user.follows(reply):
        return reply.text, None
    return reply.text, (next_user.end - reply.end) * 1000


def ami(sources):
    seen = set()
    for meeting, group in groupby(lines(ROOT / AMI), key=lambda r: r["meeting"]):
        if not re.fullmatch(r"[A-Z]{2}\d{4}[a-z]", meeting) or meeting in seen:
            raise ValueError("Noncanonical meeting membership")
        seen.add(meeting)
        path = Path("data/conversation/ami_scenario/turns") / (meeting + ".jsonl")
        sources[str(path)] = digest(ROOT / path)
        events = sorted((Event.load(r) for r in lines(ROOT / path)), key=lambda e: (e.start, e.end, e.key))
        positions = {e.key: i for i, e in enumerate(events)}
        if len(positions) != len(events):
            raise ValueError("Duplicate event")
        for row in group:
            i = positions[row["key"]]
            event = events[i]
            if (row["split"], event.text, event.speaker) != ("validation", row["text"], row["speaker"]):
                raise ValueError("Validation observations do not align")
            history, partner = preceding(events, i)
            yield row, history, (events, i, partner)


def v6():
    for row in lines(ROOT / CUES):
        yield (
            {
                "key": row["id"],
                "meeting": row["speaker"],
                "speaker": row["speaker"],
                "text": row["text"],
                "cue": row["cue_suffix"],
            },
            [],
            None,
        )


def validation(name, data, encode, meter, repeats):
    by_arm = {}
    group_rates = defaultdict(lambda: defaultdict(list))
    rates = defaultdict(lambda: defaultdict(list))
    counts = defaultdict(Counter)
    speakers = set()
    keys = set()
    for index, (row, history, future) in enumerate(data):
        if row["key"] in keys:
            raise ValueError("Repeated validation row")
        keys.add(row["key"])
        speakers.add(row["speaker"])
        group = row["meeting"]
        user = Turn("user", row["text"], row["cue"])
        for arm in ARMS:
            tally = counts[arm]
            fields = rates[arm]
            tally["rows"] += 1
            group_rates[arm][group].append(0)
            try:
                req = planned(group, index, arm, history, user, encode)
            except ValueError as exc:
                if str(exc) not in ("Unframed or empty text", "Cue points to another transcript"):
                    raise
                tally["unsupported_text"] += 1
                continue
            if req is None:
                tally["direct"] += 1
                continue
            tally["decoder_turns"] += 1
            if repeats and arm == "policy":
                meter[name + "_policy_current"].append(measure_encoding(req, None, encode, repeats))
            n = len(req.base)
            fields["base_tokens"].append(n)
            fields["history_turns"].append(len(history))
            fields["dynamic_tokens"].append(len(req.tokens) - n)
            transient = req.transient
            fits = footprint(n) <= SNAPSHOT_LIMIT and len(req.tokens) + req.owner.reserve <= req.owner.context
            tally["transient"] += transient
            tally["unchanged"] += not transient
            tally["over_budget_transient"] += transient and not fits
            if transient and fits:
                group_rates[arm][group][-1] = 1
                tally["estimated_admitted"] += 1
                fields["estimated_full_snapshot_mib"].append(footprint(n) / 2**20)
            if future is None:
                continue
            spoken, gap = following(*future)
            if spoken is None or "<|" in spoken:
                tally["censored_partner"] += 1
                continue
            speech = tuple(encode(spoken))
            if len(speech) > req.owner.reserve or len(req.tokens) + len(speech) >= req.owner.context:
                tally["censored_reply_length"] += 1
                continue
            system = RANKED if arm != "policy" else POLICY
            kept = user if arm == "raw" else Turn("user", user.text)
            history_turns = [*history, kept, Turn("assistant", spoken)]
            ref = render_prompt(system, history_turns).removesuffix(MODEL + TEXT) + USER + TEXT
            target = tuple(encode(ref))
            if ref != req.next_primer(spoken) or target != req.base + req.tail(spoken, encode):
                raise ValueError("Incremental history and independent renderer disagree")
            if len(target) >= req.owner.context:
                tally["censored_context"] += 1
                continue
            tally["aligned_response_proxy"] += 1
            tally["followup_proxy"] += gap is not None
            current = req.tokens + speech
            lcp = common(current, target)
            if (lcp == len(current)) == transient:
                raise ValueError("Cue retention did not explain the observed alignment")
            baseline = len(target) if transient else len(target) - lcp
            outcome = replay(req, encode, spoken, eligible=fits)
            gain = n if outcome == "primed" else 0
            tally["installed"] += bool(gain)
            tally["baseline_input_tokens"] += baseline
            tally["projected_input_tokens"] += baseline - gain
            tally["always_restore_input_tokens"] += len(target) - n if fits else baseline
            tally["oracle_arbitrary_lcp_tokens"] += len(target) - lcp
            fields["avoided_tokens_per_aligned_pair"].append(gain)
            if gain:
                fields["anchored_tokens"].append(n)
                fields["matched_but_unsaved_tokens"].append(lcp - n)
                if gap is not None:
                    fields["proxy_lead_ms"].append(gap)
            if repeats and arm == "policy" and gain:
                meter["ami_policy_admitted"].append(measure_encoding(req, spoken, encode, repeats))
    if len(keys) != (817 if name == "ami" else 1328):
        raise ValueError("Expected all validation cues")
    for arm in ARMS:
        n = counts[arm]
        if n["direct"] + n["unsupported_text"] + n["decoder_turns"] != len(keys):
            raise ValueError("Missing denominator")
        if name == "ami" and n["decoder_turns"] != sum(
            n[k]
            for k in (
                "censored_partner",
                "censored_reply_length",
                "censored_context",
                "aligned_response_proxy",
            )
        ):
            raise ValueError("Incomplete adjacency accounting")
        by_arm[arm] = {
            "counts": dict(n),
            "group_admission_rate": stats(mean(s) for s in group_rates[arm].values()),
            "distributions": {k: stats(values) for k, values in rates[arm].items()},
        }
    return {"n": len(keys), "speakers": len(speakers), "arms": by_arm}, rates["policy"]["proxy_lead_ms"]


def projected_wait(gaps):
    rows = frozen_rows()
    cases = defaultdict(list)
    for (mode, i, suite, name), a in rows.items():
        if mode == "append" and suite == "policy":
            c = rows["checkpoint", i, suite, name]
            if a["reply_sha256"] == c["reply_sha256"]:
                cases[name].append((float(a["next_prime_s"]) * 1000, float(c["next_prime_s"]) * 1000))
    return stats(
        mean(median(exposed(a, c, gap) for a, c in values) for values in cases.values()) for gap in gaps
    )


def copy_only():
    result = {}
    for tokens in (119, 143):
        n = footprint(tokens)
        source = bytearray([0xAB]) * (1 << 20)
        pointer = ctypes.addressof(ctypes.c_ubyte.from_buffer(source))
        times = defaultdict(list)
        for _ in range(settings()["cpu_repeats"]):
            start = perf_counter_ns()
            snapshot = bytearray(n)
            slot = ctypes.addressof(ctypes.c_ubyte.from_buffer(snapshot))
            for offset in range(0, n, len(source)):
                ctypes.memmove(slot + offset, pointer, min(n - offset, len(source)))
            expected = sha256(snapshot).digest()
            middle = perf_counter_ns()
            if sha256(snapshot).digest() != expected:
                raise ValueError("Byte roundtrip failed")
            for offset in range(0, n, len(source)):
                ctypes.memmove(pointer, slot + offset, min(n - offset, len(source)))
            erase(snapshot)
            end = perf_counter_ns()
            times["allocate_copy_digest_ms"].append((middle - start) / 1e6)
            times["check_copy_wipe_ms"].append((end - middle) / 1e6)
            del snapshot
        result[str(tokens)] = {"bytes": n, "host_only": {k: stats(v) for k, v in times.items()}}
        del source
    return result


def run(mode, cache):
    if mode == "copy":
        result = copy_only()
        (cache / "host.json").write_text(json.dumps(result, indent=2) + "\n")
        print(result)
        return
    cfg = settings()
    observed = protocol()["files"]
    for relative, expected in observed.items():
        if digest(ROOT / relative) != expected:
            raise ValueError(f"Input changed {relative}")
    local = Vocabulary()
    parity = local.verify()
    encode = local.tokenize
    meter = defaultdict(list)
    repeats = cfg["cpu_repeats"] if mode == "measure" else 0
    data = decode(encode, observed, meter, repeats)
    print("Recorded server transitions", data["policy"], data["raw"], flush=True)
    natural, gaps = validation("ami", ami(observed), encode, meter, repeats)
    companion, _ = validation("v6", v6(), encode, meter, repeats)
    scripts = [Path(__file__), *sorted(Path(__file__).parent.glob("reasoning_branch*.py"))]
    stable = {
        "protocol_sha256": PROTO_SHA,
        "tokenizer_parity": parity,
        "post_registration_resource_changes": {
            "initial_host_copy_stopped_mib": 150.65625,
            "final_host_working_buffer_mib": 1,
            "initial_official_tokenizer_stopped_mib": 155.96875,
            "aborted_runs_swap_growth_mib": 0,
            "separately_authorized_official_tokenizer_ceiling_mib": 260,
            "official_tokenizer_guard_mib": 250,
            "official_tokenizer_minimum_available_gib": 6.4,
            "official_tokenizer_minimum_free_swap_mib": 550,
            "separately_approved_tokenizer_retry_stopped_mib": 357.34375,
            "official_tokenizer_abandoned": "native_allocation_between_interpreter_guard_checks",
            "local_replacement": "bounded_q2_metadata_only_then_byte_pair_encoding",
            "final_worker_stop_mib": 125,
            "final_worker_minimum_available_gib": 6,
            "final_worker_minimum_free_swap_mib": 480,
            "final_replay_permits_named_serial_fold": True,
            "final_clock_interleaves_whole_and_incremental": True,
            "timed_encoder": "metadata_python_bpe_not_tml_runtime_or_server",
            "cpu_only": True,
            "native_library_loaded": False,
        },
        "replay": {
            "commands": [
                "nice -n 16 .venv/bin/python -B -u scripts/reasoning_branch_guard.py test",
                "nice -n 16 .venv/bin/python -B -u scripts/reasoning_branch_guard.py copy",
                "nice -n 16 .venv/bin/python -B -u scripts/reasoning_branch_guard.py tokenizer",
                "nice -n 16 .venv/bin/python -B -u scripts/reasoning_branch_guard.py measure",
                "nice -n 16 .venv/bin/python -B -u scripts/reasoning_branch_guard.py verify",
                "nice -n 16 .venv/bin/python -B -S scripts/reasoning_branch_clocks.py",
            ],
            "snapshot": "exclusive_full_state_after_exact_committed_primer_before_dynamic_user_content",
            "token_tape": "retokenized_assistant_proxy_verified_lengths_do_not_establish_generated_token_identity",
            "observed_server_timing": "only_published_append_and_rolling_checkpoint_arms",
            "all_new_state_traffic": "host_bytes_or_token_mock_only",
            "native_round_trip_verified": False,
            "new_latency_claim": False,
            "incoming_token_time": "dynamic_tail_after_existing_primer_is_available_excludes_prior_priming",
            "history_token_time": "canonical_user_and_confirmed_spoken_reply_only_after_release",
            "exposure_horizon": "end_of_human_response_to_end_of_immediately_following_same_user_if_observed",
            "q4_clock_pair_scope": "first_primer_is_sequential_across_unrelated_cases_not_a_fresh_session",
        },
        "scripts": {p.name: digest(p) for p in scripts},
        "inputs_sha256": observed,
        "recorded": recorded(),
        "token_replay": data,
        "ami_validation": natural,
        "v6_validation": companion,
        "ami_gaps_with_q4_equal_replies_append_minus_checkpoint_wait_ms": projected_wait(gaps),
    }
    if mode == "verify":
        tracked = json.loads(SUMMARY.read_text())
        tracked.pop("measured_cpu")
        if tracked != stable:
            raise ValueError("Tracked study differs from deterministic replay")
        print("All deterministic measurements verified")
        return
    measured = {
        "utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "host_copy_only_not_native": json.loads((cache / "host.json").read_text()),
        "tokenization": costs(meter),
    }
    path = cache / "measure.json"
    path.write_text(json.dumps(stable | {"measured_cpu": measured}, indent=2, allow_nan=False) + "\n")
    print("Measured", path)
