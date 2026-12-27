import calendar
import json
import re
from collections import Counter
from datetime import date
from http import HTTPStatus
from types import SimpleNamespace

from inkling_duplex.engine import plan_turn
from inkling_duplex.llm import Turn, render_prompt
from policy_reply_pilot import COUNTRIES, runtime, sha, stamp
from policy_spoken_question import delivery_fields
from reasoning_branch_tokens import HEADER_BYTES, HEADER_SHA, Vocabulary

LEXEME = re.compile(r"[^\W_]+(?:'[^\W_]+)*")


def canonical(text):
    return tuple(LEXEME.findall(text.casefold().replace("’", "'")))


def status(cue):
    if not cue:
        return "", ()
    _, end = json.JSONDecoder().raw_decode(cue)
    tail = cue[end:].strip()
    marks = []
    for entry in tail.split():
        if entry.startswith("heard="):
            marks.append(entry.split("@")[0])
        elif entry.startswith("emphasis="):
            marks.append(entry.split("(")[0])
        elif entry == "terminal=rise" or entry.startswith(("appeal=", "uncertain=", "urgency=", "hesitation=", "cutoff=")):
            marks.append(entry)
    return tail, tuple(marks)


def rebind(text, heard, cue):
    if not heard or canonical(text) != canonical(heard) or delivery_fields(heard, cue) is None:
        return None
    tail, _ = status(cue)
    emphasis = re.search(r"emphasis=w([0-9]+)\(([^()]*)\)", tail)
    if emphasis:
        index = int(emphasis[1]) - 1
        words = text.split()
        if index >= len(words) or words[index].casefold() != emphasis[2].casefold():
            return None
        tail = tail[:emphasis.start(2)] + words[index] + tail[emphasis.end(2):]
    rebound = json.dumps(text, ensure_ascii=False) + " " + tail
    return rebound if delivery_fields(text, rebound) is not None else None


def distribution(values):
    ordered = sorted(values)
    if not ordered:
        return {"n": 0}
    return {
        "n": len(values), "minimum": ordered[0], "p50": ordered[(len(values) - 1) // 2],
        "p95": ordered[(95 * len(values) - 1) // 100], "maximum": ordered[-1],
    }


def render(settings, text, cue):
    if not text:
        return "silent", ""
    if "<|" in text or cue and delivery_fields(text, cue) is None:
        return "invalid", ""
    decision = {}
    turns, direct = plan_turn(settings, [Turn("user", text, cue)], decision=decision)
    if direct:
        return decision["source"], ""
    if decision != {"source": "model"}:
        raise ValueError("Unknown route")
    return "model", render_prompt(settings.system, turns, effort=settings.effort)


class Renderer:
    def __init__(self, vocab=None):
        config = runtime()
        self.settings = SimpleNamespace(**config["settings"], planner=None, check=None, join_unspoken=False)
        self.vocab = Vocabulary() if vocab is None else vocab
        self.context = config["decoder"]["n_ctx"]
        self.reserve = config["decoder"]["max_tokens"]
        self.cache = {}

    def request(self, text, cue=""):
        key = text, cue
        if key not in self.cache:
            self.cache[key] = self._render(text, cue)
        return self.cache[key]

    def _render(self, text, cue):
        source, prompt = render(self.settings, text, cue)
        if source != "model":
            return {"source": source}
        ids = self.vocab.tokenize(prompt)
        if self.vocab.decode(ids) != prompt:
            raise ValueError("Non-reversible prompt encoding")
        return {
            "source": "model", "tokens": len(ids), "id": stamp(ids), "prompt": stamp(prompt),
            "fits": len(ids) + self.reserve <= self.context,
        }

    def view(self, text, description):
        cue = description["cue"]
        full = self.request(text, cue)
        plain = self.request(text)
        valid = bool(cue) and delivery_fields(text, cue) is not None and "<|" not in text
        tail, markers = status(cue) if valid else ("", ())
        tags = tail.rsplit(" ; ", 1)[-1].split()
        good = valid and description["evidence"] == "good" and "evidence=good" in tags
        return {
            "text": text, "cue": cue, "valid": valid, "good": good, "fields": tail, "markers": markers,
            "full": full, "plain": plain, "evidence": description["evidence"],
        }

    def profiles(self, items, observations):
        records = {}
        for i, item in enumerate(items):
            text = item["reference"]
            views = {"transcript": self.request(text)}
            if observations:
                row = observations[i]
                if row["id"] != item["id"]:
                    raise ValueError("Wrong row order")
                views["actual"] = self.view(row["heard"], row["actual"])
                views["reference"] = self.view(text, row["reference"])
                cue = rebind(text, row["heard"], row["actual"]["cue"])
                if cue:
                    views["normalized"] = self.view(text, row["actual"] | {"cue": cue})
            records[item["id"]] = views
        return records


def controls():
    for index in range(64):
        year, month, day = 1950 + index, 1 + index * 7 % 12, 1 + index * 13 % 28
        target = date(year, month, day)
        yield "calendar", f"Which weekday was {target:%B} {day}, {year}?", calendar.day_name[target.weekday()]
    for state in HTTPStatus:
        yield "http_status", f"What is the HTTP status code for {state.phrase}?", str(state.value)
    countries = [row.split("\t", 1) for row in COUNTRIES.read_text().splitlines() if row and not row.startswith("#")]
    for code, country in sorted(countries, key=lambda row: stamp(row[0]))[:64]:
        yield "iso_3166", f"What is the two-letter ISO country code for {country}?", code


def fact_profile(renderer):
    result = {"country_source": sha(COUNTRIES), "vocab_sha": HEADER_SHA, "metadata_bytes": HEADER_BYTES}
    prompts, targets = set(), {}
    for family, text, answer in controls():
        if not answer or text in prompts:
            raise ValueError("Duplicate fact or empty target")
        prompts.add(text)
        targets[text] = answer
        group = result.setdefault(family, Counter())
        group["questions"] += 1
        group["target_tokens_fit"] += int(len(renderer.vocab.ordinary(answer)) <= renderer.reserve)
        constraint = " Give only the weekday." if family == "calendar" else " Only the code."
        for variant, prompt in (("base", text), ("constrained", text + constraint)):
            plain = renderer.request(prompt)
            group[f"{variant}_{plain['source']}"] += 1
            for tag in ("terminal=fall", "terminal=rise appeal=high", "terminal=fall urgency=high"):
                cue = json.dumps(prompt, ensure_ascii=False) + f" w1-w{len(prompt.split())} {tag} evidence=good"
                marked = renderer.request(prompt, cue)
                group["synthetic_suffixes"] += 1
                group["route_changes"] += int(marked["source"] != plain["source"])
                group["model_inputs_fit"] += int(marked.get("fits", False))
    result["independent_fact_digest"] = stamp(targets)
    return result
