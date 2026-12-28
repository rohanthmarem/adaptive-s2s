from __future__ import annotations

import hashlib
import re
from itertools import groupby

from inkling_duplex.confirmed_clause import ConfirmedReplies

from .offline import text_modules
from .counts import Observation, summarize

_ID = re.compile("[0-9a-f]{64}")
_BASE = {"utterance_id", "audio_sha256", "family_id", "code", "status"}
_GENERATED = _BASE | {"tokens", "prefixes", "result"}


def _uint(value):
    return type(value) is int and value >= 0


def _strings(values):
    return all(isinstance(s, str) and s and s == s.strip() for s in values)


def _validate_panel(rows, identity):
    if not isinstance(rows, list) or len(rows) != identity["turns"]:
        raise ValueError("Incomplete validation archive")
    order = []
    for row in rows:
        if not isinstance(row, dict) or not _BASE.issubset(row):
            raise ValueError("Incomplete row")
        key, sha, family = row["utterance_id"], row["audio_sha256"], row["family_id"]
        if not _strings((key, sha, family)) or not _ID.fullmatch(sha):
            raise ValueError("Malformed validation identity")
        if not _uint(row["code"]) or row["code"] >= 5:
            raise ValueError("Expected a predicted hard code")
        order.append((key, sha))
    hashes = [sha for _, sha in order]
    digest = hashlib.sha256(b"".join(bytes.fromhex(sha) for sha in hashes)).hexdigest()
    if (order != sorted(order) or len(set(hashes)) != len(rows)
            or digest != identity["order_sha256"]):
        raise ValueError("Changed validation order")
    for _, grouped in groupby(rows, key=lambda r: r["utterance_id"]):
        pair = list(grouped)
        if len(pair) != 2 or pair[0]["family_id"] != pair[1]["family_id"]:
            raise ValueError("Incomplete wording pair")


class _RecordedVocab:
    def __init__(self, tokens, prefixes, special):
        self.tokens = tokens
        self.prefixes = prefixes
        self.all_special_ids = special

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        if (skip_special_tokens or clean_up_tokenization_spaces
                or list(ids) != self.tokens[:len(ids)] or len(ids) > len(self.prefixes)):
            raise ValueError("Unexpected decode request")
        return self.prefixes[len(ids) - 1] if ids else ""


def _observe(row, special, decoder, runtime):
    family = row["family_id"]
    if row["status"] in ("failure", "cancelled") and set(row) == _BASE:
        return Observation(family, row["status"])
    if row["status"] != "generated" or set(row) != _GENERATED:
        raise ValueError("Missing reservation or unexpected generation fields")
    stops = decoder["stops"]
    tokens = row["tokens"]
    limit = decoder["max_new_tokens"]
    if (not isinstance(tokens, list) or not 0 < len(tokens) <= limit
            or not all(map(_uint, tokens)) or set(tokens[:-1]).intersection(stops)
            or tokens[-1] not in stops and len(tokens) != limit):
        raise ValueError("Invalid greedy stopping record")
    body = tokens[:-1] if tokens[-1] in stops else tokens
    prefixes = row["prefixes"]
    if (not isinstance(prefixes, list) or len(prefixes) != len(body)
            or not all(isinstance(s, str) for s in prefixes)):
        raise ValueError("Incomplete cumulative decode trace")
    vocab = _RecordedVocab(body, prefixes, special)
    native = runtime.decode(vocab, tokens, stops)
    if (row["result"] != native or any(type(row["result"][k]) is not type(v) for k, v in native.items())):
        raise ValueError("Native final decode mismatch")
    owner = ConfirmedReplies()
    turn = owner.begin(vocab, stops, endpoint_confirmed=True, final_asr=True)
    proposals = [head for token in tokens if (head := turn.observe(token))]
    if len(proposals) > 1 or owner.take(turn) is not None:
        raise ValueError("Duplicate or unauthorized release")
    reason = turn.finish(tokens)
    plan = owner.take(turn)
    if bool(plan) != native["speakable"] or owner.take(turn) is not None:
        raise ValueError("Changed disposition or duplicate delivery")
    if not plan:
        return Observation(family, reason, proposed=bool(proposals))
    if (plan.text != native["text"] or " ".join(plan.parts) != plan.text or not all(plan.parts)
            or len(plan.parts) != 1 + (reason == "eligible")
            or reason == "eligible" and (not proposals or proposals[0].text != plan.parts[0])):
        raise ValueError("Changed approved text or private head")
    return Observation(
        family, reason, plan.structural, bool(proposals),
        len(body) - proposals[0].tokens_seen if reason == "eligible" else None,
        hashlib.sha256(plan.text.encode()).hexdigest(),
    )


def screen(archive, identity):
    if (set(archive) != {"split", "decoder", "special_ids", "rows"}
            or archive["split"] != "validation" or archive["decoder"] != identity["decoder"]):
        raise ValueError("Unapproved generation source")
    decoder = identity["decoder"]
    special = archive["special_ids"]
    if (not isinstance(special, list) or not all(map(_uint, special))
            or len(set(special)) != len(special) or not set(decoder["stops"]).issubset(special)):
        raise ValueError("Invalid special token metadata")
    rows = archive["rows"]
    _validate_panel(rows, identity)
    with text_modules() as runtime:
        observations = [_observe(row, special, decoder, runtime) for row in rows]
    return summarize(observations)
