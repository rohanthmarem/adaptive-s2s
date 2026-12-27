import math
import re
from operator import index


YN, WH = 1, 2
_SPLITS = {
    "train": ("train_act", "train_reply"),
    "dev": ("dev_both", "dev_wording", "dev_symbols", "dev_polarity"),
    "test": ("test_both", "test_wording", "test_symbols", "test_polarity", "legacy"),
}
_ACT = ("Classify the Korean question.", "wh-question", "yes/no question")
_REPLY = ("What response does the speaker seek?", "give a detail", "confirm or deny")
_DEV = ("How should the listener answer?", "fill a blank like who or where", "say yes or no")
_TEST = ("Which reply fits this question?", "specify an unknown detail", "state whether something is true")
_LEGACY = ("What does this Korean speaker want in reply?", "a specific detail", "yes or no")


def _options(letters, wording):
    x, y = letters
    question, detail, binary = wording
    return tuple(letters), (
        f"{question} {x} {detail}, {y} {binary}. Answer {x} or {y}.",
        f"{question} {x} {binary}, {y} {detail}. Answer {x} or {y}.",
    )


def _polarity(letters, detail, binary):
    x, y = letters
    suffix = f" {x} yes, {y} no. Answer {x} or {y}."
    return tuple(letters), (detail + suffix, binary + suffix)


_PROMPTS = {
    "train_act": _options("HK", _ACT),
    "train_reply": _options("PR", _REPLY),
    "dev_both": _options("LM", _DEV),
    "dev_wording": _options("HK", _DEV),
    "dev_symbols": _options("LM", _ACT),
    "dev_polarity": _polarity(
        "LM", "Is this a wh-question?", "Is this a yes/no question?",
    ),
    "test_both": _options("XY", _TEST),
    "test_wording": _options("HK", _TEST),
    "test_symbols": _options("XY", _ACT),
    "test_polarity": _polarity(
        "XY", "Must a direct answer supply a particular detail?", "Would a plain yes or no answer this question?",
    ),
    "legacy": _options("AB", _LEGACY),
}


def variants(part):
    if part not in _SPLITS:
        raise ValueError("Unknown ProSem split")
    return _SPLITS[part]


def reader(source, part):
    other = {"FEMALE": "MALE", "MALE": "FEMALE"}
    if source not in other or part not in _SPLITS:
        raise ValueError("Unknown speaker or split")
    return other[source] if part == "test" else source


def train_variant(pair_index, epoch):
    pair_index, epoch = index(pair_index), index(epoch)
    if pair_index < 0 or epoch < 1:
        raise ValueError("Use zero-based pairs and one-based epochs")
    return _SPLITS["train"][(pair_index + epoch - 1) % 2]


def symbols(variant):
    if variant not in _PROMPTS:
        raise ValueError("Unknown prompt variant")
    return _PROMPTS[variant][0]


def choices(variant):
    return tuple(32 + ord(letter) - ord("A") for letter in symbols(variant))


def prompt(text, variant, order):
    if not isinstance(text, str) or not re.fullmatch("[가-힣 ]+", text) or not text.strip():
        raise ValueError("Expected the original Korean transcript only")
    if variant not in _PROMPTS or index(order) not in (0, 1):
        raise ValueError("Unknown prompt or order")
    return _PROMPTS[variant][1][order], text


def target(label, variant, order):
    label, order = index(label), index(order)
    if label not in (WH, YN) or order not in (0, 1):
        raise ValueError("Expected an ordered WH/YN contrast")
    return choices(variant)[order if label == WH else 1 - order]


def check_tokenizer(tokenizer, render, text="어디 가요"):
    if tokenizer.pad_token_id != 248044:
        raise ValueError("Unexpected Qwen padding ID")
    lengths = {}
    for variant in _PROMPTS:
        for order in (0, 1):
            system, utterance = prompt(text, variant, order)
            for count in (0, 8):
                ids = list(render(system, utterance, count))
                block = "<|audio_start|>" + "<|audio_pad|>" * count + "<|audio_end|>" if count else ""
                chat = tokenizer.apply_chat_template(
                    [{"role": "system", "content": system}, {"role": "user", "content": block + utterance}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False,
                )
                slots = [i for i in ids if i in (248070, 248076, 248071)]
                expected = [248070, *([248076] * count), 248071] if count else []
                if (not 0 < len(ids) <= 144 or tokenizer.pad_token_id in ids
                        or slots != expected or tokenizer.encode(chat, add_special_tokens=False) != ids):
                    raise ValueError("Unexpected Qwen prompt boundary or audio slots")
                for symbol, token in zip(symbols(variant), choices(variant), strict=True):
                    if tokenizer.encode(chat + symbol, add_special_tokens=False) != ids + [token]:
                        raise ValueError("Unexpected Qwen continuation token")
                if count:
                    lengths.setdefault(variant, []).append(len(ids))
    return lengths


def pairs(labels, groups):
    by_script = {}
    for row, (label, group) in enumerate(zip(labels, groups, strict=True)):
        label = index(label)
        entries = by_script.setdefault(group if isinstance(group, str) else index(group), {})
        if not 0 <= label < 7 or label in entries:
            raise ValueError("Unknown or repeated act within a script")
        entries[label] = row
    if not by_script or any(not 2 <= len(group) <= 4 for group in by_script.values()):
        raise ValueError("Expected complete groups for one reader")
    return tuple(
        (entries[WH], entries[YN])
        for _, entries in sorted(by_script.items())
        if WH in entries and YN in entries
    )


def _margins(logits, top, ids):
    margins = []
    for scores, tokens in zip(logits, top, strict=True):
        if len(scores) != 2 or len(tokens) != 2:
            raise ValueError("Expected both prompt orders for every row")
        row = []
        for order, ((x, y), token) in enumerate(zip(scores, tokens, strict=True)):
            gap = float(x) - float(y)
            if not math.isfinite(gap) or index(token) < 0:
                raise ValueError("Invalid model prediction")
            if token in ids and token != ids[int(gap < 0)]:
                raise ValueError("Native token disagrees with choice logits")
            row.append(gap if order == 0 else -gap)
        margins.append(row)
    return margins


def evaluate(variant, pairs, logits, top):
    ids = choices(variant)
    margins = _margins(logits, top, ids)
    used = set()
    correct, valid = [0, 0], [0, 0]
    both = swapped = free = free_swap = averaged = flips = ties = 0
    ordered = 0.0
    for wh, yn in pairs:
        wh, yn = index(wh), index(yn)
        if wh == yn or {wh, yn} & used or min(wh, yn) < 0 or max(wh, yn) >= len(margins):
            raise ValueError("Repeated or missing recording in contrasts")
        used.update((wh, yn))
        detail, binary = margins[wh], margins[yn]
        hit = [a > 0 > b for a, b in zip(detail, binary, strict=True)]
        both += all(hit)
        swapped += all(a < 0 < b for a, b in zip(detail, binary, strict=True))
        averaged += sum(detail) > 0 > sum(binary)
        delta = sum(detail) - sum(binary)
        ordered += (delta > 0) + 0.5 * (delta == 0)
        for order in range(2):
            correct[order] += hit[order]
            valid[order] += (top[wh][order] in ids) + (top[yn][order] in ids)
        for a, b in (detail, binary):
            ties += a == 0 or b == 0
            flips += (a > 0 and b > 0) or (a < 0 and b < 0)
        first, second = tuple(top[wh]), tuple(top[yn])
        free += first == ids and second == ids[::-1]
        free_swap += first == ids[::-1] and second == ids
    n = len(used) // 2
    if not n:
        raise ValueError("No WH/YN pairs")
    return {
        "pairs": n,
        "both_correct_each": correct,
        "both_orders_correct": both,
        "both_orders_swapped": swapped,
        "free_both_orders_correct": free,
        "free_both_orders_swapped": free_swap,
        "free_letter_count_by_order": valid,
        "choice_flips": flips,
        "choice_tied_rows": ties,
        "mean_margin_both": averaged,
        "ordered": ordered / n,
    }
