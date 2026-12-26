import hashlib
import json
from collections import Counter
from pathlib import Path

from inkling_duplex.engine import Settings
from inkling_duplex.llm import Turn
from inkling_duplex.reasoning_call import TrustedCall, generate_trusted_reply
from inkling_duplex.reasoning_records import Column, RecordBook


FIELDS = [
    Column("course", ("workshop", "class")),
    Column("room", ("location", "studio")),
    Column("instructor", ("teacher", "tutor")),
    Column("day", ("weekday", "date")),
    Column("price", ("cost", "fee")),
]
ROWS = [
    ["Bookbinding", "Elm Hall", "Elliot", "Tuesday", "nineteen dollars"],
    ["Printmaking", "Birch Hall", "Divya", "Sunday", "forty dollars"],
    ["Weaving", "Pine Hall", "Jean", "Monday", "fifty dollars"],
]
SINGLE = [
    ("What's the room?", 1), ("What's the cost?", 4), ("Tell me the instructor.", 2),
    ("Where is the class?", 1), ("What day is it on?", 3), ("Who teaches that one?", 2),
    ("How much does it cost?", 4), ("And the tutor?", 2), ("Uh, which studio was that?", 1),
    ("Sorry, which weekday?", 3), ("Wait, what's the fee again?", 4), ("The teacher please.", 2),
]
NEGATIVE = [
    "I don't need the price.", "I heard the instructor.", "Don't say the room.",
    "Can I switch to next week?", "How much is parking?", "What do you mean by fee?",
    "How far is it from the station?", "No, the other one.", "What should I bring?",
    "Can you change the price?", "Is there a room left?", "Who was the previous tutor?",
    "I need a refund.", "My workshop is Bookbinding.", "What is your own name?",
]
SUFFIX = ("", " [delivery: urgent]", " [delivery: hesitant]")


def check(target):
    selected, other = ROWS[target][0], ROWS[(target + 1) % len(ROWS)][0]
    book = RecordBook(FIELDS, ROWS)
    result = []
    for group, requests in (("field", SINGLE), ("no_request", [(q, None) for q in NEGATIVE]),
                            ("off_row", [(f"What is the {field.name} for {other}?", None) for field in FIELDS[1:]]),
                            ("uncertain", [(q, None) for q, _ in SINGLE]),
                            ("partial", [(q, None) for q, _ in SINGLE]),
                            ("conflict", [(q, None) for q, _ in SINGLE])):
        for text, field in requests:
            output = []
            for suffix in SUFFIX:
                decision, spoken = {}, []
                context = TrustedCall(book, key=0, selected=selected)
                generate_trusted_reply(None, Settings(use_grounding=True), [Turn("user", text, text + suffix if suffix else "")],
                                       lambda phrase, t: spoken.append(phrase), context=context, decision=decision,
                                       final=group != "partial", uncertain=group == "uncertain",
                                       alternatives=("When does the next class open?",) if group == "conflict" else ())
                value = " ".join(spoken)
                found = [(i, j) for i, row in enumerate(ROWS) for j, v in enumerate(row[1:], 1) if v.casefold() in value.casefold()]
                key = [(target, field)] if field is not None else []
                if decision.get("source") != "trusted_record":
                    raise RuntimeError("Wrong source")
                outcome = "correct" if found == key and list(decision["cells"]) == key else "wrong" if found else "miss"
                output.append((outcome, value))
            result.append(dict(group=group, outcome=output[0][0], consistent=len(set(output)) == 1,
                               user=text, reply=output[0][1], target=selected))
    return result


if __name__ == "__main__":
    items = [v for i in range(len(ROWS)) for v in check(i)]
    summary = {group: dict(Counter(x["outcome"] for x in items if x["group"] == group)) for group in sorted({x["group"] for x in items})}
    report = dict(summary=summary, consistent=sum(x["consistent"] for x in items), n=len(items), suffixes=len(SUFFIX),
                  sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    print(report)
    path = Path("out/encoder_v6/call_blind")
    path.mkdir(exist_ok=True)
    ident = hashlib.sha256(Path("src/inkling_duplex/reasoning_call.py").read_bytes()).hexdigest()
    (path / (ident + ".json")).write_text(json.dumps(dict(report, records=items), indent=2))
