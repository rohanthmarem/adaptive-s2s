from scripts import v6_prosem as ps
from scripts import v6_reply_corpus as corpus

PLAN = corpus.PLAN
DESTINATION = corpus.ROOT / "semantic.json"
FIELDS = ("script_id", "speaker", "history", "script_text", "delivery")


def public_context(panel):
    clips = []
    for row in panel["clips"]:
        match = corpus.AUDIO_PATH.fullmatch(row["audio_path"])
        if (
            not match
            or row["speaker"] != "cremad_" + match[1]
            or row["script_id"] != "cremad_" + match[2]
            or corpus.CODES.get(match[3]) != row["delivery"]
            or row["recording_setup"] != "cremad_studio"
            or row["evidence"] != "good"
            or row["split"] != "test"
            or not row["history"]
            or any(set(turn) != {"role", "text"} for turn in row["history"])
        ):
            raise ValueError("Expected the held English panel")
        clips.append({k: row[k] for k in FIELDS})
    return {"clips": clips, "pairs": panel["pairs"], "expressive_pairs": panel["expressive_pairs"]}


def verify(replies, score):
    expected = {
        arm for study, arms in PLAN["studies"].items() for arm in arms + PLAN["controls"][study]
    }
    if set(replies) != expected or set(score["arms"]) != expected:
        raise ValueError("Missing arm in the semantic review")
    n = PLAN["cohort"]["test"]["clips"]
    for arm, rows in replies.items():
        limits = rows["limited"]
        if (
            len(rows["texts"]) != n
            or len(limits) != n
            or any(not isinstance(x, str) for x in rows["texts"])
            or any(not isinstance(x, bool) for x in limits)
            or sum(limits) != score["arms"][arm]["unique"]["at_limit"]
        ):
            raise ValueError("Generated replies disagree with the frozen English results")


def main():
    score = corpus.read("test")
    locks = {s: ps.committed(corpus.receipt(s + "_predictions")) for s in PLAN["studies"]}
    if locks != score["locks"]:
        raise ValueError("Prediction receipts do not match the committed score")

    from scripts import v6_reply_report as report

    stamp, records = report.verified_locks()
    tokenizer, panel, _, _ = report.held_panel(stamp)
    replies = {}
    for study, record in records.items():
        root = report.runner.result(study, record["job"])
        for key in PLAN["studies"][study] + PLAN["controls"][study]:
            name = key + ".npz"
            raw = report.audio.load(root / name, record["outputs"][name])
            texts, limited = report.translations(raw, tokenizer.decode, stamp["stops"])
            replies[key] = {"texts": texts, "limited": limited}
    verify(replies, score)
    train = sorted({row["target_reply"] for row in corpus.panels()["train"]["clips"]})
    if len(train) != PLAN["cohort"]["train"]["replies"]:
        raise ValueError("Changed public training inventory")
    payload = {
        "test": public_context(panel),
        "replies": replies,
        "train": train,
        "locks": locks | {"test": ps.committed(corpus.receipt("test"))},
    }
    ps.write_json(DESTINATION, payload)
    print(DESTINATION, ps.digest(DESTINATION))


if __name__ == "__main__":
    main()
