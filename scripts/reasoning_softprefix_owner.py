import json
from collections import Counter, defaultdict
from pathlib import Path

from scripts import reasoning_softprefix_lock as lock
from scripts import v6_reply_corpus as corpus


METADATA = Path("out/causal_prosody_v4/cache/affect_meta.json")
FIELDS = ("corpus", "path", "fold", "sentence_code", "speaker", "text",
          "label", "modal_human_label", "human_agree_acted")
DELIVERIES = ("happy", "sad", "angry", "fearful")


def select(meta, cohort):
    candidates = defaultdict(dict)
    seen = set()
    for item in meta:
        if item.get("corpus") != "cremad" or item.get("label") not in ("neutral", *DELIVERIES):
            continue
        scene = item["sentence_code"]
        splits = [k for k, c in cohort.items() if item["fold"] in c["folds"] and scene in c["scenes"]]
        if not splits or item.get("label") != item.get("modal_human_label"):
            continue
        agreement = float(item.get("human_agree_acted") or 0)
        if agreement < 0.5:
            continue
        match = corpus.AUDIO_PATH.fullmatch(item["path"])
        lock.require(len(splits) == 1 and 0.5 <= agreement <= 1 and match and scene == match[2]
                     and item["speaker"] == "cremad_" + match[1] and item["path"] not in seen
                     and corpus.CODES.get(match[3]) == item["label"], "Unexpected public CREMA metadata")
        seen.add(item["path"])
        group = candidates[splits[0], item["speaker"], scene]
        prior = group.get(item["label"])
        if prior is None or agreement > float(prior["human_agree_acted"]):
            group[item["label"]] = {k: item[k] for k in FIELDS}
    return candidates


def rebuild(groups, scenarios, prompt):
    counts = Counter()
    rows, identities = [], {}
    for (split, actor, scene), labels in sorted(groups.items()):
        if "neutral" not in labels:
            continue
        scenario = scenarios[scene]
        for emotion in DELIVERIES:
            key = split, actor, emotion
            if emotion not in labels or (split == "train" and counts[key] >= 3):
                continue
            counts[key] += 1
            pair = f"{split}_{actor}_{scene}_neutral_vs_{emotion}"
            for role in ("neutral", emotion):
                meta = labels[role]
                response, action = scenario["replies"][role]
                row = {
                    "example_id": f"{pair}_{role}", "pair_id": pair,
                    "split": split, "speaker": actor, "recording_setup": "cremad_studio",
                    "script_id": "cremad_" + scene, "script_text": meta["text"],
                    "delivery": role, "audio_path": meta["path"], "evidence": "good",
                    "system_prompt": prompt, "target_reply": response, "allowed_action": action,
                    "history": [{"role": "assistant", "text": scenario["context"]}],
                    "needs_audio": True,
                }
                corpus.validate_source(row)
                corpus.verify_fold(row, meta)
                rows.append(row)
                identities[meta["path"]] = meta
    return {"rows": rows, "metadata": identities}


def extract():
    lock.one_thread()
    lock.sources()
    references = lock.references()
    cfg = lock.plan()
    src = references["reply_plan"]["sources"]
    target = lock.ROOT / "owner.json"
    lock.require(not target.exists() and not lock.record("owner").exists(), "Existing public extraction")
    lock.require_local(METADATA)
    expected = references["reply_inputs"]["folds"]
    lock.require(lock.digest(METADATA) == expected, "Unrecognized metadata source")
    with METADATA.open("rb") as stream:
        groups = select(json.load(stream), cfg["cohort"])
    lock.require(lock.digest(METADATA) == expected, "Metadata changed during filtering")
    public = rebuild(
        groups,
        lock.literal(src["scenario_revision"], src["scenario_builder"], "CREMAD_SCENARIOS"),
        lock.literal(src["scenario_revision"], src["scenario_default"], "DEFAULT_SYSTEM_PROMPT"),
    )
    row_sha = corpus.fingerprint(public["rows"])
    lock.require(row_sha == src["sha256"], "Public inventory differs from the pinned reply study")
    lock.write(target, public)
    lock.publish("owner", {"source": expected, "public": lock.digest(target), "rows_sha": row_sha,
                           "rows": len(public["rows"]), "clips": len(public["metadata"])})


if __name__ == "__main__":
    with lock.host_guard():
        extract()
