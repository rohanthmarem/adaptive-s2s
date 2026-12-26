from __future__ import annotations

import collections
import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf

from adaptive_s2s.causal_prosody import DEFAULT_CAUSAL_MODEL, RATE, RANKING_AXES, CausalProsodyAnalyzer
from inkling_duplex.llm import RANKING_GUIDANCE, Turn, render_prompt

from phase2_dataset import (
    HELDOUT_INVARIANTS,
    HELDOUT_MISSING,
    HELDOUT_SCENARIOS,
    TRAIN_INVARIANTS,
    TRAIN_MISSING_AND_FACTUAL,
    TRAIN_SCENARIOS,
)
from phase3_dataset import EXTRA_TRAIN_INVARIANTS, EXTRA_TRAIN_MISSING_OVERLAP, _adapt_cue_to_text
from phase4_emotion_dataset import (
    FEARFUL_CALM_HELDOUT,
    FEARFUL_CALM_TRAIN,
    HELDOUT_FACTUAL_CONTROLS,
    PHASE4_HELDOUT_PROMPTS,
    PHASE4_TRAIN_PROMPTS,
    SURPRISED_NEUTRAL_HELDOUT,
    SURPRISED_NEUTRAL_TRAIN,
    TONE_SCENARIOS_PATH,
    _extract_sbc_hesitant_and_ami_overlap_pools,
    _history_from_context,
    score_phase4_reply,
    summarize_phase4_eval,
)
from pilot_dataset import PilotExample, validate_rows

PHASE5_EXTRA_PATH = Path(__file__).resolve().parent / "phase5_extra_scenarios.json"

EMO_TO_ACTION = {
    "neutral": "neutral_continue",
    "happy": "reciprocate_happy",
    "sad": "empathize_sad",
    "angry": "ack_angry",
    "fearful": "reassure_fearful",
    "surprised": "engage_surprised",
    "sarcastic": "read_sarcasm",
}


def _collect_source_speakers(cues_jsonl: Path) -> set[str]:
    speakers: set[str] = set()
    for line in Path(cues_jsonl).read_text().splitlines():
        if not line.strip():
            continue
        spk = str(json.loads(line).get("speaker") or "").strip()
        if spk:
            speakers.add(spk)
    return speakers


def _load_v5_cue_pools(
    cues_jsonl: Path,
    *,
    exclude_speakers: set[str] | None = None,
    excluded_stats: dict[str, int] | None = None,
) -> dict[str, list[dict]]:
    """Load development OOF (train) or heldout-split (test) v4/v5 causal cues across all corpora.

    ZERO circular student post-filtering: only filters by human ground-truth consensus on CREMA-D/IEMOCAP
    and evidence=good so genuine perception ambiguity stays identically in train and test.
    """
    pools: dict[str, list[dict]] = collections.defaultdict(list)
    excluded_rows = 0
    excluded_spks: set[str] = set()
    for line in Path(cues_jsonl).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        spk = str(r.get("speaker") or "").strip()
        if exclude_speakers and spk in exclude_speakers:
            excluded_rows += 1
            excluded_spks.add(spk)
            continue
        if r.get("evidence") != "good":
            continue
        corp = r.get("corpus", "")
        if corp == "cremad":
            if r.get("modal_human_label") != r.get("label") or float(r.get("human_agree_acted", 0.0)) < 0.50:
                continue
        elif corp == "iemocap":
            if float(r.get("human_agree_acted", 0.0)) < 0.45:
                continue
        if r.get("is_hesitant"):
            pools["hesitant"].append(r)
        if r.get("is_sarcastic"):
            pools["sarcastic"].append(r)
        if r.get("label") and r["label"] != "hesitant":
            pools[r["label"]].append(r)
    if excluded_stats is not None:
        excluded_stats["excluded_test_rows"] = excluded_rows
        excluded_stats["excluded_test_speakers"] = len(excluded_spks)
    return dict(pools)


def _attrs_from_record(rec: dict, *, strip_non_hes_tone: bool = False) -> str:
    raw = str(rec.get("compact_attrs") or rec.get("compact_cue") or "").strip()
    # Strip leading w1-wN span tag if present so _adapt_cue_to_text cleanly re-indexes to user_text
    raw = re.sub(r"^w\d+(?:-w\d+)?\s+", "", raw)
    if strip_non_hes_tone:
        raw = re.sub(r"\s*tone=(?:angry|disgusted|fearful|happy|sad|calm|surprised)\b", "", raw)
        raw = re.sub(r"\s+", " ", raw).strip()
    return raw or "terminal=flat length=usual rate=stable evidence=good"


def verify_ranking_clips(
    student: Path = DEFAULT_CAUSAL_MODEL, root: Path = Path("out/ranking_dataset"), *, affect_path: Path | None = None
) -> list[dict]:
    analyzer = CausalProsodyAnalyzer.from_checkpoint(student, affect_path=affect_path)
    if analyzer.student is None or analyzer.student.ranking_head is None:
        raise ValueError(f"Expected a ranking checkpoint at {student}")
    pairs = json.loads((root / "master_manifest.json").read_text())["pairs"]
    needed = {(corpus, axis) for corpus in ("ami", "sbc") for axis in RANKING_AXES}
    clips = []
    for pair in pairs:
        corpus = pair["corpus"]
        if pair["split"] != "test" or not any((corpus, axis) in needed for axis in RANKING_AXES):
            continue
        for slot, text in zip("AB", pair["texts"], strict=True):
            code = f"{pair['pair_id']}_{slot}"
            path = root / "clips" / f"{code}.wav"
            audio, rate = sf.read(path, dtype="float32")
            if rate != RATE or audio.ndim != 1:
                raise ValueError(f"Expected mono {RATE} Hz audio at {path}")
            analyzer.reset()
            turn = analyzer.analyze(audio, text)
            if not turn.spans or not turn.spans[-1].ranking_active:
                continue
            span = turn.spans[-1]
            if span.hesitation_likely == span.urgency_likely:
                continue
            axis = "hesitation" if span.hesitation_likely else "urgency"
            if (corpus, axis) not in needed:
                continue
            prompt = render_prompt("Reply briefly.", [Turn("user", text, cue_suffix=turn.formatted)])
            if f"{axis}=high" not in turn.formatted or RANKING_GUIDANCE not in prompt or turn.formatted not in prompt:
                raise RuntimeError(f"Missing {axis} in prompt for {code}")
            if turn.style.clarify_hint != span.hesitation_likely or turn.style.evidence != "good":
                raise RuntimeError(f"Unexpected ranking style for {code}")
            clips.append(dict(path=str(path), sentence_code=code, speaker=pair["speaker"], corpus=corpus,
                              rank_probe=axis, label=corpus, human_agree_acted=None))
            needed.remove((corpus, axis))
    if needed:
        raise RuntimeError(f"Missing single-axis test examples for {sorted(needed)}")
    return clips


def build_phase5_datasets(
    *,
    v5_dir: Path = Path("out/causal_prosody_v4"),
    seed: int = 42,
    shuffle_train_cues: bool = False,
) -> tuple[list[PilotExample], list[PilotExample], dict]:
    """Build balanced Phase 5 multi-emotion + invariance policy datasets grounded in real OOF/test v5 audio cues."""
    rng = np.random.default_rng(seed)
    oof_path = v5_dir / "oof_train_cues.jsonl"
    test_path = v5_dir / "test_cues.jsonl"
    dev_speakers = _collect_source_speakers(oof_path)
    excluded_stats: dict[str, int] = {}
    oof_pools = _load_v5_cue_pools(oof_path)
    test_pools = _load_v5_cue_pools(test_path, exclude_speakers=dev_speakers, excluded_stats=excluded_stats)

    pool_cache = v5_dir / "sbc_ami_pools.json"
    if pool_cache.is_file():
        pc = json.loads(pool_cache.read_text())
        sbc_tr, ov_tr, sbc_te, ov_te = pc["sbc_tr"], pc["ov_tr"], pc["sbc_te"], pc["ov_te"]
    else:
        sbc_tr, ov_tr = _extract_sbc_hesitant_and_ami_overlap_pools(v5_dir / "student.pt", "train", max_sbc=140, max_ov=180)
        sbc_te, ov_te = _extract_sbc_hesitant_and_ami_overlap_pools(v5_dir / "student.pt", "test", max_sbc=140, max_ov=180)
        pool_cache.write_text(json.dumps({"sbc_tr": sbc_tr, "ov_tr": ov_tr, "sbc_te": sbc_te, "ov_te": ov_te}))

    def _make_pool_picker(pools: dict[str, list[dict]], sbc_hes: list[str], split_tag: str):
        ordered: dict[str, list[dict]] = {}
        for k, items in pools.items():
            by_c: dict[str, list[dict]] = collections.defaultdict(list)
            for it in items:
                by_c[it.get("corpus", "other")].append(it)
            for v in by_c.values():
                perm = rng.permutation(len(v))
                v[:] = [v[int(i)] for i in perm]
            mixed: list[dict] = []
            c_keys = sorted(by_c.keys())
            while any(by_c[ck] for ck in c_keys):
                for ck in c_keys:
                    if by_c[ck]:
                        mixed.append(by_c[ck].pop(0))
            ordered[k] = mixed

        # Merge Expresso confused + Archive hesitant + SBC lengthening/appeal into the hesitant pool
        hes_items = list(ordered.get("hesitant", []))
        for j, s_attrs in enumerate(sbc_hes):
            cleaned = re.sub(r"\s*(?:tone|valence|arousal)=\S+", "", s_attrs)
            cleaned = re.sub(r"\s+", " ", cleaned).strip()
            hes_items.append({"corpus": "sbc", "speaker": f"sbc_{split_tag}_{j:03d}", "compact_attrs": cleaned})
        if hes_items:
            perm = rng.permutation(len(hes_items))
            hes_items = [hes_items[int(i)] for i in perm]
        ordered["hesitant"] = hes_items

        # Sarcastic vocal pool: voice-labeled archive sarcastic + disgusted/flat/low-valence natural cues
        sarc_items = list(ordered.get("sarcastic", []))
        for extra_k in ("disgusted", "sad", "angry"):
            sarc_items.extend(ordered.get(extra_k, [])[:45])
        if sarc_items:
            perm = rng.permutation(len(sarc_items))
            sarc_items = [sarc_items[int(i)] for i in perm]
        ordered["sarcastic_vocal"] = sarc_items

        cursors: collections.Counter[str] = collections.Counter()

        def pick(key: str, user_text: str) -> tuple[str, str]:
            arr = ordered.get(key) or ordered.get("neutral") or []
            if not arr:
                return _adapt_cue_to_text(user_text, "terminal=flat length=usual rate=stable evidence=good"), f"{split_tag}_fb"
            idx = cursors[key] % len(arr)
            cursors[key] += 1
            rec = arr[idx]
            attrs = _attrs_from_record(rec, strip_non_hes_tone=(key == "hesitant"))
            raw_spk = str(rec.get("speaker") or "").strip()
            spk_id = raw_spk if raw_spk else f"{split_tag}_{rec.get('corpus') or key}"
            return _adapt_cue_to_text(user_text, attrs), spk_id

        return pick

    pick_tr = _make_pool_picker(oof_pools, sbc_tr, "tr")
    pick_te = _make_pool_picker(test_pools, sbc_te, "ev")

    ov_tr_cur = [0]
    ov_te_cur = [0]

    def pick_missing_or_overlap(is_train: bool, user_text: str, idx_hint: int) -> str:
        pool = ov_tr if is_train else ov_te
        cur = ov_tr_cur if is_train else ov_te_cur
        if idx_hint % 3 == 0:
            return _adapt_cue_to_text(user_text, "evidence=missing")
        if idx_hint % 3 == 1:
            return _adapt_cue_to_text(user_text, "evidence=noisy")
        if pool:
            attrs = pool[cur[0] % len(pool)]
            cur[0] += 1
            return _adapt_cue_to_text(user_text, attrs)
        return _adapt_cue_to_text(user_text, "evidence=overlap")

    train_p_keys = list(PHASE4_TRAIN_PROMPTS.keys())
    eval_p_keys = list(PHASE4_HELDOUT_PROMPTS.keys())

    def get_sys(is_train: bool, idx: int) -> tuple[str, str]:
        if is_train:
            pk = train_p_keys[idx % len(train_p_keys)]
            return pk, PHASE4_TRAIN_PROMPTS[pk]
        pk = eval_p_keys[idx % len(eval_p_keys)]
        return pk, PHASE4_HELDOUT_PROMPTS[pk]

    train_rows: list[PilotExample] = []
    eval_rows: list[PilotExample] = []

    def add_ex(
        is_train: bool,
        ex_id: str,
        group_id: str,
        cond: str,
        action: str,
        history: list[dict[str, str]],
        user_text: str,
        cue_suffix: str,
        speaker: str,
        target: str,
        prompt: tuple[str, str] | None = None,
    ) -> None:
        bucket = train_rows if is_train else eval_rows
        pk, sys_p = prompt or get_sys(is_train, len(bucket))
        bucket.append(
            PilotExample(
                example_id=ex_id,
                group_id=group_id,
                speaker=speaker,
                script=user_text,
                condition=cond,
                prompt_family=pk,
                system=sys_p + RANKING_GUIDANCE,
                history=history,
                user_text=user_text,
                cue_suffix=cue_suffix,
                target_reply=target,
                allowed_action=action,
            )
        )

    # 1. Existing tone_counterfactual_scenarios.json (36 train / 12 eval 4-way quads + 8 train / 4 eval sarcasm)
    sc_doc = json.loads(TONE_SCENARIOS_PATH.read_text())
    tone_sc = [s for s in sc_doc["scenarios"] if s["kind"] == "tone"]
    sarc_sc = [s for s in sc_doc["scenarios"] if s["kind"] == "sarcasm"]

    for i, sc in enumerate(tone_sc):
        is_tr = i < 36
        pk_fn = pick_tr if is_tr else pick_te
        gid = f"tc_{sc['id']}"
        hist = _history_from_context(sc["context"])
        utxt = sc["target"]
        for emo in ("neutral", "happy", "sad", "angry"):
            cue, spk = pk_fn(emo, utxt)
            add_ex(is_tr, f"{gid}_{emo}", gid, emo, EMO_TO_ACTION[emo], hist, utxt, cue, spk, sc["replies"][emo])

    for i, sc in enumerate(sarc_sc):
        is_tr = i < 8
        pk_fn = pick_tr if is_tr else pick_te
        gid = f"tcs_{sc['id']}"
        hist = _history_from_context(sc["context"])
        utxt = sc["target"]
        c_s, spk_s = pk_fn("happy", utxt)
        add_ex(is_tr, f"{gid}_sincere", gid, "happy", "reciprocate_happy", hist, utxt, c_s, spk_s, sc["replies"].get("sincere") or sc["replies"]["happy"])
        c_d, spk_d = pk_fn("sarcastic_vocal", utxt)
        add_ex(is_tr, f"{gid}_sarcastic", gid, "sarcastic", "read_sarcasm", hist, utxt, c_d, spk_d, sc["replies"]["sarcastic"])

    # 2. Existing fearful/calm, surprised/neutral, scheduling firm/hesitant
    for is_tr, rows in ((True, FEARFUL_CALM_TRAIN), (False, FEARFUL_CALM_HELDOUT)):
        pk_fn = pick_tr if is_tr else pick_te
        for sc_id, _, ctx, utxt, rep_fea, rep_cal in rows:
            hist = [{"role": "assistant", "text": ctx}]
            c_f, spk_f = pk_fn("fearful", utxt)
            add_ex(is_tr, f"{sc_id}_fearful", sc_id, "fearful", "reassure_fearful", hist, utxt, c_f, spk_f, rep_fea)
            c_n, spk_n = pk_fn("calm", utxt)
            add_ex(is_tr, f"{sc_id}_calm", sc_id, "neutral", "neutral_continue", hist, utxt, c_n, spk_n, rep_cal)

    for is_tr, rows in ((True, SURPRISED_NEUTRAL_TRAIN), (False, SURPRISED_NEUTRAL_HELDOUT)):
        pk_fn = pick_tr if is_tr else pick_te
        for sc_id, _, ctx, utxt, rep_sur, rep_neu in rows:
            hist = [{"role": "assistant", "text": ctx}]
            c_s, spk_s = pk_fn("surprised", utxt)
            add_ex(is_tr, f"{sc_id}_surprised", sc_id, "surprised", "engage_surprised", hist, utxt, c_s, spk_s, rep_sur)
            c_n, spk_n = pk_fn("neutral", utxt)
            add_ex(is_tr, f"{sc_id}_neutral", sc_id, "neutral", "neutral_continue", hist, utxt, c_n, spk_n, rep_neu)

    for is_tr, rows in ((True, TRAIN_SCENARIOS[:16]), (False, HELDOUT_SCENARIOS[:8])):
        pk_fn = pick_tr if is_tr else pick_te
        for sc in rows:
            sc_id, _, ctx, utxt, rep_firm, rep_hes = sc[0], sc[1], sc[2], sc[3], sc[4], sc[5]
            hist = [{"role": "assistant", "text": ctx}]
            c_f, spk_f = pk_fn("neutral", utxt)
            add_ex(is_tr, f"p4_{sc_id}_firm", f"p4_{sc_id}", "firm", "confirm_soft", hist, utxt, c_f, spk_f, rep_firm)
            c_h, spk_h = pk_fn("hesitant", utxt)
            add_ex(is_tr, f"p4_{sc_id}_hes", f"p4_{sc_id}", "hesitant", "clarify", hist, utxt, c_h, spk_h, rep_hes)

    # 3. Astra-authored Phase 5 expanded scenario bank (134 brand-new scenarios!)
    extra = json.loads(PHASE5_EXTRA_PATH.read_text())
    for sc in extra["hesitant_firm_pairs"]:
        is_tr = sc["split"] == "train"
        pk_fn = pick_tr if is_tr else pick_te
        hist = [{"role": "assistant", "text": sc["context"]}]
        c_f, spk_f = pk_fn("neutral", sc["user_text"])
        add_ex(is_tr, f"{sc['id']}_firm", sc["id"], "firm", "confirm_soft", hist, sc["user_text"], c_f, spk_f, sc["firm_reply"])
        c_h, spk_h = pk_fn("hesitant", sc["user_text"])
        add_ex(is_tr, f"{sc['id']}_hes", sc["id"], "hesitant", "clarify", hist, sc["user_text"], c_h, spk_h, sc["hesitant_reply"])

    for sc in extra["sarcastic_sincere_pairs"]:
        is_tr = sc["split"] == "train"
        pk_fn = pick_tr if is_tr else pick_te
        hist = [{"role": "assistant", "text": sc["context"]}]
        c_s, spk_s = pk_fn("happy", sc["user_text"])
        add_ex(is_tr, f"{sc['id']}_sincere", sc["id"], "happy", "reciprocate_happy", hist, sc["user_text"], c_s, spk_s, sc["sincere_reply"])
        c_d, spk_d = pk_fn("sarcastic_vocal", sc["user_text"])
        add_ex(is_tr, f"{sc['id']}_sarcastic", sc["id"], "sarcastic", "read_sarcasm", hist, sc["user_text"], c_d, spk_d, sc["sarcastic_reply"])

    for sc in extra["fearful_surprised_pairs"]:
        is_tr = sc["split"] == "train"
        pk_fn = pick_tr if is_tr else pick_te
        hist = [{"role": "assistant", "text": sc["context"]}]
        c_f, spk_f = pk_fn("fearful", sc["user_text"])
        add_ex(is_tr, f"{sc['id']}_fearful", sc["id"], "fearful", "reassure_fearful", hist, sc["user_text"], c_f, spk_f, sc["fearful_reply"])
        c_s, spk_s = pk_fn("surprised", sc["user_text"])
        add_ex(is_tr, f"{sc['id']}_surprised", sc["id"], "surprised", "engage_surprised", hist, sc["user_text"], c_s, spk_s, sc["surprised_reply"])

    for sc in extra["angry_sad_happy_neutral_quads"]:
        is_tr = sc["split"] == "train"
        pk_fn = pick_tr if is_tr else pick_te
        hist = [{"role": "assistant", "text": sc["context"]}]
        for emo in ("neutral", "happy", "sad", "angry"):
            c_e, spk_e = pk_fn(emo, sc["user_text"])
            add_ex(is_tr, f"{sc['id']}_{emo}", sc["id"], emo, EMO_TO_ACTION[emo], hist, sc["user_text"], c_e, spk_e, sc["replies"][emo])

    # 4. Explicit-word override, factual invariance, and missing/noisy/overlap controls
    override_distractor_emos = ("hesitant", "sad", "angry", "fearful")
    for idx_i, sc in enumerate(list(TRAIN_INVARIANTS) + list(EXTRA_TRAIN_INVARIANTS)):
        sc_id, ctx, utxt, cond, target, action = sc[0], sc[2], sc[3], sc[4], sc[-2], sc[-1]
        dist_k = override_distractor_emos[idx_i % len(override_distractor_emos)] if cond == "invariant_confirm" else "happy"
        cue, spk = pick_tr(dist_k, utxt)
        add_ex(True, f"p5_{sc_id}", f"p5_{sc_id}", cond, action, [{"role": "assistant", "text": ctx}], utxt, cue, spk, target)

    for idx_i, sc in enumerate(HELDOUT_INVARIANTS):
        sc_id, ctx, utxt, cond, target, action = sc[0], sc[2], sc[3], sc[4], sc[-2], sc[-1]
        dist_k = override_distractor_emos[idx_i % len(override_distractor_emos)] if cond == "invariant_confirm" else "happy"
        cue, spk = pick_te(dist_k, utxt)
        add_ex(False, f"p5_{sc_id}", f"p5_{sc_id}", cond, action, [{"role": "assistant", "text": ctx}], utxt, cue, spk, target)

    for idx_i, sc in enumerate(extra["invariance_controls"]):
        is_tr = sc["split"] == "train"
        pk_fn = pick_tr if is_tr else pick_te
        hist = [{"role": "assistant", "text": sc["context"]}]
        kind = sc["kind"]
        if kind == "confirm":
            cue, spk = pk_fn(override_distractor_emos[idx_i % len(override_distractor_emos)], sc["user_text"])
            add_ex(is_tr, sc["id"], sc["id"], "invariant_confirm", "confirm_soft", hist, sc["user_text"], cue, spk, sc["reply"])
        elif kind == "hold":
            cue, spk = pk_fn("happy", sc["user_text"])
            add_ex(is_tr, sc["id"], sc["id"], "invariant_hold", "hold", hist, sc["user_text"], cue, spk, sc["reply"])
        else:
            cue, spk = pk_fn(("angry", "sad", "fearful")[idx_i % 3], sc["user_text"])
            add_ex(is_tr, sc["id"], sc["id"], "factual_invariant", "neutral_direct", hist, sc["user_text"], cue, spk, sc["reply"])

    for idx_m, sc in enumerate(list(TRAIN_MISSING_AND_FACTUAL) + list(EXTRA_TRAIN_MISSING_OVERLAP)):
        sc_id, ctx, utxt, cond, target, action = sc[0], sc[2], sc[3], sc[4], sc[-2], sc[-1]
        hist = [{"role": "assistant", "text": ctx}]
        if cond == "factual_invariant":
            cue, spk = pick_tr(("angry", "sad", "fearful")[idx_m % 3], utxt)
            act = "neutral_direct"
        else:
            cue = pick_missing_or_overlap(True, utxt, idx_m)
            spk = "tr_ami_ov"
            act = action
        add_ex(True, f"p5_{sc_id}", f"p5_{sc_id}", cond, act, hist, utxt, cue, spk, target)

    for idx_m, sc in enumerate(HELDOUT_MISSING):
        sc_id, ctx, utxt, cond, target, action = sc[0], sc[2], sc[3], sc[4], sc[-2], sc[-1]
        cue = pick_missing_or_overlap(False, utxt, idx_m)
        add_ex(False, f"p5_{sc_id}", f"p5_{sc_id}", cond, action, [{"role": "assistant", "text": ctx}], utxt, cue, "ev_ami_ov", target)

    for idx_f, (sc_id, _, ctx, utxt, target) in enumerate(HELDOUT_FACTUAL_CONTROLS):
        cue, spk = pick_te(("angry", "sad", "fearful")[idx_f % 3], utxt)
        add_ex(False, f"p5_{sc_id}", f"p5_{sc_id}", "factual_invariant", "neutral_direct", [{"role": "assistant", "text": ctx}], utxt, cue, spk, target)

    for is_train, group, context, text, clarify, direct in (
        (True, "train_route", "We can take the bus or walk.", "Let's take the bus.",
         "Would you prefer to walk instead?", "Take the bus from the stop outside."),
        (False, "test_time", "We can meet at nine or ten.", "Nine works for me.",
         "Would ten work better for you?", "See you at nine."),
    ):
        bucket = train_rows if is_train else eval_rows
        prompt = get_sys(is_train, len(bucket))
        for axis, action, target in (("hesitation", "clarify", clarify), ("urgency", "neutral_direct", direct)):
            cue = _adapt_cue_to_text(text, f"terminal=flat length=usual rate=stable {axis}=high evidence=good")
            add_ex(is_train, f"{group}_{axis}", group, f"rank_{axis}", action,
                   [{"role": "assistant", "text": context}], text, cue, f"synthetic_{group}", target, prompt)

    if shuffle_train_cues:
        perm = rng.permutation(len(train_rows))
        orig_attrs = [r.cue_suffix.split('" ', 1)[1] if '" ' in r.cue_suffix else "evidence=missing" for r in train_rows]
        for i, r in enumerate(train_rows):
            r.cue_suffix = _adapt_cue_to_text(r.user_text, orig_attrs[int(perm[i])])

    validate_rows(train_rows)
    validate_rows(eval_rows)
    assert not ({r.prompt_family for r in train_rows} & {r.prompt_family for r in eval_rows}), "Prompt family overlap!"
    assert not ({r.group_id for r in train_rows} & {r.group_id for r in eval_rows}), "Scenario group overlap!"
    assert not ({r.speaker for r in train_rows} & {r.speaker for r in eval_rows}), "Speaker overlap!"
    meta = {
        "train_total": len(train_rows),
        "eval_total": len(eval_rows),
        "train_by_condition": dict(sorted(collections.Counter(r.condition for r in train_rows).items())),
        "eval_by_condition": dict(sorted(collections.Counter(r.condition for r in eval_rows).items())),
        "oof_pool_sizes": {k: len(v) for k, v in sorted(oof_pools.items())},
        "test_pool_sizes": {k: len(v) for k, v in sorted(test_pools.items())},
        "excluded_overlap_test_rows": excluded_stats.get("excluded_test_rows", 0),
        "excluded_overlap_test_speakers": excluded_stats.get("excluded_test_speakers", 0),
        "sbc_hesitant_pools": {"train": len(sbc_tr), "test": len(sbc_te)},
        "ami_overlap_pools": {"train": len(ov_tr), "test": len(ov_te)},
    }
    return train_rows, eval_rows, meta


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--v5-dir", type=Path, default=Path("out/causal_prosody_v4"))
    ap.add_argument("--verify-ranking", type=Path, nargs="?", const=DEFAULT_CAUSAL_MODEL)
    args = ap.parse_args()
    if args.verify_ranking:
        print(json.dumps(verify_ranking_clips(args.verify_ranking), indent=2))
        raise SystemExit(0)
    tr, ev, meta = build_phase5_datasets(v5_dir=args.v5_dir)
    print(json.dumps(meta, indent=2))
    tr_ok = sum(1 for r in tr if score_phase4_reply(r, r.target_reply)["action_hit"])
    ev_ok = sum(1 for r in ev if score_phase4_reply(r, r.target_reply)["action_hit"])
    print(f"Gold verifier pass: train={tr_ok}/{len(tr)} ({tr_ok/len(tr):.1%}), eval={ev_ok}/{len(ev)} ({ev_ok/len(ev):.1%})")
