import json
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.fixture
def report(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_progress

    return v6_progress


def test_paper_and_local_results_remain_separate(report):
    data = report.panels()
    clips, people = data[:2]
    assert clips["rows"][0]["values"] == [0.8243, 0.8286, 0.8239]
    assert people["rows"][0]["id"] == "emotion2vec_base"
    assert all(row["id"] != "published" for row in people["rows"])
    assert all(row["intervals"][0] is not None for row in people["rows"])
    assert all("gain67" not in row["id"] for row in clips["rows"])
    assert len({p["id"] for p in data}) == len(data)
    for panel in data:
        assert len({r["id"] for r in panel["rows"]}) == len(panel["rows"])
        for row in panel["rows"]:
            assert len(row["values"]) == len(panel["metrics"]) == len(row["intervals"])
    encoded = json.dumps(data, allow_nan=False)
    assert "/Users/" not in encoded


def test_dashboard_refuses_conflicting_scores(report):
    rows = {}
    report.merge(rows, "v5", (0.6, 0.7))
    report.merge(rows, "v5", (0.6, 0.7))
    with pytest.raises(ValueError, match="v5"):
        report.merge(rows, "v5", (0.7, 0.7))


def test_dashboard_rejects_out_of_range_measurements(report):
    with pytest.raises(ValueError):
        report.row("wrong", [0.6, float("nan")])
    with pytest.raises(ValueError):
        report.row("wrong", [90])


def test_dashboard_output_is_standalone(report, tmp_path):
    page = tmp_path / "summary.html"
    report.build(page)
    text = page.read_text()
    assert "82.43" in text or "0.8243" in text
    assert "<script src=" not in text and "%%REPORT%%" not in text and "%%CAPTIONS%%" not in text


@pytest.mark.skipif(not shutil.which("node"), reason="The standalone explorer uses JavaScript")
def test_explorer_search_navigation_and_selectable_rows(report, tmp_path):
    page = tmp_path / "summary.html"
    report.build(page)
    check = Path(__file__).with_name("v6_progress_ui.mjs")
    subprocess.run(["node", check, page], timeout=20, check=True)


def test_local_panel_distinguishes_fresh_context_from_pooling(report):
    panels = {p["id"]: p for p in report.panels()}
    rows = {r["id"]: r for r in panels["recency"]["rows"]}
    models = report.read("recency_117")["models"]
    for name, model in models.items():
        for method in ("periodic_32", "trailing_32", "independent_reset"):
            ref = model["cremad"]["after_change"]["models"][method]
            assert rows[name + "." + method]["values"][0] == ref["accuracy"]
            assert rows[name + "." + method]["intervals"][0] == ref["ci95"]


def test_code_panel_separates_supervised_and_general_codes(report):
    panel = next(p for p in report.panels() if p["id"] == "discrete")
    rows = {r["id"]: r for r in panel["rows"]}
    for name, model in report.read("discrete_67")["models"].items():
        for mode, values in model["scores"].items():
            row = rows[name + "." + mode]
            assert row["values"][0] == values["filled_pause"]["average_precision"]
            assert row["values"][1] == values["word_end"]["average_precision"]
    for panel in report.panels():
        assert panel["caption"] and len(panel["caption"]) < 200


def test_repeated_results_require_same_encoders_and_splits(report):
    original = report.read("paper_comparison")
    repeats = {}
    for mode in ["clip", "speaker"]:
        source = original[mode]
        entries = {}
        for key in ("emotion2vec_base", "unit117_pretrained"):
            result = source["models"][key]
            entries[key] = {"fingerprint": result["fingerprint"], "all": result, "additional": result,
                            "by_fold_seed": {str(20261226+i): result for i in range(5)}}
        repeats[mode] = {"head": source["head"], "clip_hash": source["data"],
                         "models": entries, "clips": 1440, "actors": 24}
    result = report.repeat_section(original, repeats)
    assert len(result["rows"]) == 2
    assert result["rows"][1]["values"][:2] == [
        original[m]["models"]["unit117_pretrained"]["WA"] for m in ("clip", "speaker")
    ]
    assert result["rows"][1]["paired"][1] == original["speaker"]["models"]["unit117_pretrained"]["delta_reference_ci95"]
    repeats["speaker"]["models"]["unit117_pretrained"]["fingerprint"] = "changed"
    with pytest.raises(ValueError):
        report.repeat_section(original, repeats)


def test_word_tone_and_paired_decoder_charts_use_their_original_measurements(report):
    panels = {p["id"]: p for p in report.panels()}
    lookup = {k: {r["id"]: r for r in panel["rows"]} for k, panel in panels.items()}
    assert lookup["word"]["unit117_both"]["values"][0] == pytest.approx(0.8352, abs=0.0001)
    assert lookup["ablation"]["plain117_mean"]["values"][0] == pytest.approx(0.14985, abs=0.0001)
    assert lookup["tone"]["unit117_both"]["values"][0] == pytest.approx(0.889, abs=0.0001)
    q2 = "q2-residency/optimized"
    assert panels["decoder"]["unit"] == "seconds"
    assert lookup["decoder"][q2]["values"][0] == pytest.approx(0.671, abs=0.001)
    assert lookup["decoder"][q2]["values"][4] == pytest.approx(1.36, abs=0.001)
    assert lookup["actions"][q2]["values"] == pytest.approx([64/110, 58/110])
    assert all(k.endswith("↓") for k in panels["decoder"]["metrics"])


def test_delayed_word_probe_and_decoder_comparisons_are_separate(report):
    table = {p["id"]: {r["id"]: r for r in p["rows"]} for p in report.panels()}
    decoder = report.read("decode117")
    assert table["portable"]["continuous"]["values"][-1] is None
    assert table["portable"]["mean_1_distilled"]["values"][2] == decoder["models"]["mean_1_distilled"]["cremad"]["listener_majority"]["accuracy"]
    assert table["window"]["mean_8_tone"]["values"][1] == pytest.approx(0.0854, abs=0.001)
    assert table["later"]["mean_8_tone"]["values"][1] == pytest.approx(0.108, abs=0.001)


def test_word_panel_uses_both_orders_and_held_out_prompt_scores(report):
    focus = report.read("focus")
    chart = report.focus_section(focus)
    by_id = {r["id"]: r["values"] for r in chart["rows"]}
    assert by_id["v5"][0] == focus["systems"]["v5"]["aligned"]["all"]["balanced"]
    assert by_id["alpha157"][1:3] == pytest.approx([397 / 415, 390 / 445])
    focus["systems"]["v5"]["aligned"]["all"]["covered"] -= 1
    with pytest.raises(ValueError, match="target"):
        report.focus_section(focus)


def test_long_note_panel_preserves_trials_units_and_missing_labels(report):
    data = report.read("long_dev157")
    hold, performance = report.long_sections(data)
    cells = {r["id"]: r["values"] for r in hold["rows"]}
    times = {r["id"]: r["values"] for r in performance["rows"]}
    assert cells["stride32"][0] == pytest.approx(.8059, abs=.0001)
    assert cells["turn"][1] == pytest.approx(.5737, abs=.0001)
    assert len(cells["turn"]) == 4
    reference = [m["modes"]["stride32"] for m in data["meetings"]]
    assert times["stride32"][0] == pytest.approx(sum(m["compute_ms"] - m["readout_ms"] for m in reference) / 5000)
    assert performance["unit"] == "seconds"
    data["meetings"][1]["team"] = data["meetings"][0]["team"]
    with pytest.raises(ValueError):
        report.long_sections(data)


def test_tabs_partition_the_experiments(report):
    groups = {panel["id"]: panel["group"] for panel in report.panels()}
    assert groups["focus"] == "Words"
    assert groups["speaker"] == "Encoder"
    assert groups["event"] == "Conversation"
    assert groups["tone"] == "Tokens"
    assert groups["decoder"] == "Reply"
    assert all(groups[k] for k in groups)


def test_bounded_event_replay_tolerates_only_tiny_numerical_drift(report, monkeypatch, tmp_path):
    import json

    base = report.read("events_67")
    monkeypatch.setattr(report, "ROOT", tmp_path)
    (tmp_path / "events_67.json").write_text(json.dumps(base))
    copy = tmp_path / "events_repeat.json"
    seen = report.event_section()
    base["models"]["v5_2"]["laugh"]["average_precision"] += 1e-7
    copy.write_text(json.dumps(base))
    assert seen == report.event_section()
    base["models"]["v5_2"]["laugh"]["average_precision"] += 1e-5
    copy.write_text(json.dumps(base))
    with pytest.raises(ValueError, match="event scores"):
        report.event_section()
    base["encoders"]["v5"] = "different"
    copy.write_text(json.dumps(base))
    with pytest.raises(ValueError, match="v5"):
        report.event_section()


def test_listener_charts_keep_signed_intervals_and_separate_human_controls(report):
    original = report.read("pragsim")
    views = {r["id"]: r for r in report.listener_sections(original)}
    assert views["prag"]["unit"] == "correlation"
    values = {row["id"]: row for row in views["prag"]["rows"]}
    assert values["medium232"]["values"][0] == original["sessions"]["EN2"]["cosine"]["all"]["models"]["medium232"]["pearson"]
    assert values["medium232"]["paired"][0][0] < 0
    human = {row["id"]: row for row in views["prag_human"]["rows"]}
    assert human["medium232"]["values"][0] > .5
    assert human["medium232"]["paired"][0][0] > 0
    original["sessions"]["EN2"]["cosine"]["human"]["n"] -= 1
    with pytest.raises(ValueError):
        report.listener_sections(original)


def test_time_comparisons_reject_inconsistent_transcripts(report):
    recorded = report.read("alignment_transfer")
    speed, timing = report.timing_sections(recorded)
    assert speed["unit"] == "ms"
    assert timing["rows"][0]["values"][0] == pytest.approx(151 / 218)
    recorded["stress"]["student"]["word_edits"] += 1
    with pytest.raises(ValueError):
        report.timing_sections(recorded)


def test_packet_comparison_discards_mixed_label_sets(report):
    source = report.read("packet_dev157")
    assert len(report.packet_section(source)["rows"]) == 2
    source["meetings"][0]["byte_only"]["word_end"]["positives"] -= 1
    with pytest.raises(ValueError):
        report.packet_section(source)


def test_continuation_and_listener_controls_are_distinct_and_matched(report):
    views = {panel["id"]: panel for panel in report.panels()}

    def rows(name):
        return {r["id"]: r for r in views[name]["rows"]}

    assert rows("epd")["contrast"]["values"] == pytest.approx([493 / 550, 366 / 550, 512 / 550])
    assert rows("epd_both")["contrast"]["values"] == pytest.approx([210 / 275, 90 / 275, 237 / 275])
    assert rows("epd")["neutral"]["values"] == [.5] * 3
    assert rows("epd_both")["neutral"]["values"] == [0.] * 3
    assert rows("epd_delta")["words"]["intervals"][0][0] > .18
    assert rows("prag_adjust")["medium232"]["values"][0] == pytest.approx(.153, abs=.001)
    assert rows("prag_adjust")["medium232"]["paired"][0][0] < 0
    assert rows("prag_swap")["medium232"]["values"][0] == pytest.approx(.024, abs=.001)
    assert rows("prag_swap")["medium232"]["values"][1] == rows("prag_adjust")["medium232"]["values"][0]


def test_adjustment_panel_rejects_unknown_cohort_sizes(report):
    controls = report.read("pragsim_controls")
    controls["sessions"]["EN2"]["human"]["n"] -= 1
    with pytest.raises(ValueError):
        report.control_sections(controls)


def test_matched_repeats_show_delta_with_the_right_baseline(report):
    child = "rel157_pretrained"
    parent = "natural157_pretrained"
    report_data = {}
    for mode in ("clip", "speaker"):
        point = {"WA": .70}
        effect = {"delta_reference_wa": .02, "delta_reference_ci95": [-.01, .03]}
        report_data[mode] = {
            "models": {child: {"all": point, "additional": point},
                       parent: {key: {"WA": .68} for key in ["all", "additional"]}},
            "matched": {child: {"reference": parent, "all": effect, "additional": effect}},
        }
    panel = report.scale_section(report_data)
    assert panel["unit"] == "pp"
    assert panel["rows"][0]["values"] == [.02] * 4
    assert panel["rows"][0]["intervals"] == [[-.01, .03]] * 4
    report_data["speaker"]["matched"][child]["reference"] = child
    with pytest.raises(ValueError):
        report.scale_section(report_data)


def test_conversational_pairs_keep_binary_success_separate_from_ranking(report):
    data = report.read("map_bridge_dev")
    panels = {p["id"]: p for p in report.map_sections(data)}
    reading = {name: next(r for r in p["rows"] if r["id"] == "alpha157") for name, p in panels.items()}
    assert reading["map"]["values"][0] == pytest.approx(81 / 98)
    assert reading["map_both"]["values"][0] == pytest.approx(35 / 98)
    data["results"]["target"]["arms"]["alpha157"]["primary"]["pairs"] -= 1
    with pytest.raises(ValueError):
        report.map_sections(data)


def test_audio_bridge_matches_first_token_separately_from_ranking(report):
    data = report.read("qwen_dev")
    sections = {p["id"]: p for p in report.qwen_sections(data)}
    audio = {name: next(r for r in p["rows"] if r["id"] == "audio") for name, p in sections.items()}
    assert audio["qwen"]["values"][0] == pytest.approx(77 / 98)
    assert audio["consume"]["values"][0] == pytest.approx(31 / 98)
    assert audio["qwen_app"]["values"][0] == pytest.approx(412 / 484)
    assert audio["consume"]["paired"][0] == data["audio_minus_control"]["text_without_audio"]["speaker"]["greedy_both"]["ci95"]
    data["arms"]["untrained_projector"]["primary"]["pairs"] -= 1
    with pytest.raises(ValueError):
        report.qwen_sections(data)


def test_capacity_requires_equal_finetuning_budget_and_verified_delta(report):
    cell = {"reference": .67, "candidate": .69, "delta": .02, "paired95": [-.02, .05]}
    base = {"split": "validation", "seeds": [17,29,43], "listener_weight": .6,
                "arms": {"partial232": {}, "scale_partial232": {}},
                "scores": {k:cell for k in ("cremad","ravdess","mean")}}
    view = report.capacity_section([base])
    assert view["unit"] == "pp"
    assert view["rows"][0]["values"] == [.02]*3
    base["scores"]["mean"] = dict(cell, delta=.12)
    with pytest.raises(ValueError):
        report.capacity_section([base])


def test_map_test_panels_require_same_locked_pairs_and_epoch(report):
    bridge = report.read("map_bridge_dev")
    answers = report.read("qwen_dev")
    with pytest.raises(ValueError):
        report.held_map_sections(bridge, answers)
    bridge.update(part="test", sealed=report.read("qwen_lock")["temporal"])
    answers.update(part="test", trials={})
    panels = report.held_map_sections(bridge, answers)
    assert tuple(p["id"] for p in panels) == report.SUITES["Map Task · test"]
    assert all(p["id"].endswith("_test") for p in panels)
    original = answers["epoch"]
    answers["epoch"] -= 1
    with pytest.raises(ValueError):
        report.held_map_sections(bridge, answers)
    answers["epoch"] = original
    for arm in answers["arms"].values():
        arm["duration"]["pairs"] -= 1
    with pytest.raises(ValueError):
        report.held_map_sections(bridge, answers)


def test_confidence_chart_shows_unmarked_transfer_cost(report):
    source = report.read("confidence")
    data = {r["id"]: r for r in report.confidence_section(source)["rows"]}
    assert data["gap"]["values"][:2] == [24 / 69, 1 / 129]
    assert data["max"]["values"][:2] == [36 / 69, 20 / 129]
    source["unseen_text"]["evidence"]["cut"] = 0
    with pytest.raises(ValueError):
        report.confidence_section(source)


def test_distillation_requires_the_trained_for_longer_control(report):
    import v6_paper_pairs as study

    candidate, continued, original = "guided232_pretrained", "resume232_pretrained", "unit232_pretrained"
    contrasts = study.contrasts(report.read("scale_followup"), report.read("distill_protocol"))
    assert contrasts[candidate] == (candidate, continued)
    assert contrasts[continued] == (continued, original)
    assert contrasts["guided_vs_initial"] == (candidate, original)
    subset = {candidate: .81, continued: .8, original: .79}
    rows = {}
    for key, (new, old) in contrasts.items():
        if new in subset:
            cell = {"delta_reference_wa": subset[new] - subset[old], "delta_reference_ci95": [-.02, .04]}
            rows[key] = {"reference": old, "all": cell, "additional": cell}
    scores = {"models": {k: {"all": {"WA": v}, "additional": {"WA": v}} for k, v in subset.items()},
              "matched": rows}
    packed = {"clip": scores, "speaker": scores}
    data = {r["id"]: r for r in report.scale_section(packed)["rows"]}
    assert data[candidate]["values"][0] == pytest.approx(.01)
    assert data["guided_vs_initial"]["values"][0] == pytest.approx(.02)
    del rows[candidate]
    with pytest.raises(ValueError):
        report.scale_section(packed)


def test_pruning_tracks_routes_and_never_scores_emotions_from_cosine(report):
    result = report.read("pruning")
    panel = report.prune_section(result)
    assert panel["unit"] == "cosine"
    assert panel["metrics"] == ["Combined", "State", "80 ms change"]
    assert len(panel["rows"]) == 3
    result["audit"]["greedy"]["score"] -= .1
    with pytest.raises(ValueError, match="pruning"):
        report.prune_section(result)


def test_emphasis_uses_reader_not_word_intervals(report):
    result = report.read("libri")
    panel, picks, alerts = report.listener_emphasis(result)
    main = next(r for r in panel["rows"] if r["id"] == "unit232")
    record = result["results"]["unit232"]
    assert main["values"][0] == record["paired_v5"]["mean"]
    assert main["values"][1] == record["held"]["pearson"]
    assert main["paired"][0] == record["paired_v5"]["delta95"]
    assert len(picks["rows"]) == len(panel["rows"])
    assert alerts["rows"][0]["values"][0] == result["cues"]["decisions"]["gap"]["rate"]
    record["paired_v5"]["readers"] -= 1
    with pytest.raises(ValueError, match="reader"):
        report.listener_emphasis(result)


def test_dialogue_report_keeps_greedy_coverage_and_errors_separate(report):
    data = report.read("dialogue_dev")
    pairs, rates = report.dialogue_sections(data)
    arm = data["primary"]
    result = data["arms"][arm]
    strict = result["strict"]["primary"]
    row = next(r for r in pairs["rows"] if r["id"] == arm)
    assert row["values"] == [strict["both_right"] / 98, strict["rank"], strict["both_covered"] / 98]
    alarms = next(r for r in rates["rows"] if r["id"] == arm)
    assert alarms["values"][2] == result["all"]["instruction_to_request"]
    assert len(pairs["rows"]) == len(rates["rows"]) == 8
    strict["both_covered"] = -1
    with pytest.raises(ValueError, match="abstentions"):
        report.dialogue_sections(data)


def test_turn_fusion_rows_check_the_fixed_denominators(report):
    study = report.read("turn_fusion_dev")
    decisions, scope = report.turn_sections(study)
    assert decisions["id"] == "turn_actions"
    assert scope["id"] == "turn_scope"
    primary = next(r for r in scope["rows"] if r["id"] == "speech")
    assert primary["values"][2] == 25 / 484
    study["arms"]["speech"]["pairs"]["primary"]["n"] = 97
    with pytest.raises(ValueError, match="pairs"):
        report.turn_sections(study)


def test_tts_detector_does_not_drop_unmapped_or_tied_pairs(report):
    study = report.read("../synthesis/focus_native")
    data = report.synthesis_section(study)
    native = next(row for row in data["rows"] if row["id"] == "native")
    assert native["values"][0] == 37 / 48
    assert native["values"][2] == 25 / 48
    study["results"]["native"]["v6"]["counts"]["missing"] = 0
    with pytest.raises(ValueError, match="counts"):
        report.synthesis_section(study)


def test_listener_transfer_uses_the_same_13_conversations_and_keeps_zero_coverage(report):
    heard = report.read("listener_focus")
    held = report.read("listener_conversation")
    train, fixed, transfer = report.trained_emphasis(heard, held)
    assert train["rows"][1]["values"][2] == 0.
    assert fixed["rows"][1]["values"][0] == 78 / 86
    expert = next(r for r in transfer["rows"] if r["id"] == "listeners")
    assert expert["values"][0] == held["transfer"]["models"]["listeners"]["macro"]
    held["transfer"]["n"] -= 1
    with pytest.raises(ValueError, match="conversation"):
        report.trained_emphasis(heard, held)


def test_recording_disjoint_coraa_panels_pair_only_the_right_sources(report):
    source = report.read("coraa")
    raw, delta = report.coraa_sections(source)
    primary = next(r for r in raw["rows"] if r["id"] == "unit232")
    shift = next(r for r in delta["rows"] if r["id"] == "unit232")
    assert primary["values"][0] == source["primary"]["mean"]["unit232"]
    assert shift["intervals"][0] == source["primary"]["vs_v5"]["unit232"]["ci95"]
    source["matched"]["groups"] += 1
    with pytest.raises(ValueError):
        report.coraa_sections(source)


def test_timing_baseline_and_nested_held_readers_have_distinct_denominators(report):
    cuts = report.read("listener_calibration")
    prompts = report.read("listener_transfer")
    calibrated, paired = report.calibration_sections(cuts, prompts)
    assert calibrated["rows"][0]["values"][:2] == [99 / 3626, 89 / 99]
    entry = next(r for r in paired["rows"] if r["id"] == "listeners")
    assert entry["values"] == [prompts["transfer"]["models"]["listeners"]["delta"]]
    prompts["transfer"]["groups"] -= 1
    with pytest.raises(ValueError):
        report.calibration_sections(cuts, prompts)


def test_french_emphasis_primary_includes_only_spontaneous_interactions(report):
    source = report.read("rhapsodie")
    panel = report.french_prominence(source)
    primary = source["results"]["spontaneous_dialogue"]["metrics"]["strong"]
    assert panel["rows"][0]["values"][0] == primary["vs_timing"]["listeners"]["ap"]
    primary["recordings"] -= 1
    with pytest.raises(ValueError):
        report.french_prominence(source)


def test_compact_development_shows_paired_seed_estimates(report):
    data = report.read("capacity_distill")
    packet = report.compact_section({"distill": data})
    assert [round(r["values"][0], 4) for r in packet["rows"]] == [0.0062, 0.0048]
    data["comparisons"]["primary"]["scores"]["mean"]["candidate"] = 0.7
    with pytest.raises(ValueError):
        report.compact_section({"distill": data})


def test_yap_aggregate_cannot_be_combined_with_unequal_calls(report):
    data = report.read("yap_scale")
    absolute, pairs = report.yap_sections(data)
    rows = {row["id"]: row for row in absolute["rows"]}
    assert rows["scale232"]["values"][0] == pytest.approx(0.76007, abs=0.00001)
    assert pairs["unit"] == "pp"
    data["models"]["scale232"]["turn"]["vs_v5"]["teams"] -= 1
    with pytest.raises(ValueError):
        report.yap_sections(data)


def test_keep_same_phrase_budget_and_held_width_across_readouts(report):
    data = report.read("note_peaks")
    packet = report.alert_section(data)
    assert packet["rows"][0]["values"] == pytest.approx([4 / 7, 16 / 20])
    data["results"]["expanded"]["phrase"]["calls"] = 21
    with pytest.raises(ValueError):
        report.alert_section(data)
    judged = report.read("listener_synthesis")
    native = report.rejudge_section(judged)
    assert native["rows"][0]["values"][0] == pytest.approx(37 / 48)
    judged["results"]["timing"]["level"]["strict_rate"]["n"] = 42
    with pytest.raises(ValueError):
        report.rejudge_section(judged)


def test_french_h_displays_lexical_controls_separately(report):
    data=report.read("disfluency")
    primary, same=report.french_events(data)
    assert primary['id']=="french_h" and same['id']=="french_pairs"
    candidate=next(r for r in primary["rows"] if r["id"]=="unit232")
    assert candidate["values"][0]==pytest.approx(.51461,abs=1e-5)
    assert primary["rows"][0]["values"][0] < candidate["values"][0]
    data["primary"]["matched"]["arms"]["unit232"]["score"]=.8
    with pytest.raises(ValueError):
        report.french_events(data)


def test_pitch_secondary_stays_distinct_from_the_original_measurement(report):
    data=json.loads((report.ROOT.parent/"synthesis"/"focus_waveform.json").read_bytes())
    panel=report.secondary_pitch(data)
    assert panel["id"]=="pitchcheck"
    assert panel["rows"][0]["values"] == pytest.approx([45/48,43/48])
    data["results"]["level"]["both"]["n"]=47
    with pytest.raises(ValueError):
        report.secondary_pitch(data)


def test_held_actors_and_listener_choices_have_separate_heads(report):
    raw=report.read("affect_test")
    test,gains,listeners=report.held_affect(raw)
    assert test["rows"][0]["values"][0]==raw["mean"]["accuracy"][raw["primary"]]
    assert listeners["rows"][0]["values"][0]==raw["perceived"]["accuracy"][raw["primary"]+"_balanced"]
    assert gains["unit"]=="pp"
    for r in gains["rows"]:
        assert r["values"][0]==raw["mean"]["comparisons"][r["id"]]["delta"]
        assert r["intervals"][0]==raw["mean"]["comparisons"][r["id"]]["ci95"]
    raw["listener_controls"]["v5_calibrated"]["accuracy"]=0.0
    with pytest.raises(ValueError):
        report.held_affect(raw)


def test_independent_voice_scores_retain_the_original_error(report):
    raw=report.read("vocal_affect")
    full, transfer=report.vocal_affect(raw)
    assert len(full["rows"])==12
    assert len(transfer["rows"])==6
    assert transfer["rows"][0]["values"][0]==raw["local"][raw["primary"]]["accuracy"]
    modified=raw["published"]["hume_prosody"]
    assert modified["scored"]==279
    modified["scored"]=280
    with pytest.raises(ValueError):
        report.vocal_affect(raw)


def test_french_word_probe_requires_identical_recordings_and_aligned_changes(report):
    data = report.read("word_disfluency")
    chart = report.french_word_probe(data)
    assert chart["baseline"]=="text_timing"
    assert chart["rows"][-1]["values"]==pytest.approx([.7448, .543],abs=.001)
    data["controls"]["all"]["text_timing_plus_guided_medium232"]["text_timing"]["delta"] += .1
    with pytest.raises(ValueError):
        report.french_word_probe(data)


def test_context_panel_is_paired_and_keeps_development_separate_from_replay(report):
    dev, replay = report.read("context_development"), report.read("context_replay")
    panel = report.tone_memory(dev, replay)
    assert panel["baseline"] == "000"
    assert len(panel["rows"]) == 8
    assert {row["id"] for row in panel["rows"]} == {f"{v:03b}" for v in range(8)}
    with pytest.raises(ValueError):
        report.tone_memory(replay, dev)
    replay["heads"]["live"]["accuracy"]["010"]["mean"] += .04
    with pytest.raises(ValueError):
        report.tone_memory(dev,replay)


def test_zed_pairs_and_all_error_components_must_match_the_first_readout(report):
    first, audit = report.read("zed_result"), report.read("zed_audit")
    primary, local, lag = report.shift_sections(first, audit)
    assert primary["rows"][0]["values"][0] == first["arms"]["guided_medium232"]["EDER"]
    assert lag["rows"][0]["values"][0] == pytest.approx(local["rows"][0]["values"][0] - local["rows"][1]["values"][0])
    local_arm = audit["lags"]["0"]["by_arm"]["v5_local"]
    local_arm["miss"] += 0.01
    with pytest.raises(ValueError):
        report.shift_sections(first, audit)


def test_nv_scores_use_the_frozen_model_and_the_unseen_subset(report):
    data = report.read("nv_hold")
    full, new = report.natural_voice_sections(data)
    assert full['unit'] == new['unit'] == 'spearman'
    assert full["rows"][0]["values"][0] == data["all"]["arms"]["partial12"]["score"]
    assert new["rows"][0]["values"][0] == data["unseen_utterances"]["arms"]["partial12"]["score"]
    data["unseen_utterances"]["arms"]["partial9"]["documents"] -= 1
    with pytest.raises(ValueError):
        report.natural_voice_sections(data)


def test_live_labels_are_not_limited_to_the_four_annotated_classes(report):
    data = report.read("zed_int8")
    panel = report.packaged_shift(data)
    assert panel["rows"][0]["values"] == [data["open"]["recent"]["mean"], data["closed"]["arms"]["recent"]["EDER"], data["open"]["recent"]["outside"]]
    data["vs_previous"]["recent"]["ticks"] -= 1
    with pytest.raises(ValueError):
        report.packaged_shift(data)


def test_attribute_panel_promotes_only_a_matched_development_winner(report):
    source = report.read("paths_dev")
    panel = report.path_panel(source, "all")
    assert panel["unit"] == "spearman"
    assert panel["baseline"] == "partial12"
    assert panel["rows"][0]["id"] == source["selected"]
    assert panel["rows"][0]["values"][0] == max(
        x["score"] for x in source["all"]["arms"].values()
    )
    source["selected"] = "partial12" if source["selected"] != "partial12" else "fork"
    with pytest.raises(ValueError):
        report.path_panel(source, "all")

def test_interview_panels_keep_words_and_misaligned_controls_visible(report):
    data=report.read("slue_eval")
    panels=report.interview_sections(data)
    voice,fused,hard,negative=panels
    assert [p["baseline"] for p in panels]==["v5","words","words","words"]
    assert len({p["id"] for p in panels})==4
    assert fused["rows"][0]["values"][0]<fused["rows"][1]["values"][0]
    assert any(row["id"]=="misaligned_plus_words" for row in hard["rows"])
    assert any(row["id"]=="v5" for row in voice["rows"])
    assert negative["rows"][0]["values"][0]==pytest.approx(.8543,abs=.0001)
    data["results"]["all"]["speakers"]-=1
    with pytest.raises(ValueError):
        report.interview_sections(data)


def test_podcast_paper_panels_filter_v5_and_keep_first_arm(report):
    data = report.read("nv_paper_eval")
    clip, speakers = report.podcast_paper(data)
    assert clip["baseline"] == speakers["baseline"] == "frozen12"
    for panel in clip, speakers:
        assert not any(r["id"] == "v5" for r in panel["rows"])
        assert panel["rows"][0]["id"] == "joint"
    assert clip["rows"][0]["values"][0] == pytest.approx(0.84347, abs=1e-5)
    assert speakers["rows"][0]["values"][0] == pytest.approx(0.69583, abs=1e-5)
    assert ["published"] == [r["id"] for r in clip["rows"] if r["id"] == "published"]
    assert not any(r["id"] == "published" for r in speakers["rows"])
    data["speaker"]["models"]["joint"]["WA"] += 0.001
    with pytest.raises(ValueError):
        report.podcast_paper(data)


def test_risk_forecast_and_warning_value_keep_separate_units(report):
    data = report.read("turn_warning_results")
    risk, actions = report.phone_forecast(data)
    assert risk["unit"] == "brier" and actions["unit"] == "utility"
    assert risk["rows"][0]["values"][0] == pytest.approx(.10192137, abs=1e-8)
    assert actions["rows"][0]["values"][0] == pytest.approx(.04606268, abs=1e-8)
    assert risk["rows"][-1]["values"][1] is None
    data["results"]["expanding"]["panels"]["all"]["arms"]["joint"]["call_brier"] = 0
    with pytest.raises(ValueError):
        report.phone_forecast(data)


def test_cue_probes_keep_common_spans_and_average_precision_separate(report):
    doc = report.read("conversation_test")
    macro, sbc, ami = report.span_sections(doc)
    assert macro["metrics"] == ["Mean AP", "Mean AUC"]
    assert macro["rows"][0]["values"][0] == doc["macro"]["gamma232_units_linear"]["ap"]
    assert sbc["rows"][0]["values"][0] == doc["cues"]["laugh"]["methods"]["gamma232_units_linear"]["ap"]
    assert ami["rows"][0]["values"][0] == doc["cues"]["uncertain"]["methods"]["gamma232_units_linear"]["ap"]
    doc["macro"]["gamma232_units_both"]["ap"] += 0.01
    with pytest.raises(ValueError):
        report.span_sections(doc)


def test_transfer_panels_retain_episode_weights_and_measurement_populations(report):
    args = [report.read(k) for k in ("fillers", "ivie", "involvement", "spanish")]
    pairs, ivie, amusement, spanish = report.speech_transfer(*args)
    assert pairs["id"] == "filler_pairs"
    winner = next(r for r in pairs["rows"] if r["id"] == "chosen")
    assert winner["values"][0] == args[0]["by_context"]["primary"]["chosen"]["all"]["macro"]
    assert winner["intervals"][0] == args[0]["by_context"]["primary"]["chosen"]["all"]["ci95"]
    assert ivie["metrics"][0] == "Prominence" and ivie["baseline"] == "v5"
    assert len(amusement["metrics"]) == 3 and spanish["unit"] == "spearman"
    args[2]["individual_headsets"]["all_speakers"]["scored"] -= 1
    with pytest.raises(ValueError, match="population"):
        report.speech_transfer(*args)


def test_stream_panels_keep_frozen_clocks_and_exclude_shifted_transfer(report):
    data = [report.read(key) for key in ("continuous_events_test","continuous_delivery_test","continuous_graph")]
    call, gate, sbc, bounds = report.continuous_sections(*data)
    assert call["rows"][0]["id"] == "gamma_int8"
    base = data[0]["test"]["small_temporal"]
    assert call["rows"][1]["values"] == [base["macro"],base["events"]["filled_pause"]["ap"],base["events"]["laugh"]["ap"]]
    assert gate["rows"][1]["values"][:2] == pytest.approx([1303/1357,1303/4832])
    assert sbc["rows"][1]["values"][1:] == data[0]["sbc"]["small_temporal"]["delivered"]["ap"][::-1]
    assert bounds["rows"][1]["values"][1] == base["events"]["filled_pause"]["delivered"]["2"]["f1"]
    assert len(gate["rows"]) == 5
    data[2]["transfer"]["delivered"]["examples"] -= 1
    with pytest.raises(ValueError, match="population"):
        report.continuous_sections(*data)


def test_note_resources_use_verified_pairs_and_original_units(report):
    study = json.loads((report.ROOT.parent / "decode/note/results.json").read_text())
    memory, elapsed = report.note_resources(study)
    assert memory["unit"] == "mib" and elapsed["unit"] == "seconds"
    assert memory["rows"][0]["values"] == pytest.approx([2223.84375, 1438], abs=1)
    assert memory["rows"][1]["values"] == pytest.approx([1055.515625, 954], abs=1)
    assert elapsed["rows"][0]["values"] == pytest.approx([60.46677, 29.310095])
    assert elapsed["rows"][1]["values"] == pytest.approx([60.308345, 29.19909])
    study["launches"][0]["files"]["s2n"] = "changed"
    with pytest.raises(ValueError):
        report.note_resources(study)

def test_delivery_word_ap_and_highlight_denominators(report):
    panel = report.read("note_delivery")
    left, right, hits = report.word_delivery(report.read("ivie_gamma232"), panel)
    assert [p["id"] for p in (left, right, hits)] == ["word_compare", "word_packet", "word_highlight"]
    assert left["rows"][0]["values"][0] == pytest.approx(.72266045)
    assert left["rows"][0]["paired"][0][0] < 0
    assert right["rows"][0]["values"] == pytest.approx([.535645, .69840], abs=.00001)
    assert hits["rows"][0]["values"] == pytest.approx([11/12, 18/26])
    assert hits["rows"][1]["values"] == hits["rows"][0]["values"]
    assert hits["rows"][2]["values"] == pytest.approx([11/12, 19/26])
    panel["clocks"]["cached_ctc"]["profiles"]["expanded"]["n"] -= 1
    with pytest.raises(ValueError):
        report.word_delivery(report.read("ivie_gamma232"), panel)


def test_isolated_memory_uses_simultaneous_rss_without_claiming_latency_win(report):
    data = report.read("../decode/note/process_results")
    view = report.isolated_memory(data)
    assert view["unit"] == "mib"
    assert view["rows"][0]["values"][0] == pytest.approx(2205.9375)
    assert view["rows"][1]["values"][0] == pytest.approx(767.203125)
    data["launches"][1]["files"] = {}
    with pytest.raises(ValueError):
        report.isolated_memory(data)


def test_transfer_panels_keep_vote_and_actor_denominators_separate(report):
    result = report.read("release_parent_test")
    section = report.release_transfer(result)
    assert section["id"] == "release_transfer"
    assert len(section["rows"]) == 4
    assert section["rows"][1]["values"][0] > section["rows"][0]["values"][0]
    result["models"]["guided_medium232"]["metrics"]["listener"]["n"] = 1776
    with pytest.raises(ValueError):
        report.release_transfer(result)


def test_require_same_real_audio_for_every_endpoint_policy(report):
    names = ("smart", "fixed608", "confirm", "adaptive", "adaptive-fast")
    rows = [{"id": str(i), "clean": i < 6, "valid": True, "early": False,
             "barge": int(i == 6), "endpoints": 1 + int(i >= 6)} for i in range(10)]
    modes = {name: {"files": list(rows), "stats": {"clean": 6, "valid": 10, "early": 0}} for name in names}
    panel = report.live_pause({"modes": modes})
    assert panel["rows"][0]["values"] == [0.6, 1.0, 0.4, 0.1, 0.0]
    modes["confirm"]["files"][2] = dict(rows[4])
    with pytest.raises(ValueError):
        report.live_pause({"modes": modes})


def test_fragment_summary_checks_exact_prompt_count_and_separates_final(report):
    item = {"empty": 8, "leaks": 2, "count": 26, "final": {"empty": 5, "leaks": 1, "count": 13}}
    data = {"aggregate": {k: dict(item) for k in ("control","omit","join")}}
    assert report.fragment_panel(data)["rows"][0]["values"] == [8/26,5/13,2/26,1/13]
    data["aggregate"]["join"]["count"] -= 1
    with pytest.raises(ValueError):
        report.fragment_panel(data)


def test_runtime_chart_requires_identical_packets_and_labels(report):
    import copy
    score = {"n": 1776,"speakers": 23,"mean": .75,"lo":.68,"hi":.78}
    item = {
        "absolute": {"actor_raw":{"acted":score}, "acted":score, "listener":dict(score,n=991,speakers=18)},
        "rows":"clips", "bytes":11002000,
        "drift": {"listener": {"argmax_agreement":.99}},
        "runtime":{"ticks":59874,"files":1776,"misses_80ms":0,"tick_ms":{"p50":.8,"p95":1.3,"p99":1.59},"readout_ms":{"p50":.5}},
    }
    data={"models":{k:copy.deepcopy(item) for k in ("guided_medium232","scale232","joint")}}
    speed,accuracy=report.runtime_panels(data)
    assert speed["unit"] == "ms"
    assert speed["rows"][0]["values"] == [.8,1.3,1.59,.5]
    assert accuracy["rows"][0]["values"] == [.75,.75,.75,.99]
    data["models"]["scale232"]["runtime"]["ticks"] -= 1
    with pytest.raises(ValueError):
        report.runtime_panels(data)


def test_prefix_panel_checks_empty_reply_denominators(report):
    data = json.loads((report.ROOT / "revision_cache.json").read_bytes())
    plot = report.prefix_panel(data)
    assert plot["unit"] == "ms"
    assert [round(r["values"][0]) for r in plot["rows"]] == [1814, 1164]
    data["metrics"]["arms"]["cold"]["empty"] -= 1
    with pytest.raises(ValueError):
        report.prefix_panel(data)


def test_identity_chart_separates_majority_and_id_lookup(report):
    data = json.loads((report.ROOT / "multilingual_ids.json").read_bytes())
    plot = report.identity_panel(data)
    assert plot["rows"][0]["values"][1] == pytest.approx(.9525)
    assert plot["rows"][0]["values"][2] == pytest.approx(.028)
    data["urdu"]["speaker"][0]["shared"] = 1
    with pytest.raises(ValueError):
        report.identity_panel(data)

def test_spoken_qa_hits_are_partitioned_and_distinct_from_review(report):
    qa = report.ROOT.parent / "policy" / "spoken" / "test.json"
    result = report.json.loads(qa.read_bytes())
    first, split, review = report.spoken_qa_panels(result)
    assert [r["values"][0] for r in first["rows"]] == [24 / 108, 45 / 108, 47 / 108]
    assert split["rows"][-1]["values"] == [44 / 68, 3 / 40]
    assert review["rows"][0]["values"][1] == 41 / 108
    result["strata"]["asr"]["edited"]["guarded"]["first_hit"] += 1
    with pytest.raises(ValueError):
        report.spoken_qa_panels(result)


def test_style_chart_separates_ties_from_mismatched_styles(report):
    data = json.loads(Path("experiments/ears/voice_reference.json").read_bytes())
    seven, comparisons = report.style_panels(data)
    assert len(seven["rows"]) == len(comparisons["rows"]) == 6
    assert next(r for r in seven["rows"] if r["id"] == "small")["values"] == [
        771 / 1113
    ]
    assert next(r for r in comparisons["rows"] if r["id"] == "v5")["values"] == [
        808 / 1908,
        2685 / 3816,
    ]
    data["arms"]["small"]["expressions"]["repeat_style"]["n"] -= 1
    with pytest.raises(ValueError, match="support"):
        report.style_panels(data)


def test_language_chart_does_not_mix_cross_language_and_grouped_runs(report):
    spec = report.read("multilingual_plan")
    primary = {k: 0.52 for k in report.PAPER_METRICS}
    arms = [
        "duration_rms",
        "causal42",
        "v5",
        "guided_medium232",
        "joint",
        "emotion2vec_base",
    ]
    corpora = {}
    for name in ("emodb", "urdu"):
        result = {}
        for mode in ("speaker", "clip", "transfer"):
            cross = mode == "transfer"
            target = ("urdu" if name == "emodb" else "emodb") if cross else name
            archive = spec["archives"][target]
            metrics = primary | {
                "WA": {
                    "clip": 0.78,
                    "speaker": 0.65,
                    "transfer": 0.48 if name == "emodb" else 0.45,
                }[mode]
            }
            record = {
                "repeats": [
                    {"seed": seed, **metrics} for seed in spec["folds"]["seeds"]
                ],
                "clips": sum(archive["per_class"][:4]) if cross else archive["n"],
                "speakers": archive["speakers"],
                ("ensemble" if cross else "overall"): metrics,
            }
            result[mode] = {"models": {a: dict(record) for a in arms}}
        corpora[name] = result
    panels = {p["id"]: p for p in report.language_panels(corpora, spec)}
    assert panels["language_de"]["rows"][0]["values"] == [0.65, 0.78]
    assert panels["language_ur_paper"]["rows"][0]["values"] == pytest.approx(
        [0.815, 0.8187, 0.816]
    )
    assert panels["language_transfer"]["rows"][0]["values"] == [0.48, 0.45]
    corpora["urdu"]["clip"]["models"]["v5"]["repeats"] = []
    with pytest.raises(ValueError, match="support"):
        report.language_panels(corpora, spec)

def test_paced_asr_plots_preserve_scheduled_and_lexical_clocks(report):
    data = json.loads((report.ROOT.parent / "decode/live_asr/gamma/recovery/confirmation.json").read_bytes())
    charts = {x["id"]: x for x in report.asr_panels(data, "ami")}
    times = charts["ami_asr_time"]
    assert times["unit"] == "ms"
    assert times["rows"][-1]["values"] == pytest.approx([201.426,362.412,361.426,522.412], abs=.001)
    assert charts["ami_asr_accuracy"]["rows"][1]["values"] == pytest.approx([400/1612,315/1612,1/88,438/514])
    assert charts["ami_asr_brief"]["rows"][-1]["values"] == pytest.approx([11/32,13/20])
    assert charts["ami_asr_cost"]["rows"][-1]["values"] == pytest.approx([578.903,135.463], abs=.001)
    data["systems"]["gamma_text"]["main"]["ms"]["ready"]["median"]+=.01
    with pytest.raises(ValueError):
        report.asr_panels(data, "ami")



def test_ears_keeps_failed_targets_and_checks_paired_counts(report):
    base=Path("experiments/ears")
    data=json.loads((base/"delivery_results.json").read_bytes())
    plan=json.loads((base/"plan.json").read_bytes())
    panels={v["id"]: v for v in report.delivery_panels(data,plan)}
    assert panels["ears_all"]["rows"][0]["values"] == [802/1200]
    assert panels["ears_delta"]["rows"][0]["values"] == pytest.approx([115/1200])
    assert panels["ears_tasks"]["rows"][0]["values"][1] == 122/200
    data["all"]["primary_minus"]["baseline"]["lost"]-=1
    with pytest.raises(ValueError,match="ledger"):
        report.delivery_panels(data,plan)


def test_multilingual_checks_pooled_seeds_and_group_coverage(report):
    plan=report.read("multilingual_plan")
    doc=report.read("multilingual_parents")["corpora"]
    values={v["id"]:v for v in report.language_panels(doc,plan)}
    assert set(values)=={"language_de","language_ur","language_de_paper","language_ur_paper","language_transfer"}
    assert len(values["language_de"]["rows"])==6
    scores=doc["emodb"]["speaker"]["models"]["v5"]
    scores["speakers"]-=1
    with pytest.raises(ValueError,match="support"):
        report.language_panels(doc,plan)

def test_speech_eq_ordinary_success_is_different_from_arousal_balance(report):
    root = report.ROOT.parent / "speech_eq"
    results, plan, audit = (json.loads((root / (k + ".json")).read_bytes()) for k in ("results", "plan", "sensitivity"))
    panel = {x["id"]: x for x in report.eq_panels(results, plan, audit)}
    score = {r["id"]: r["values"] for r in panel["seq_primary"]["rows"]}
    assert score["joint"][0] == 1212 / 2265
    assert score["v5"][0] == 999 / 2265
    assert panel["seq_ablate"]["rows"][0]["values"][0] == 1627 / 2265
    assert panel["seq_direction"]["rows"][0]["values"] == [1., 0., .5]
    assert panel["seq_deltas"]["rows"][0]["intervals"][0] == results["trajectory"]["interval95"]
    results["scores"]["joint"]["situated"]["seed_hits"][0] += 1
    with pytest.raises(ValueError):
        report.eq_panels(results, plan, audit)


def test_overlap_panel_keeps_the_unrestricted_row_and_separate_cuts(report):
    docs = [json.loads((report.ROOT.parent / "ears" / (k + ".json")).read_bytes())
            for k in ("crema_overlap", "crema_recheck")]
    panel = report.overlap_panel(*docs)
    assert panel["rows"][0]["values"] == [802 / 1200, 687 / 1200]
    assert panel["rows"][-1]["values"] == [558 / 800, 469 / 800]
    docs[1]["without_detected"]["arms"]["baseline"]["correct"] -= 1
    with pytest.raises(ValueError):
        report.overlap_panel(*docs)


def test_map_development_keeps_brief_turns_off_the_timing_axis(report):
    panels = {item["id"]: item for item in report.panels()}
    assert panels["map_asr_brief"]["rows"][-1]["values"] == pytest.approx([32/71,24/48])
    assert panels["map_asr_accuracy"]["rows"][-1]["values"] == pytest.approx([308/1773,1281/1773,1/12,606/720])
    assert panels["map_asr_time"]["rows"][-1]["values"] == pytest.approx([217.095,352.97,377.095,512.97], abs=.01)
    assert panels["map_asr_cost"]["rows"][-1]["values"] == pytest.approx([478.774,111.763], abs=.001)


def test_named_listener_charts_preserve_denominators_and_losses(report):
    data = report.read("rav_ratings_initial_test")
    charts = {item["id"]: item for item in report.ratings_panels(data)}
    def lookup(name):
        return {r["id"]:r["values"] for r in charts[name]["rows"]}
    assert lookup("rav_heard_top")["guided_medium232.fixed"][:3] == pytest.approx([178/208,1769/3000,12/23])
    assert lookup("rav_heard_loss")["guided_medium232.legacy"][0] == pytest.approx(1.4957, abs=.0001)
    assert charts["rav_heard_loss"]["unit"] == "loss"
    assert charts["rav_heard_control"]["unit"] == "loss"
    assert all("oracle" not in key for key in lookup("rav_heard_top"))
    data["ratings"]["validity"]["strict_majority"]-=1
    with pytest.raises(ValueError):
        report.ratings_panels(data)


def test_italian_transfer_displays_paper_values_separately(report):
    data = report.read("italian_initial")
    plan = report.read("italian_plan")
    charts = {item["id"]:item for item in report.italian_panels(data,plan)}
    assert [r["values"][0] for r in charts["ita_paper"]["rows"]] == [.825, .746, .749]
    assert charts["ita_zero"]["rows"][1]["values"][0] == pytest.approx(503/1334)
    assert charts["ita_labels"]["rows"][-1]["values"][6] == 0
    assert charts["ita_loss"]["rows"][-1]["values"][0] == pytest.approx(1.9459101490553132)
    data["population"]["test"]["arms"]["joint"]["plurality_confusion"][0][0]+=1
    with pytest.raises(ValueError):
        report.italian_panels(data,plan)

def test_instruction_choices_count_asr_failures_and_separate_ranking(report):
    data = json.loads((report.ROOT.parent / "policy/iud/score.json").read_bytes())
    both, order = report.instruction_panels(data)
    assert both["baseline"] == order["baseline"] == "hand"
    assert both["rows"][0]["values"] == [95 / 120, 82 / 120]
    assert both["rows"][1]["values"] == [93 / 120, 80 / 120]
    assert order["rows"][0]["values"] == [112 / 120, 97 / 120]
    assert order["rows"][-1]["values"] == [60 / 120, 52 / 120]
    data["held"]["blind"]["conditions"]["recognized"]["arms"]["guided_hand"][3] = 80
    with pytest.raises(ValueError):
        report.instruction_panels(data)
