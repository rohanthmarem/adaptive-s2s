import hashlib
import json

if __package__:
    from .v6_perception_charts import entry, panel
else:
    from v6_perception_charts import entry, panel

REPORTS = {
    "language_depth_test.json": "91b2a9746b936669c1dfa27bf3f0693853d71171d6b365adb1fb72f1c208cb23",
    "deep_consensus_test.json": "adfc7ed62410d81904a61122e555c2e1a50c2612c896c8578ec75c36f978fb77",
    "residual_projection_test.json": "9b1c9172bfa7947e27f0149872d6ee1863fd01195b548447881f5b5310f18694",
    "reply_token_b_score.json": "908047e7699f3c2de43ddc99ca1caa01e7918681c95a4301f9d3c1123e61692c",
    "grounded_step_score.json": "2513cdaa4afe16e217bef6470bc97b858b382284bb2daf91a1042f702b3b497c",
    "../policy/sina/report.json": "887bc769238c1a64f11cce7de9fe4c6dc5f67d47285af8f4212156e5ed47b858",
    "../policy/spokenwoz/score.json": "ccf541b9ee6e872af6303b72428e9440825ce2d1ce45bf96db8967de22019bc8",
    "../policy/spokenwoz_link/score.json": "c69ebc1df21df28b02363a0fc2a46c39d97b764726cfcaffadb89f9ce7910d72",
    "../policy/spokenwoz_transfer/score.json": "f024e3e56e906e68d3f85c0cbe0ff22d6ed6375d7386565953689a68480a58e7",
}

SUITES = {
    "Speaker tests": ("sina_pairs", "sina_uar", "lang_hold", "lang_random"),
    "New listener heads": ("view_loss", "view_hits", "projection_far"),
    "Reply controls": ("p83b_match", "p84_support"),
    "SpokenWOZ requests": ("native_four", "donor_four", "donor_dev"),
}


def pinned(root, name):
    content = (root / name).read_bytes()
    if hashlib.sha256(content).hexdigest() != REPORTS[name]:
        raise ValueError(f"Changed measurement {name}")
    return json.loads(content)


def voices(doc):
    names = {
        "gated": "297M · gated",
        "late": "297M · late layers",
        "wide": "178M",
        "small": "Small",
        "gated_shuffled": "Shuffled",
        "prosody": "Prosody",
        "duration": "Duration",
        "text": "Words",
    }
    pairs = []
    classes = []
    for key, title in names.items():
        by_voice = []
        recalls = []
        for split, count, actors in (("SICV", 2127, 32), ("CSIF", 416, 10)):
            part = doc["results"][split]
            data = part["pairs"]["methods"][key]["cross_style"]
            if data["supported_speakers"] != actors or data["directional"] != count:
                raise ValueError("Different matched speaker pool")
            by_voice.append(data["speaker_mean"])
            recalls.append(part["table"][key]["uar_pct"] / 100)
        pairs.append(
            entry(
                key,
                title,
                by_voice,
                "2,127 pairs across folds · 416 in the fixed split",
            )
        )
        classes.append(entry(key, title, recalls, "Sincerity above or below threshold"))
    return [
        panel(
            "sina_pairs",
            "SinA-C · Which take sounds more sincere?",
            pairs,
            ["32 speakers", "Fixed · 10 speakers"],
            reference="wide",
        ),
        panel(
            "sina_uar",
            "SinA-C · Unweighted recall",
            classes,
            ["Pooled folds", "Fixed split"],
            reference="wide",
        ),
    ]


def languages(doc):
    names = {
        "pair": "24 layers",
        "earlier": "20 layers",
        "late": "16 layers · late",
        "gated": "16 layers · gated",
        "wide": "178M",
        "teacher": "emotion2vec",
    }
    result = []
    for mode, key, title in (
        ("speaker", "lang_hold", "Unseen speakers"),
        ("clip", "lang_random", "Random clips"),
    ):
        rows = []
        for model, label in names.items():
            data = [
                doc["corpora"][language][mode]["scores"][model]["mean"]
                for language in ("emodb", "urdu")
            ]
            rows.append(
                entry(
                    model,
                    label,
                    [row[m] for m in ("UA", "WA", "WF1") for row in data],
                    "535 German and 400 Urdu clips",
                )
            )
        metrics = [
            f"{lang} · {m}"
            for m in ("UAR", "accuracy", "weighted F1")
            for lang in ("German", "Urdu")
        ]
        result.append(panel(key, title, rows, metrics, reference="wide"))
    return result


def readouts(projection, consensus):
    x = projection["single"]["scores"]
    y = consensus["single"]["scores"]
    names = {
        "late": "Late layers",
        "gated": "Gated",
        "wide": "178M",
        "discarded": "Discarded directions",
        "retained": "Retained directions",
        "full": "All directions",
        "consensus": "Listener affinity",
        "plain": "No affinity",
        "permuted": "Permuted affinity",
        "sixteen": "Matched 16 layers",
        "twenty": "Matched 20 layers",
    }
    for key in ("late.self", "gated.self", "wide.self", "small.self"):
        if x[key] != y[key]:
            raise ValueError("Listener baseline drift")
    out = []
    for name, title, metric, unit in (
        ("view_loss", "Listener loss ↓", "listener_ce", "loss"),
        ("view_hits", "Listener majority", "majority_accuracy", "percent"),
    ):
        rows = []
        for key, label in names.items():
            data = (x if key + ".self" in x else y)[key + ".self"]
            rows.append(
                entry(
                    key,
                    label,
                    [
                        data[m][metric]
                        for m in ("equal_domain", "cremad", "ravdess", "italian")
                    ],
                    "Same listener histories · single head",
                )
            )
        out.append(
            panel(
                name,
                title,
                rows,
                ["Equal weight", "CREMA-D", "RAVDESS", "Italian"],
                unit,
                "late",
            )
        )
    models = projection["transfer"]["models"]
    rows = [
        entry(
            key,
            names.get(key, "178M"),
            [row[k] for k in ("uar", "accuracy", "wf1")],
            "2,998 clips",
        )
        for key, row in models.items()
    ]
    out.append(
        panel(
            "projection_far",
            "Without Persian supervision",
            rows,
            ["UAR", "Accuracy", "Weighted F1"],
            reference="late",
        )
    )
    return out


def replies(response, grounding):
    rows = []
    for key, title in (
        ("full", "Full token"),
        ("hard", "Hard"),
        ("soft", "Soft"),
        ("p40", "Original P40"),
        ("donor", "Donor"),
        ("text", "Words"),
    ):
        data = response["audit"]["measurements"][key]["all"]
        scores = [data[k] for k in ("natural", "swapped", "post8", "teacher")]
        if any(
            row["pairs"] != 48 or row["both_rate"] != row["both"] / 48 for row in scores
        ):
            raise ValueError("Reply denominator drift")
        rows.append(
            entry(
                key,
                title,
                [row["both_rate"] for row in scores],
                f"{scores[0]['complete']} complete pairs of 48",
            )
        )
    match = panel(
        "p83b_match",
        "Which reply fits each take?",
        rows,
        ["Both matched", "Both swapped", "After token 8", "Teacher scored"],
        reference="hard",
    )
    arms = grounding["result"]["prospective"]["arms"]
    rows = []
    for key, title in (
        ("shared", "Shared"),
        ("P77_P79", "Prior system"),
        ("no_added", "No added training"),
        ("no_request", "No request"),
        ("shuffled_labels", "Shuffled targets"),
        ("forced_choice", "Forced choice"),
    ):
        a = arms[key]["availability"]
        group = a["all"]
        present = a["fact_present"]
        absent = a["fact_absent"]
        if (group["n"], present["n"], absent["n"]) != (1536, 768, 768) or group["hits"][
            "joint"
        ] != present["hits"]["joint"] + absent["hits"]["joint"]:
            raise ValueError("Grounding denominators")
        rows.append(
            entry(
                key,
                title,
                [
                    group["hits"]["joint"] / 1536,
                    present["hits"]["joint"] / 768,
                    absent["hits"]["joint"] / 768,
                    absent["hits"]["any_unsupported"] / 768,
                ],
                "1,536 histories · 768 per fact condition",
            )
        )
    return [
        match,
        panel(
            "p84_support",
            "Fact and action accuracy",
            rows,
            ["Joint", "Known fact", "Absent fact", "Unsupported when absent ↓"],
            reference="P77_P79",
        ),
    ]


def requests(old, linked, transfer):
    native = linked["result"]["quartet"]
    for k in ("all_state", "copyable"):
        source = old["result"]["quartet"][k]["arms"]["shared"]
        baseline = native[k]["arms"]["p87_shared"]
        if (
            source["strict"] != baseline["strict"]["success"]
            or source["cells"] != baseline["cells"]
        ):
            raise ValueError("Changed P87 reference")
    models = {
        "linked": "Learned",
        "no_keys": "No question keys",
        "shuffled_train": "Shuffled training",
        "wrong_links": "Wrong links",
        "p87_shared": "Earlier reader",
    }
    fixed = transfer["result"]["fixed"]["quartet"]
    dev = transfer["result"]["dev"]["quartet"]
    out = []
    for key, title, data, n, copyable in (
        ("native_four", "Original requests", native, 152, 30),
        ("donor_four", "Reworded · Fixed", fixed, 152, 30),
        ("donor_dev", "Reworded · development", dev, 54, 11),
    ):
        extra = (
            {"exact_link": "Exact link"}
            if key == "native_four"
            else {
                "cosine": "Cosine",
                "idf_cosine": "IDF cosine",
                "native": "Trained on original",
            }
        )
        rows = []
        for model, label in (models | extra).items():
            points = [
                data[subset]["arms"][model]["strict"]
                for subset in ("all_state", "copyable", "unseen")
            ]
            all_rows, eligible, unseen = points
            if (all_rows["n"], eligible["n"]) != (n, copyable) or unseen["n"] > n:
                raise ValueError("Request panel changed")
            detail = f"{all_rows['success']}/{n} overall · {eligible['success']}/{copyable} copyable · {unseen['success']}/{unseen['n']} unseen"
            rows.append(
                entry(model, label, [point["mean"] for point in points], detail)
            )
        out.append(
            panel(
                key,
                title,
                rows,
                ["All four steps", "Copyable", "Unseen histories"],
                reference="p87_shared" if key == "native_four" else "no_keys",
            )
        )
    return out


def panels(root):
    return [
        *languages(pinned(root, "language_depth_test.json")),
        *voices(pinned(root, "../policy/sina/report.json")),
        *readouts(
            pinned(root, "residual_projection_test.json"),
            pinned(root, "deep_consensus_test.json"),
        ),
        *replies(
            pinned(root, "reply_token_b_score.json"),
            pinned(root, "grounded_step_score.json"),
        ),
        *requests(
            pinned(root, "../policy/spokenwoz/score.json"),
            pinned(root, "../policy/spokenwoz_link/score.json"),
            pinned(root, "../policy/spokenwoz_transfer/score.json"),
        ),
    ]
