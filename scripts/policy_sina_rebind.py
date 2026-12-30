import argparse
import csv
import io
import json
import re
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import PurePosixPath

from scripts import policy_sina_build as initial
from scripts import policy_sina_cohort as cohort
from scripts import policy_sina_common as common
from scripts import policy_sina_match as match
from scripts import policy_sina_pack as pack
from scripts import policy_sina_pcm as pcm
from scripts import policy_sina_source as source


PLAN = common.PUBLIC / "protocol_b.json"
PIN = "e698ee88f1774d0e0451b27ee8a57c9e3c45a3208e0360342aa6d0d431dcf4a2"
STEM = re.compile(r"([0-9]{3})_(P-[0-9]{2})_([fm])_S-([1-6]|43)_(PS-[MSLF])")


class BindingError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class Entry:
    record: str
    speaker: str
    gender: str
    sentence: str
    style: str


def read(data):
    rows = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
    if tuple(next(rows, ())) != initial.HEADER:
        raise BindingError("metadata_header")
    for row in rows:
        if len(row) != len(initial.HEADER):
            raise BindingError("metadata_width")
        yield Entry(row[0], row[1], row[2], row[4], row[5])


def primary(entries, names, folds):
    waves = match.index_keys(((PurePosixPath(path).name, path) for path in names), match.stem)
    meta = match.index_keys(((item.record, item) for item in entries), match.stem)
    csif = match.index_keys(folds["csif"], match.stem)
    sicv = match.index_keys(folds["sicv"], match.stem)
    if not meta.keys() == csif.keys() == sicv.keys() or len(meta) != len(waves):
        raise BindingError("recording_or_partition_inventory")
    out = {}
    genders = {}
    ambiguous = 0
    for key, item in meta.items():
        parsed = STEM.fullmatch(key)
        if not parsed or not re.fullmatch("S-[1-6]", item.sentence):
            raise BindingError("unexpected_grammar")
        serial, speaker, gender, stem_digit, style = parsed.groups()
        if (
            item.speaker != speaker or item.style != style
            or item.gender != {"f": "female", "m": "male"}[gender]
            or genders.setdefault(speaker, gender) != gender
        ):
            raise BindingError("speaker_gender_or_style_disagreement")
        digit = item.sentence[-1]
        wave_key = key
        if digit != stem_digit:
            if (digit, stem_digit) != ("4", "3") or key in waves:
                raise BindingError("unregistered_script_disagreement")
            wave_key = f"{serial}_{speaker}_{gender}_S-{digit}{stem_digit}_{style}"
            ambiguous += 1
        if wave_key not in waves or waves[wave_key] in out:
            raise BindingError("missing_or_repeated_waveform_key")
        name = waves[wave_key]
        out[name] = cohort.Take(item.record, name, speaker, int(digit), style, csif[key], sicv[key])
    if ambiguous != 1 or len(out) != len(waves):
        raise BindingError("exception_multiplicity")
    return out


def serial_index(records):
    result = {}
    for token, value in records:
        name = PurePosixPath(token).name
        parts = (name[:-4] if name[-4:].lower() == ".wav" else name).split("_")
        serial = parts[0]
        if len(parts) != 5 or not serial.isascii() or not serial.isdigit() or len(serial) != 3 or serial in result:
            raise BindingError("nonunique_or_invalid_serial")
        result[serial] = (parts[1:], value)
    return result


def reverse(entries, names, folds):
    metadata = serial_index((item.record, item) for item in entries)
    csif = serial_index(folds["csif"])
    sicv = serial_index(folds["sicv"])
    audio = serial_index((name, name) for name in names)
    if not audio.keys() == metadata.keys() == csif.keys() == sicv.keys():
        raise BindingError("serial_set_mismatch")
    out = {}
    conflicts = 0
    for serial, (tokens, name) in audio.items():
        base, item = metadata[serial]
        if base != csif[serial][0] or base != sicv[serial][0]:
            raise BindingError("serial_partition_disagreement")
        if tokens != [item.speaker, item.gender[:1], item.sentence, item.style] or tokens != base:
            if (
                item.sentence != "S-4" or base[2] != "S-3" or tokens[2] != "S-43"
                or tokens[:2] != base[:2] or tokens[3] != base[3]
            ):
                raise BindingError("serial_token_disagreement")
            conflicts += 1
        out[name] = cohort.Take(
            item.record, name, item.speaker, int(item.sentence[2:]), item.style,
            csif[serial][1], sicv[serial][1],
        )
    if conflicts != 1:
        raise BindingError("serial_exception_multiplicity")
    return out


def dual(entries, names, folds):
    direct = primary(entries, names, folds)
    if reverse(entries, names, folds) != direct:
        raise BindingError("independent_joins_disagree")
    return sorted(direct.values(), key=lambda row: row.record)


def bind(data, waves, partitions, reference, observation):
    payloads, _ = source.members(waves, True)
    names = [item.filename for item in payloads]
    entries = tuple(read(data))
    rows = dual(entries, names, initial.union_folds(partitions))
    if len(rows) != observation["audio_metadata_csif_sicv_each"]:
        raise BindingError("archive_population")
    reference = {**reference, "styles": list(observation["style_counts"])}
    report = cohort.panel(rows, reference)
    if report["styles"] != observation["style_counts"]:
        report["issues"].append("PS_code_counts")
    if report["scripts"] != observation["sentence_id_counts"]:
        report["issues"].append("sentence_id_counts")
    direct = sum(PurePosixPath(t.member).stem == match.stem(t.record) for t in rows)
    if direct != observation["direct_wav_stem_matches"]:
        raise BindingError("direct_stem_count")
    return rows, {
        "coverage": report,
        "exact_stems": direct,
        "ambiguous_script_rows": len(rows) - direct,
        "dual_join_agreements": len(rows),
        "unique_serials_per_source": len(rows),
    }


def lineage():
    if common.committed(PLAN) != PIN:
        raise BindingError("amendment_changed")
    config = json.loads(common.checked(PLAN, PIN))
    prior, stamp = common.receipt("census_hold.json")
    expected = config["inherits_unchanged_except_as_below"]
    if (
        stamp != expected["initial_hold_sha256"]
        or expected["inspection_sha256"] != initial.INSPECTION
        or prior["inspection_sha256"] != initial.INSPECTION
        or prior["protocol_sha256"] != expected["protocol_sha256"]
        or prior["sources"] != common.sources(initial.__file__, source.__file__, match.__file__, cohort.__file__)
    ):
        raise BindingError("unverified_prior_hold")
    return config["observed_before_amendment"], {
        "study": "P75B",
        "amendment_sha256": PIN,
        "hold_sha256": stamp,
        "inspection_sha256": initial.INSPECTION,
        "sources": {**prior["sources"], **common.sources(__file__)},
    }


@contextmanager
def bound():
    observation, provenance = lineage()
    files = initial.pins()
    with (
        initial.file(source.METADATA, files[source.METADATA]) as meta,
        initial.file(source.PARTS, files[source.PARTS]) as parts,
        initial.file(source.AUDIO, files[source.AUDIO]) as audio,
        zipfile.ZipFile(parts) as partitions,
        zipfile.ZipFile(audio) as waves,
    ):
        rows, summary = bind(meta.read(), waves, partitions, source.spec()["reference_audit"], observation)
        yield waves, rows, {**provenance, "stage": "dual_join_census", **summary}


def census():
    with bound() as (_, _, report):
        if report["coverage"]["issues"]:
            common.publish("census_b_hold.json", report)
            raise BindingError("coverage_discrepancy")
        return common.publish("census_b.json", report)


def freeze():
    previous, stamp = common.receipt("census_b.json")
    with bound() as (waves, rows, report):
        if report["coverage"]["issues"] or previous != {"protocol_sha256": common.PLAN_SHA, **report}:
            raise BindingError("census_not_reproduced")
        return pack.materialize(waves, rows, {
            "study": "P75B",
            "amendment_sha256": PIN,
            "inspection_sha256": initial.INSPECTION,
            "hold_sha256": report["hold_sha256"],
            "census_sha256": stamp,
            "sources": {**report["sources"], **common.sources(pack.__file__, pcm.__file__)},
        })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("census", "freeze"))
    args = parser.parse_args()
    try:
        result = {"census": census, "freeze": freeze}[args.stage]()
        print(json.dumps({"stage": args.stage, "sha256": result}, sort_keys=True))
    except Exception as error:
        code = str(error) if isinstance(error, BindingError) else type(error).__name__
        raise SystemExit("P75B hold. " + code) from None
