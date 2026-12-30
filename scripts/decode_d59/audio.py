from __future__ import annotations

import numpy as np

from scripts.reasoning_audio_repair.common import require, sha

from .metrics import verdict


RATE = 24_000
GAP = 4320
WINDOW = RATE // 200


def rms(samples):
    return float(np.sqrt(np.mean(samples.astype("d") ** 2)))


def describe(pcm, segments):
    require(isinstance(pcm, np.ndarray) and not np.ma.isMaskedArray(pcm)
            and pcm.dtype == np.dtype("<f4") and pcm.ndim == 1 and np.isfinite(pcm).all()
            and len(segments) in (4, 5), "invalid_audio")
    cursor, joins, checked = 0, [], []
    for i, part in enumerate(segments):
        if i:
            require(pcm[cursor:cursor + GAP].tobytes() == bytes(4 * GAP), "gap_pcm")
            cursor += GAP
        length = part["frames"]
        require(type(length) is int and length >= WINDOW and cursor + length <= len(pcm), "part_size")
        samples = pcm[cursor:cursor + length]
        nonzero = np.flatnonzero(samples)
        require(nonzero.size > 0 and sha(samples) == part["pcm"] and int(nonzero[0]) == part["leading_zeros"],
                "part_pcm")
        if i:
            left = pcm[cursor - GAP - WINDOW:cursor - GAP]
            right = samples[:WINDOW]
            joins.append(dict(
                before=cursor - GAP, after=cursor,
                jump_in=abs(float(left[-1])), jump_out=abs(float(right[0])),
                dry_jump=abs(float(right[0]) - float(left[-1])),
                before_rms=rms(left), after_rms=rms(right),
                exact_quiet_frames=checked[-1]["trailing_zeros"] + GAP + int(nonzero[0]),
            ))
        checked.append(dict(frames=length, pcm=part["pcm"], leading_zeros=int(nonzero[0]),
                            trailing_zeros=length - int(nonzero[-1]) - 1))
        cursor += length
    require(cursor == len(pcm), "audio_extent")
    magnitude = np.abs(pcm)
    return dict(frames=cursor, pcm_sha256=sha(pcm), parts=checked, joins=joins,
                max_jump=max(max(j["jump_in"], j["jump_out"]) for j in joins),
                peak=float(magnitude.max()), clipping=int(np.count_nonzero(magnitude >= 1.0)),
                nonzero=int(np.count_nonzero(pcm)), duration_ns=cursor * 10**9 // RATE)


def compare(stock, split, policy):
    spec = policy["audio"]
    require(spec["rate"] == RATE and spec["additional_native_pause_frames"] == GAP
            and len(stock["parts"]) == 4 and len(split["parts"]) == 5
            and split["parts"][2:] == stock["parts"][1:], "changed_suffix")
    baseline = stock["parts"][0]["frames"]
    head = sum(s["frames"] for s in split["parts"][:2]) + GAP
    change = split["frames"] - stock["frames"]
    require(head - baseline == change, "extra_pause_accounting")
    limit = max(stock["max_jump"], spec["max_boundary_jump_full_scale"])
    checks = verdict({
        "boundaries": split["max_jump"] <= limit,
        "clipping": split["clipping"] <= stock["clipping"],
        "total_length": 100 * abs(change) <= spec["max_total_duration_change_percent"] * stock["frames"],
        "head_length": 100 * abs(change) <= spec["max_head_duration_change_percent"] * baseline,
    })
    return dict(stock=stock, split=split, delta_frames=change, added_pause_frames=GAP,
                head_before=baseline, head_after=head, dry_delta_frames=change - GAP,
                delta_ns=split["duration_ns"] - stock["duration_ns"], jump_limit=limit, **checks)


def without_new_pause(releases, parts):
    require(len(releases) == len(parts) == 5 and releases == sorted(releases), "release_slots")
    available = releases[0]
    stall = 0
    for i, (release, part) in enumerate(zip(releases, parts, strict=True)):
        frames = part["frames"] + (GAP if 0 < i < 4 else 0)
        stall += max(0, release - available)
        available = max(release, available) + frames * 10**9 // RATE
    return stall
