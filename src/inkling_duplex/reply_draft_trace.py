from collections import Counter, defaultdict
from random import Random


ARMS = {"base": 160, "ce": 160, "dpo": 160, "no_cue": 80, "no_preference": 80}
BUDGETS = (2, 4, 8, 16)
CAP = 192
VOCAB = 248320
EOS, PAD = 248046, 248044
SHUFFLE_SEED = 296341


def _rows(matrix, count, width):
    if not isinstance(matrix, (list, tuple)) or len(matrix) != count:
        raise ValueError("Incomplete P41 panel")
    rows = []
    for row in matrix:
        if (
            not isinstance(row, (list, tuple)) or len(row) != width
            or any(type(t) is not int or not -1 <= t < VOCAB for t in row)
        ):
            raise ValueError("Expected fixed-width integer ID rows")
        end = row.index(-1) if -1 in row else width
        ids = tuple(row[:end])
        if not ids or any(t != -1 for t in row[end:]) or any(t in (EOS, PAD) for t in ids[:-1]):
            raise ValueError("Empty row, internal padding or premature stop")
        if width == 64:
            if end < 2 or ids[-1] != EOS or any(t >= PAD for t in ids[:-1]):
                raise ValueError("Expected a chosen training reply ending in assistant EOS")
        elif ids[-1] not in (EOS, PAD) and end != CAP:
            raise ValueError("Truncated native greedy output")
        rows.append(ids)
    return rows


def _mode(counts):
    return min(counts, key=lambda t: (-counts[t], t))


class _Suffix:
    initial = (-2,)

    def __init__(self, train):
        votes = defaultdict(Counter)
        for row in train:
            prefix = self.initial
            for token in row:
                for start in range(len(prefix)):
                    votes[prefix[start:]][token] += 1
                prefix += (token,)
        self._next = {suffix: _mode(counts) for suffix, counts in votes.items()}

    def observe(self, state, token):
        state += (token,)
        while state and state not in self._next:
            state = state[1:]
        return state

    def propose(self, state, limit):
        start = len(state)
        while state and len(state) - start < limit:
            token = self._next[state]
            if token == EOS:
                break
            state += (token,)
        return state[start:]


def _shuffle(train):
    rng = Random(SHUFFLE_SEED)
    rows = [list(row) for row in train]
    for column in range(max(map(len, rows)) - 1):
        active = [row for row in rows if column < len(row) - 1]
        tokens = [row[column] for row in active]
        rng.shuffle(tokens)
        for row, token in zip(active, tokens, strict=True):
            row[column] = token
    return list(map(tuple, rows))


class _Position:
    initial = 0

    def __init__(self, train):
        self._modes = tuple(
            _mode(Counter(row[i] for row in train if i < len(row)))
            for i in range(max(map(len, train)))
        )

    def observe(self, state, token):
        return state + 1

    def propose(self, state, limit):
        block = self._modes[state:state + limit]
        return block[:block.index(EOS)] if EOS in block else block


def _positions(histogram):
    return sum(n * count for n, count in enumerate(histogram))


def _score(bank, answers, budget):
    prefixes = [0] * (budget + 1)
    first = prefixes.copy()
    proposals = prefixes.copy()
    rewinds = prefixes.copy()
    singles = bonuses = corrections = replay = 0
    for row in answers:
        state = bank.observe(bank.initial, row[0])
        cursor = 1
        while cursor < len(row):
            block = bank.propose(state, min(budget, CAP - cursor - 1))
            match = 0
            while match < len(block) and block[match] == row[cursor + match]:
                match += 1
            stop = cursor + match + 1
            if not block:
                singles += 1
            else:
                proposals[len(block)] += 1
                prefixes[match] += 1
                if cursor == 1:
                    first[match] += 1
                if match == len(block):
                    bonuses += 1
                else:
                    corrections += 1
                    if stop < len(row):
                        rewinds[len(block) - match] += 1
                        replay += 1 + match
            for token in row[cursor:stop]:
                state = bank.observe(state, token)
            cursor = stop
    native = sum(map(len, answers))
    proposed, accepted = _positions(proposals), _positions(prefixes)
    calls = len(answers) + singles + bonuses + corrections
    if calls + accepted != native:
        raise ValueError("Inconsistent native output accounting")
    return {
        "prefills": len(answers), "native_calls": native, "target_calls": calls,
        "single_decodes": singles, "bonuses": bonuses, "corrections": corrections,
        "proposed": proposed, "accepted": accepted, "extra_head_rows": proposed - accepted,
        "proposal_lengths": proposals, "accepted_prefixes": prefixes, "after_prefill_prefixes": first,
        "live_rewinds": sum(rewinds), "live_rewind_depths": rewinds,
        "rewind_positions": _positions(rewinds), "snapshot_replay_positions": replay,
    }


def simulate(train_chosen, generated):
    if not isinstance(generated, dict) or generated.keys() != ARMS.keys():
        raise ValueError("Expected only the five sealed P41 generation arms")
    train = _rows(train_chosen, 640, 64)
    arms = {key: _rows(generated[key], count, CAP) for key, count in ARMS.items()}
    banks = {"train": _Suffix(train), "shuffled": _Suffix(_shuffle(train)), "position": _Position(train)}
    return {
        arm: {name: {k: _score(bank, rows, k) for k in BUDGETS} for name, bank in banks.items()}
        for arm, rows in arms.items()
    }
