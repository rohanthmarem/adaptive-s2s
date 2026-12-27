from collections import Counter

from scripts import ears_protocol as ep
from scripts import ears_voice_data as data
from scripts import ears_voice_features as features
from scripts import ears_voice_fit as fit
from scripts.v6_cache import digest

OUTPUT = ep.BASE / "voice_reference.json"


def report():
    checks, arms = {}, {}
    rows, _, _ = data.unpack(data.ROOT, "expresso", data.signature("expresso"))
    for model in features.ARMS:
        p, key = fit.locations(model)
        _, arms[model] = fit.load(model)
        checks[model] = {"readout": digest(p), **key}
    return {
        "protocol": digest(data.PLAN),
        "hashes": checks,
        "actors": dict(Counter(r["speaker"] for r in rows)),
        "source": {k: digest(data.path(data.ROOT, k)) for k in data.SOURCES},
        "arms": arms,
    }


if __name__ == "__main__":
    ep.write(OUTPUT, report())
    print(OUTPUT, digest(OUTPUT))
