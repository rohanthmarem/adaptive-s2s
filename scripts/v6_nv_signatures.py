import hashlib
import sqlite3

import numpy as np

from scripts.v6_nv_archive import publish, sha
from scripts.v6_nv_extended import CONFIG, OUTPUT, previous_shows
from scripts.v6_nv_index import DATABASE, WORK
from scripts.v6_nv_pack import signal


def previous():
    previous_shows()
    with sqlite3.connect(DATABASE.as_uri() + "?mode=ro&immutable=1", uri=True) as db:
        db.execute("pragma cache_size=-10240")
        entries = db.execute("select clip,signature from clips order by rowid")
        values = []
        for name, digest in entries:
            values.append(hashlib.sha256(signal(db, name, digest)).digest())
            if len(values) % 10000 == 0:
                print(len(values), flush=True)
    if len(values) != 85614 or sha(WORK / "index.json") != CONFIG["prior"]:
        raise ValueError("Incomplete parent audio membership")
    return np.asarray(values, dtype="V32")


if __name__ == "__main__":
    dest = OUTPUT / "previous.npy"
    publish(dest, previous())
    print(sha(dest))
