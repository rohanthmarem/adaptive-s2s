import numpy as np
import pytest

import scripts
from scripts import v6_reasoning_acts as run
from scripts import v6_reasoning_acts_inputs as inputs
from scripts import v6_reasoning_acts_replay as recount
from scripts import v6_reasoning_acts_score as grader
from scripts import v6_reasoning_acts_store as store
from scripts import v6_reasoning_acts_text as public


@pytest.fixture
def local(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    locks = root / "locks"
    locks.mkdir()
    monkeypatch.setattr(store, "PRIVATE", root)
    monkeypatch.setattr(store, "file_for", lambda stage: locks / f"acts_{stage}.json")
    monkeypatch.setattr(store, "committed", public.sha)
    monkeypatch.setattr(store, "sources", lambda: {"toy": "source"})
    return root


def test_artifacts_are_write_once_and_digest_bound(local):
    path = local / "sample.npz"
    data = {"weights": np.eye(3, dtype=np.float32)}
    binding = {"source": "test"}
    store.save(path, data, binding, {"arm": "toy"})
    got, receipt = store.load(path, binding)
    assert got.keys() == data.keys() and np.array_equal(got["weights"], data["weights"])
    assert receipt["arm"] == "toy" and receipt["sha"] == public.sha(path)
    with pytest.raises(ValueError):
        store.load(path, {"source": "other"})
    with pytest.raises(ValueError):
        store.load(path, binding, "wrong")
    with pytest.raises(FileExistsError):
        store.save(path, data, binding, {})
    with pytest.raises(ValueError):
        store.save(local / "unsafe.npz", {"bad": np.array(["words"], object)}, binding, {})
    with pytest.raises(ValueError):
        store.local(local / ".." / "elsewhere")
    alias = local / "alias"
    alias.symlink_to(path)
    with pytest.raises(ValueError):
        store.load(alias, binding)


def test_veto_and_exploratory_bindings(local, monkeypatch):
    scope = store.scope()
    assert scope["study"] == "P54C" and scope["status"] == "exploratory"
    assert scope["minimum_coverage"] == 0.8 and scope["promotion"] is False
    monkeypatch.setattr(store, "CLEAN_SHA", "x")
    with pytest.raises(ValueError):
        store.scope()


def _toy_data(start, first):
    rng = np.random.default_rng(7300 + start)
    ids = rng.integers(0, 256, size=(12, 32), dtype=np.uint8)
    bank = {
        "id": ids, "actor": np.repeat(np.arange(start, start + 2, dtype=np.int32), 6),
        "phrase": np.tile(np.repeat(np.asarray([first, first + 1], dtype=np.uint8), 3), 2),
        "views": rng.normal(size=(12, 3, 5, 192)).astype(np.float32),
        "logits": np.zeros((12, 3, 3, 8), np.float32), "prosody": np.zeros((12, 20), np.float32),
        "valid": np.ones(12, bool),
    }
    return bank, {"id": ids[::-1], "act": np.tile(np.arange(3, dtype=np.uint8), 4)[::-1]}


class Backend:
    def __init__(self):
        self.events = []
        self.calls = []
        self.parts = {"train": _toy_data(0, 1), "held": _toy_data(2, 7)}
        self.stamps = {"train": "a" * 64, "held": "a" * 64}

    def bank(self, split):
        self.events.append(("bank", split))
        return self.parts[split][0]

    def fingerprint(self, split):
        return self.stamps[split]

    def targets(self, split):
        self.events.append(("targets", split))
        return self.parts[split][1]

    def native(self, split):
        self.events.append(("native", split))
        return np.ones(12, bool)

    def fit_one(self, data, acts, pack, posterior, arm, seed):
        self.calls.append((arm, seed))
        assert (data.actor < 2).all()
        return {"weights": np.zeros(1)}, {
            "seed": seed, "arm": arm, "initial": str(seed), "schedule": str(seed),
            "identity": True, "reload": True, "seconds": 1, "actions": len(acts) * 24,
        }

    def fit_cheap(self, data, acts):
        self.calls.append("cheap")
        return {"oof.full": np.eye(3, dtype=np.float32)[acts]}, {"full": {"seconds": 1}}

    def predict_cheap(self, data, state):
        return {route: np.full((12, 3), 1 / 3, dtype=np.float32) for route in ("full", "light")}

    def predict_one(self, data, pack, posterior, state, arm, seed):
        assert (data.actor >= 2).all()
        logits = np.zeros((data.count, 24, 4), np.float32)
        logits[:, :, 2] = 1
        out = {arm: logits}
        if arm == "continuous":
            out.update({k: logits for k in ("cyclic_audio", "reversed_deltas", "opposite_gloss")})
        return out


def _register(root, stage):
    path = store.file_for(stage)
    path.write_bytes((root / path.name).read_bytes())


def test_resumption_seal_order_and_no_rejoin(local, monkeypatch):
    spec = run.protocol()
    for split, first, start in (("train", 1, 0), ("held", 7, 2)):
        spec["split"][split].update(start=start, stop=start + 2, rows=12, triplets=4, pairs=[[first, first + 1]])
    spec["evaluation"]["draws"] = 31
    for module in (run, grader, recount, inputs):
        monkeypatch.setattr(module, "protocol", lambda: spec)
    backend = Backend()
    monkeypatch.setattr(scripts, "v6_acts_audio", backend, raising=False)
    parent = {"source": store.sources()}
    pack = {"native": np.zeros((240, 4), np.float32)}
    monkeypatch.setattr(run, "_fit_parent", lambda root: (backend, pack, parent))
    assert run.fit(local, arm="continuous", seed=54011) == {"pending": 26}
    assert backend.calls == ["cheap", ("continuous", 54011)]
    assert run.fit(local)["study"] == "P54C"
    assert len(backend.calls) == len(set(backend.calls)) == 28
    assert all(split == "train" for _, split in backend.events)
    with pytest.raises(FileNotFoundError):
        run.predict(local)
    _register(local, "fit")
    backend.stamps["held"] = "b" * 64
    with pytest.raises(ValueError):
        run.predict(local)
    backend.stamps["held"] = "a" * 64
    assert run.predict(local)["blind"] is True
    with pytest.raises(FileNotFoundError):
        run.score(local)
    _register(local, "predict")
    backend.stamps["held"] = "b" * 64
    with pytest.raises(ValueError):
        run.score(local)
    assert ("targets", "held") not in backend.events and ("native", "held") not in backend.events
    backend.stamps["held"] = "a" * 64
    scored = run.score(local)
    assert scored["results"]["evidence"]["coverage_pass"]
    assert backend.events.count(("targets", "held")) == backend.events.count(("native", "held")) == 1
    _register(local, "score")
    before = backend.events.copy()
    assert run.replay(local)["checks"]["verified"]
    assert backend.events == before
    with pytest.raises(FileExistsError):
        run.score(local)
