import numpy as np


def alerts(values, cut):
    probabilities = np.asarray(values)
    if (
        probabilities.ndim != 1
        or not np.isfinite(probabilities).all()
        or not np.all((probabilities >= 0) & (probabilities <= 1))
    ):
        raise ValueError("Expected one stream of cue probabilities")
    if cut is None or len(values) < 2:
        return np.empty(0, dtype=np.intp)
    if isinstance(cut, bool) or not 0 < cut <= 1:
        raise ValueError("Invalid event threshold")
    active = probabilities >= cut
    fires = active[1:] & active[:-1]
    fires[1:] &= ~active[:-2]
    return np.flatnonzero(fires) + 1
