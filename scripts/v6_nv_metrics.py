import numpy as np
from scipy.stats import rankdata


def corr(actual, pred, rank=True):
    if rank:
        actual, pred = rankdata(actual, axis=0), rankdata(pred, axis=0)
    x = actual - actual.mean(0)
    y = pred - pred.mean(0)
    num = (x * y).sum(0)
    den = np.sqrt((x * x).sum(0) * (y * y).sum(0))
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0)


def by_recording(target, prediction, groups, minimum):
    actual, pred = target.astype(float), prediction.astype(float)
    if (not np.isfinite(pred).all() or not np.isfinite(actual).all() or actual.shape != pred.shape
            or actual.shape != (len(groups), 3)):
        raise ValueError("Invalid predictions")
    rows = []
    for group in np.unique(groups):
        keep = groups == group
        if keep.sum() >= minimum and np.all(np.ptp(actual[keep], axis=0)):
            rows.append(corr(actual[keep], pred[keep]))
    if not rows:
        raise ValueError("No eligible recordings")
    return np.stack(rows)


def metrics(target, prediction, groups, minimum, rows=None):
    actual, pred = target.astype(float), prediction.astype(float)
    if rows is None:
        rows = by_recording(actual, pred, groups, minimum)
    rho = np.mean(rows, 0)
    covariance = ((actual - actual.mean(0)) * (pred - pred.mean(0))).mean(0)
    denom = actual.var(0) + pred.var(0) + (actual.mean(0) - pred.mean(0)) ** 2
    return {"score": float(rho[:2].mean()), "documents": len(rows), "by_document": rho.tolist(),
            "pooled": corr(actual, pred).tolist(), "ccc": (2 * covariance / denom.clip(min=1e-10)).tolist()}
