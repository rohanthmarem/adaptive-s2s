import numpy as np

from adaptive_s2s import speaker_views as views


def validate_basis(basis):
    if basis.variance.shape != (192,):
        raise ValueError("Expected full training basis")
    views.project(basis, np.zeros((1, 2048), np.float32), 0)


def project(frames, basis):
    if (
        frames.ndim != 2
        or frames.shape[1] != 1024
        or frames.dtype != np.float32
        or not len(frames)
        or len(frames) % 4
        or not np.isfinite(frames).all()
    ):
        raise ValueError("Expected complete four-frame groups")
    means = frames.reshape(-1, 4, 1024).mean(1)
    values = views.standardized(means, basis.mean[:1024], basis.std[:1024])
    projected = (values - basis.center[:1024]) @ basis.axes[:1024, :64]
    return projected / np.sqrt(basis.variance[:64].mean())
