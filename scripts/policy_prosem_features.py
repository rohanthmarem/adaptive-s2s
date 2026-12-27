import numpy as np

VIEWS = {
    "selected": ("length", "envelope", "onset", "ending", "global_pitch", "accents", "quality"),
    "duration": ("length",),
    "no_pitch": ("length", "envelope"),
    "initial": ("onset",),
    "final": ("ending",),
    "pitch": ("onset", "ending", "global_pitch"),
}
LOCAL = 25


def clock_curve(values, when, bins):
    centers = (np.arange(3 * bins) + .5) / (3 * bins)
    return np.interp(centers, when, values).reshape(bins, 3).mean(1)


def profile(values, when, bins):
    contour = clock_curve(values, when, bins)
    steps = np.diff(contour)
    span = max(float(np.ptp(contour)), 1e-5)
    lo, mid, hi = np.percentile(values, [10, 50, 90])
    summary = [
        lo, mid, hi, hi - lo, values.mean(), values.std(), steps.min(), steps.max(), np.abs(steps).mean(),
        np.mean(steps > 0.), contour.argmax() / (bins - 1), contour.argmin() / (bins - 1),
        contour[-1] - contour[0], contour[-1] - contour.min(), contour[-1] - contour.max(),
        contour[:bins // 3].mean() - contour[-(bins // 3):].mean(),
        np.mean(contour * np.linspace(-1., 1., bins)), (contour[-1] - contour.min()) / span,
    ]
    return np.r_[contour, steps, summary]


def relative_pitch(f0, indices):
    values = f0.astype(np.float64, copy=True)
    if len(values) > 2:
        left, center, right = values[:-2], values[1:-1], values[2:]
        middle = (left + right) / 2
        isolated = (
            (indices[2:] - indices[:-2] <= 6) & (np.abs(right - left) <= 3)
            & (np.abs(center - middle) > 8)
        )
        values[1:-1] = np.where(isolated, middle, center)
    return np.clip(values - np.median(values), -14., 14.)


def pitch_profile(f0, indices, *, edge=None):
    n = len(indices)
    if n:
        voiced = relative_pitch(f0[indices], indices)
        t = indices - indices[0]
    else:
        voiced, t = np.zeros(1), np.zeros(1)
    age = np.linspace(0., 1., len(t))
    pitch_range = max(3., float(np.ptp(np.percentile(voiced, [10, 90]))))
    if edge is None:
        position = t / max(1, t[-1])
        return np.r_[
            profile(voiced, position, 16), clock_curve(voiced / pitch_range, age, 16),
            n > 0, n / (t[-1] + 1), np.max(np.diff(t), initial=0) / (t[-1] + 1),
        ]
    position = (t - t[-1]) / (LOCAL - 1) + 1. if edge == "final" else t / (LOCAL - 1)
    anchor = voiced[::-1] if edge == "final" else voiced
    clock = np.arange(LOCAL) / (LOCAL - 1)
    trajectory = np.interp(clock, position, voiced)
    local = trajectory[::-1] if edge == "final" else trajectory
    return np.r_[
        profile(voiced, position, 10), clock_curve(voiced / pitch_range, age, 8),
        np.median(anchor[:3]) - np.median(anchor[-3:]), local[0] - local[[2, 4, 6, 9, 14, 19, 24]],
        local[:5].mean() - local[5:10].mean(), local[:5].mean() - local[10:20].mean(),
        local[:9].max() - local[:9].min(), n / LOCAL, t[-1] / LOCAL,
    ]


def centers(energy):
    smoothed = np.convolve(np.pad(energy, 1, mode="edge"), [.25, .5, .25], mode="valid")
    padded = np.pad(smoothed, 1, constant_values=-np.inf)
    high = np.flatnonzero(
        (smoothed >= padded[:-2]) & (smoothed > padded[2:]) & (smoothed >= np.percentile(smoothed, 85) - 1.25)
    )
    selected = []
    for p in sorted(high, key=lambda i: -smoothed[i]):
        if all(abs(p - q) >= 4 for q in selected):
            selected.append(int(p))
    return np.array(sorted(selected) or [int(smoothed.argmax())], dtype=int)


def rhythm(energy, active):
    threshold = np.percentile(energy, 90) - 1.5
    mask = (energy >= threshold) & (active > 0)
    points = np.flatnonzero(mask)
    if not len(points):
        points = np.array([energy.argmax()])
    start, end = points[0], points[-1] + 1
    x = energy[start:end] - np.median(energy[points])
    nuclei = centers(x)
    gap = np.diff(points)
    where = np.linspace(0., 1., len(x))
    envelope = np.r_[
        profile(x, where, 12), clock_curve(mask[start:end].astype(float), where, 8),
        np.log1p(len(x)), len(points) / len(x), np.max(gap, initial=0) / len(x),
        np.sum(gap >= 4), len(nuclei), len(nuclei) / len(x), (nuclei[-1] - nuclei[0]) / len(x),
        np.diff(nuclei).std() / len(x) if len(nuclei) > 1 else 0.,
        (len(x) - 1 - nuclei[-1]) / len(x),
    ]
    return envelope, nuclei + start


def accent_peaks(f0, voiced, nuclei):
    if len(voiced):
        shape = relative_pitch(f0[voiced], voiced)
        points = np.interp(nuclei, voiced, shape)
    else:
        points = np.zeros(len(nuclei))
    head, end = points[np.minimum(np.arange(5), len(points) - 1)], points[-1 - np.minimum(np.arange(4), len(points) - 1)]
    return np.r_[
        head, end, np.diff(head), np.diff(end),
        head[:2].max() - head[2:4].min(), head[:3].max() - end[0],
        head[:2].mean() - end[:2].mean(), head[:3].max() - points.mean(),
        points.argmax() / max(1, len(points) - 1), points.std(),
    ]


def describe(frames):
    if frames.ndim != 2 or frames.shape[1] != 42 or not len(frames):
        raise ValueError("Expected nonempty 20 ms frames")
    x = np.asarray(frames[:, 32:41], dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite measurements")
    f0 = 9 * x[:, 1]
    voiced = np.flatnonzero(x[:, 4] > 0.)
    early = voiced[voiced < voiced[0] + LOCAL] if len(voiced) else voiced
    late = voiced[voiced > voiced[-1] - LOCAL] if len(voiced) else voiced
    energy, nuclei = rhythm(x[:, 0], x[:, 8])
    quality = x[voiced][:, [5, 6]] if len(voiced) else np.zeros((1, 2))
    quality -= np.median(quality, axis=0)
    phase = np.linspace(0., 1., len(quality))
    return {
        "length": np.log(np.array([len(x) * .02])),
        "envelope": energy,
        "onset": pitch_profile(f0, early, edge="initial"),
        "ending": pitch_profile(f0, late, edge="final"),
        "global_pitch": pitch_profile(f0, voiced),
        "accents": accent_peaks(f0, voiced, nuclei),
        "quality": np.r_[clock_curve(quality[:, 0], phase, 8), clock_curve(quality[:, 1], phase, 8), quality.std(0)],
    }
