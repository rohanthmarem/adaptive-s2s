from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import issparse

from scripts import v6_reply_token_fit as original
from scripts.v6_reply_token import DIM, STYLES, check


STEPS = ("oof_0", "oof_1", "oof_2", "oof_3", "oof_4", "refit", "prefix")
OPTIONS = {"maxiter": 1200, "maxcor": 6, "ftol": 1e-14, "gtol": 1e-7, "maxls": 40}
THRESHOLD = 0.005
SEED = 83086
STEP = 3e-5
ATOL = 1e-5
RTOL = 1e-6


def scaling(x, width, weights):
    check(width in (STYLES, DIM) and x.ndim == 2 and x.shape[1] > 0 and x.dtype == np.float64
          and weights.shape == (x.shape[0],) and weights.dtype == np.float64
          and np.isfinite(weights).all() and np.all(weights > 0), "solver_matrix")
    if issparse(x):
        check(x.format == "csr" and x.has_canonical_format, "solver_csr")
        energy = x.power(2).T @ weights
    else:
        energy = np.square(x).T @ weights
    mass = np.r_[weights.sum(), energy]
    curvature = np.ones(width)
    curvature[:STYLES] = .25
    diagonal = mass[:, None] * curvature
    diagonal[1:] += 1.0
    check(np.isfinite(diagonal).all() and np.all(diagonal > 0), "solver_scale")
    return 1.0 / np.sqrt(diagonal.ravel())


def transformed(z, x, y, weights, scale):
    loss, gradient = original.objective(z * scale, x, y, weights)
    return loss, gradient * scale


def derivative(x, y, weights, scale):
    random = np.random.Generator(np.random.PCG64(SEED))
    point = random.normal(0.0, .01, scale.size)
    width = y.shape[1]
    intercept = np.zeros_like(point)
    intercept[:width] = random.standard_normal(width)
    slopes = random.standard_normal(scale.size)
    slopes[:width] = 0
    checks = {}
    for name, objective, args in (
        ("original", original.objective, (x, y, weights)),
        ("transformed", transformed, (x, y, weights, scale)),
    ):
        _, gradient = objective(point, *args)
        for block, vector in (("intercept", intercept), ("slopes", slopes)):
            direction = vector / np.linalg.norm(vector)
            upper = objective(point + STEP * direction, *args)[0]
            lower = objective(point - STEP * direction, *args)[0]
            finite = (upper - lower) / (2.0 * STEP)
            analytic = float(gradient @ direction)
            error = abs(finite - analytic)
            check(math.isfinite(error) and error <= ATOL + RTOL * abs(analytic), "solver_derivative")
            checks[name + "_" + block] = error
    return checks


def certificate(result, scale, x, y, weights):
    coefficients = result.x * scale
    loss, gradient = original.objective(coefficients, x, y, weights)
    maximum = float(np.max(np.abs(gradient)))
    finite = math.isfinite(loss) and bool(np.isfinite(coefficients).all()) and math.isfinite(maximum)
    return coefficients.reshape(-1, y.shape[1]), {
        "nit": int(result.nit), "status": int(result.status), "optimizer_success": bool(result.success),
        "loss": float(loss) if math.isfinite(loss) else None,
        "max_abs_gradient": maximum if math.isfinite(maximum) else None,
        "finite": finite, "accepted": finite and maximum <= THRESHOLD,
    }


class Solver:
    def __init__(self):
        self.reports = []

    def optimize(self, x, y, weights):
        index = len(self.reports)
        check(index < len(STEPS), "solver_order")
        stage = STEPS[index]
        report = {"stage": stage, "nit": None, "status": None, "loss": None,
                  "max_abs_gradient": None, "accepted": False}
        self.reports.append(report)
        width = DIM if stage == "prefix" else STYLES
        check(x.shape[0] == len(weights) and y.shape == (x.shape[0], width)
              and issparse(x) == (stage == "prefix") and y.dtype == np.float64
              and np.isfinite(y).all(), "objective_inputs")
        scale = scaling(x, width, weights)
        report["derivative_errors"] = derivative(x, y, weights, scale)
        result = minimize(transformed, np.zeros_like(scale), args=(x, y, weights, scale),
                          method="L-BFGS-B", jac=True, options=dict(OPTIONS))
        parameters, audit = certificate(result, scale, x, y, weights)
        report.update(audit)
        check(report["accepted"], "stationarity")
        return parameters, dict(report)

    def verify(self):
        check(tuple(d["stage"] for d in self.reports) == STEPS
              and all(d["accepted"] for d in self.reports), "solver_incomplete")
