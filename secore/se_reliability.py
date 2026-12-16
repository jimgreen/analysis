"""Opt-in local GLS, offset estimation and sensitivity to pseudo observations."""
from dataclasses import dataclass, replace
from typing import Optional

import numpy as np
from scipy.linalg import solve_triangular
from scipy.sparse import csr_matrix, hstack, vstack

from .se_uncertainty import StateUncertainty, _estimate_weights, _linearized_uncertainty


@dataclass(frozen=True)
class LocalFit:
    status: str
    x: Optional[np.ndarray]
    offsets: Optional[np.ndarray]
    uncertainty: StateUncertainty
    residual_norm: float


@dataclass(frozen=True)
class MeasurementReview:
    fit: LocalFit
    without_pseudo: LocalFit
    data_only: LocalFit
    prior_count: int
    pseudo_count: int
    pseudo_shift: np.ndarray
    pseudo_variance_reduction: np.ndarray
    prior_variance_reduction: np.ndarray

    @property
    def data_rank(self):
        """Rank without any pseudo rows or priors, including unknown offsets."""
        return self.data_only.uncertainty.rank


def _correlation_blocks(items, count):
    blocks = []
    seen = np.zeros(count, dtype=bool)
    for rows, correlation in items:
        ids = np.asarray(rows)
        c = np.asarray(correlation, dtype=float)
        if (ids.ndim != 1 or ids.dtype.kind not in "iu" or not ids.size
                or np.any(ids < 0) or np.any(ids >= count) or np.unique(ids).size != ids.size
                or seen[ids].any()):
            raise ValueError("Correlation blocks must have disjoint, valid row indices")
        if (c.shape != (ids.size, ids.size) or not np.isfinite(c).all()
                or not np.allclose(c, c.T, rtol=0., atol=1.e-12)
                or not np.allclose(c.diagonal(), 1., rtol=0., atol=1.e-12)):
            raise ValueError("Expected a finite symmetric correlation matrix with unit diagonal")
        try:
            np.linalg.cholesky(c)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Measurement correlations must be positive definite") from exc
        seen[ids] = True
        blocks.append((ids, c))
    return blocks


def _whiten(a, residual, live, precision, blocks):
    """Whiten active principal submatrices, never slice an inverse covariance."""
    sw = precision[live]
    aw = a[live].multiply(sw[:, None]).tocsr()
    b = residual[live]*sw
    if not np.isfinite(aw.data).all() or not np.isfinite(b).all():
        raise ValueError("Non-finite active linearization")
    if not blocks:
        return aw, b
    local = np.cumsum(live)-1
    unused = np.ones(len(b), dtype=bool)
    ii, jj, vv = [], [], []
    for rows, c in blocks:
        keep = live[rows]
        if np.count_nonzero(keep) < 2:
            continue
        ids = local[rows[keep]]
        chol = np.linalg.cholesky(c[np.ix_(keep, keep)])
        inv = solve_triangular(chol, np.eye(len(ids)), lower=True)
        i, j = np.nonzero(inv)
        ii.append(ids[i])
        jj.append(ids[j])
        vv.append(inv[i, j])
        unused[ids] = False
    if not ii:
        return aw, b
    rest = np.flatnonzero(unused)
    transform = csr_matrix((np.concatenate(vv+[np.ones(len(rest))]),
                            (np.concatenate(ii+[rest]), np.concatenate(jj+[rest]))),
                           shape=(len(b), len(b)))
    return transform @ aw, transform @ b


def _correction(a, b, dx):
    """Validate a refit against the original rectangular least-squares system."""
    if dx is None:
        return None
    scale = abs(a).max(axis=0).toarray().ravel()
    if not np.all((scale > 0.) & np.isfinite(scale)):
        return None
    scaled = a.multiply(1./scale).tocsr()
    error = a @ dx - b
    if not np.isfinite(dx).all() or not np.isfinite(error).all():
        return None
    if np.linalg.norm(scaled.T @ error) > 1.e-7*max(np.linalg.norm(b), np.finfo(float).tiny):
        return None
    return dx


def review_linearized(H, weight, x, residual, *, noise_scale, correlations=(),
                      known_bias=None, bias_design=None, prior_mean=None, prior_std=None,
                      pseudo_mask=None, pseudo_scale=1., states=None, confidence=.95):
    """Review a single linearization r = H dx + bias_design offsets + known_bias + noise.

    Row variances are noise_scale**2 / weight, multiplied by pseudo_scale**2
    on pseudo rows. Correlations are disjoint (original row indices, correlation
    matrix) pairs. Independent Gaussian state priors are in absolute state units,
    with +inf as the standard deviation of an unconstrained component. Offsets
    are not penalized. The returned uncertainties are conditional on this model.
    data_only uses real observations, without_pseudo adds explicit priors, and
    fit also includes pseudo rows. Variance reductions compare adjacent fits.
    For large non-banded matrices select up to 512 zero-based state columns.
    """
    h = csr_matrix(H, dtype=float)
    m, n = h.shape
    x = np.asarray(x, dtype=float)
    w = np.asarray(weight, dtype=float)
    y = np.asarray(residual, dtype=float)
    pseudo = np.zeros(m, dtype=bool) if pseudo_mask is None else np.asarray(pseudo_mask, dtype=bool)
    if (w.shape != (m,) or y.shape != (m,) or x.shape != (n,) or not n or pseudo.shape != (m,)
            or not np.isfinite(x).all() or not np.isfinite(w).all() or np.any(w < 0.)):
        raise ValueError("Invalid weights or inconsistent linearization dimensions")
    if not (np.isfinite(noise_scale) and noise_scale > 0. and np.isfinite(pseudo_scale) and pseudo_scale > 0.):
        raise ValueError("Noise scales must be finite and positive")
    if known_bias is not None:
        bias = np.asarray(known_bias, dtype=float)
        if bias.shape != (m,):
            raise ValueError("Expected one known bias per measurement")
        y = y-bias
    if bias_design is not None:
        design = csr_matrix(bias_design, dtype=float)
        if design.shape[0] != m:
            raise ValueError("Expected one offset design row per measurement")
        h = hstack([h, design], format="csr")
    ids = np.arange(n) if states is None else np.asarray(states)
    if ids.dtype.kind not in "iu" or np.any(ids < 0) or np.any(ids >= n):
        raise ValueError("Select original state columns only")
    blocks = _correlation_blocks(correlations, m)
    active = w > 0.
    pseudo = active & pseudo
    precision = np.sqrt(w)/noise_scale
    precision[pseudo] /= pseudo_scale
    origin = np.r_[x, np.zeros(h.shape[1]-n)]
    center = origin.copy()
    if (prior_mean is None) != (prior_std is None):
        raise ValueError("Supply both prior_mean and prior_std")
    std = np.full(n, np.inf)
    if prior_std is not None:
        std = np.broadcast_to(np.asarray(prior_std, dtype=float), (n,))
        mean = np.broadcast_to(np.asarray(prior_mean, dtype=float), (n,))
        if not np.all(std > 0.) or not np.isfinite(mean).all():
            raise ValueError("Use positive prior standard deviations and finite means")
        center[:n] = np.where(np.isfinite(std), mean, x)
    constrained = np.flatnonzero(np.isfinite(std))
    k = len(constrained)
    priors = csr_matrix((1./std[constrained], (np.arange(k), constrained)), shape=(k, h.shape[1]))

    def fit(live, use_prior):
        a, b = _whiten(h, y, live, precision, blocks)
        anchor = center if use_prior else origin
        if use_prior and k:
            b -= a @ (center-origin)
            a = vstack([a, priors], format="csr")
            b = np.r_[b, np.zeros(k)]
        info, step = _linearized_uncertainty(
            a, np.ones(len(b)), anchor, residual=b, noise_scale=1.,
            confidence=confidence, states=ids, refit=True,
        )
        info = replace(info, pseudo_count=int(np.count_nonzero(live & pseudo)))
        dx = None
        if info.rank == h.shape[1]:
            try:
                dx = _correction(a, b, step)
            except (ArithmeticError, RuntimeError, np.linalg.LinAlgError):
                dx = None
        if dx is None:
            status = "unresolved" if info.rank == h.shape[1] else info.status
            missing = np.full(ids.shape, np.nan)
            info = replace(info, status=status, lower=missing, upper=missing.copy())
            return LocalFit(status, None, None, info, np.nan)
        point = anchor+dx
        info = replace(info, lower=point[ids]-info.half_width, upper=point[ids]+info.half_width)
        return LocalFit(info.status, point[:n], point[n:], info, float(np.linalg.norm(a @ dx-b)))

    real = active & ~pseudo
    data = fit(real, False)
    baseline = fit(real, True) if k else data
    full = fit(active, True) if pseudo.any() else baseline
    before = baseline.uncertainty.std_error
    after = full.uncertainty.std_error
    with np.errstate(invalid="ignore", divide="ignore"):
        reduction = 1.-(after/before)**2
        prior_reduction = 1.-(before/data.uncertainty.std_error)**2
    shift = np.full(ids.shape, np.nan)
    if full.x is not None and baseline.x is not None:
        shift = full.x[ids]-baseline.x[ids]
    return MeasurementReview(full, baseline, data, k, int(pseudo.sum()), shift, reduction, prior_reduction)


def review_estimate(result, **options):
    """Compare an existing converged result with a local refit, leaving it untouched."""
    weights, pseudo = _estimate_weights(result)
    return review_linearized(result.H, weights, result.x, result.residual, pseudo_mask=pseudo, **options)
