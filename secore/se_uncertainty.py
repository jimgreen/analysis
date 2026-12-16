"""Local uncertainty of electrical WLS estimates, evaluated on demand."""
from dataclasses import dataclass, replace
from typing import Optional

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import splu, spsolve_triangular
from scipy.stats import norm, t

from .se_band_qr import ordered_band_qr, band_variances


@dataclass(frozen=True)
class StateUncertainty:
    status: str
    method: str
    rank: Optional[int]
    dof: Optional[int]
    noise_scale: float
    confidence: float
    indices: np.ndarray
    std_error: np.ndarray
    half_width: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    direction: Optional[np.ndarray]
    response: float
    relative_response: float
    pseudo_count: int = 0

    def within_precision(self, max_half_width):
        """Compare each marginal interval with a tolerance in that state's units."""
        limit = np.broadcast_to(np.asarray(max_half_width, dtype=float), self.std_error.shape)
        if not np.isfinite(limit).all() or np.any(limit < 0.):
            raise ValueError("Expected finite nonnegative half-width limits")
        width = self.half_width
        return np.isfinite(self.lower) & np.isfinite(self.upper) & (width <= limit)


def _inverse_direction(solve, n):
    """One high-variance direction. Iteration is approximate for clusters."""
    v = np.random.default_rng(83).standard_normal(n)
    for _ in range(10):
        v = solve(v)
        v /= np.linalg.norm(v)
    return v


def _sparse_selected(a, indices, rhs):
    """Use the sparse gain only if its equilibrated solves pass checks."""
    m, n = a.shape
    if m < n or len(indices) > 512:
        return None
    scale = np.sqrt(np.asarray(a.power(2).sum(axis=0)).ravel())
    if not np.all(np.isfinite(scale) & (scale > 0.)):
        return None
    b = a.multiply(1./scale).tocsr()
    # Keep a few very dense rows from materializing a quadratic normal matrix.
    degree = np.diff(b.indptr).astype(np.float64)
    if degree @ degree > 20_000_000:
        return None
    factor = splu((b.T @ b).tocsc())
    pivots = abs(factor.U.diagonal())
    if pivots.min() <= 1e-11 * pivots.max():
        return None

    def solve(rhs):
        target = rhs/scale
        x = factor.solve(target)
        # Correct the minimum-norm dual vector in measurement space.
        # Rebuilding B @ (x+dx) can lose the update in cancellation.
        dual = b @ x
        for _ in range(3):
            error = target - b.T @ dual
            if np.linalg.norm(error) <= 1e-7*np.linalg.norm(target):
                energy = float(dual @ dual)
                if abs(energy - x @ target) <= 1e-7*energy:
                    return x/scale
            dx = factor.solve(error)
            x += dx
            dual += b @ dx
        raise ArithmeticError("unresolved covariance solve")

    v = _inverse_direction(solve, n)
    variance = np.empty(len(indices))
    for j, i in enumerate(indices):
        unit = np.zeros(n)
        unit[i] = 1.
        variance[j] = solve(unit)[i]
    if not np.all((variance > 0.) & np.isfinite(variance)):
        return None
    step = None
    if rhs is not None:
        # The same equilibrated factor has already passed the dual checks.
        # Recompute residuals on the rectangular design to avoid subtracting
        # nearly equal terms of the squared system.
        d = factor.solve(b.T @ rhs)
        for _ in range(2):
            d += factor.solve(b.T @ (rhs - a @ (d/scale)))
        step = d/scale
    return v, variance, step


def _spectrum(a, indices, rhs):
    m, n = a.shape
    if m == 0:
        return "empty", 0, np.eye(1, n).ravel(), np.full(len(indices), np.inf), None
    if n <= 256 and m*n <= 2_000_000:
        dense = a.toarray()
        scale = np.max(np.abs(dense), axis=0)
        scale[scale == 0.] = 1.
        u, s, vt = np.linalg.svd(dense/scale, full_matrices=m < n)
        threshold = max(m, n)*np.finfo(float).eps
        rank = int(np.count_nonzero(s > s[0]*threshold))
        root = (vt[:rank]/s[:rank, None])/scale
        variance = np.sum(root[:, indices]**2, axis=0)
        if rank < n:
            # Pseudoinverse diagonals hide uncertainty along the null space.
            variance[np.linalg.norm(vt[rank:, indices], axis=0) > threshold] = np.inf
            direction = vt[-1]/scale
            direction /= np.linalg.norm(direction)
        else:
            # The largest covariance direction is in original state units.
            direction = np.linalg.svd(root, full_matrices=False)[2][0]
        step = None
        if rhs is not None and rank == n:
            step = (vt.T @ ((u.T @ rhs)/s))/scale
        return "svd", rank, direction, variance, step
    qr = ordered_band_qr(a, rhs=rhs)
    if qr is not None:
        r, blocks, order = qr[:3]
        rt = r.T.tocsr()

        def solve(rhs):
            y = spsolve_triangular(rt, rhs[order], lower=True)
            result = np.empty_like(rhs)
            result[order] = spsolve_triangular(r, y, lower=False)
            return result

        variance = np.empty(n)
        variance[order] = band_variances(blocks)
        step = None
        if rhs is not None:
            step = np.empty(n)
            step[order] = spsolve_triangular(r, qr[3], lower=False)
        return "band_qr", n, _inverse_direction(solve, n), variance[indices], step
    selected = _sparse_selected(a, indices, rhs)
    if selected is not None:
        direction, variance, step = selected
        return "sparse_selected", n, direction, variance, step
    return None


def linearized_uncertainty(H, weight, x, *, residual=None, noise_scale=None,
                           confidence=.95, states=None):
    """Marginal intervals for a local, unconstrained, independent Gaussian WLS model.

    Assumes Var(error_i) = noise_scale**2 / weight_i. For known inverse
    variances pass noise_scale=1. Otherwise estimate scale from the weighted
    residual and use Student quantiles. Intervals are not simultaneous.
    States are zero-based original columns. For large, non-banded systems
    request up to 512 columns. Unsupported or unstable cases return NaNs.
    """
    return _linearized_uncertainty(H, weight, x, residual=residual, noise_scale=noise_scale,
                                   confidence=confidence, states=states, refit=False)[0]


def _linearized_uncertainty(H, weight, x, *, residual, noise_scale, confidence, states, refit):
    """Return the diagnostics and, on request, a step from the same factorization."""
    a = csr_matrix(H, dtype=float, copy=True)
    a.sum_duplicates()
    a.eliminate_zeros()
    m, n = a.shape
    w = np.asarray(weight, dtype=float)
    x = np.asarray(x, dtype=float)
    idx = np.arange(n) if states is None else np.asarray(states)
    if (n == 0 or x.shape != (n,) or w.shape != (m,) or not np.isfinite(x).all()
            or not np.isfinite(w).all() or np.any(w < 0.)):
        raise ValueError("Expected finite states and nonnegative weights matching H")
    if (idx.ndim != 1 or not idx.size or idx.dtype.kind not in "iu"
            or np.any(idx < 0) or np.any(idx >= n)):
        raise ValueError("states must contain valid integer column indices")
    if not 0. < confidence < 1.:
        raise ValueError("confidence must lie strictly between zero and one")
    if noise_scale is not None and (not np.isfinite(noise_scale) or noise_scale <= 0.):
        raise ValueError("noise_scale must be finite and positive")
    live = w > 0.
    sw = np.sqrt(w[live])
    a = a[live].multiply(sw[:, None]).tocsr()
    if not np.isfinite(a.data).all():
        raise ValueError("Non-finite weighted Jacobian")
    if residual is not None:
        residual = np.asarray(residual, dtype=float)
        if residual.shape != (m,) or not np.isfinite(residual[live]).all():
            raise ValueError("Invalid active residuals")

    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            spectrum = _spectrum(a, idx, sw*residual[live] if refit else None)
    except (ArithmeticError, RuntimeError, np.linalg.LinAlgError):
        spectrum = None
    if spectrum is None:
        missing = np.full(len(idx), np.nan)
        return StateUncertainty("unresolved", "none", None, None, np.nan, confidence,
                                idx.copy(), missing, missing.copy(), missing.copy(), missing.copy(),
                                None, np.nan, np.nan), None
    method, rank, direction, variance, step = spectrum
    dof = len(sw)-rank
    response = float(np.linalg.norm(a @ direction))
    strongest = np.sqrt(float(a.power(2).sum(axis=0).max()))
    relative = response/strongest if strongest else 0.
    status = "weak" if relative <= np.sqrt(np.finfo(float).eps) else "ok"
    if noise_scale is not None:
        sigma = float(noise_scale)
        quantile = norm.isf(.5*(1.-confidence))
    else:
        sigma = (float(np.linalg.norm(sw * residual[live])/np.sqrt(dof))
                 if dof > 0 and residual is not None else np.nan)
        if not np.isfinite(sigma) or sigma <= 0.:
            sigma = np.nan
            status = "scale_unknown"
        quantile = t.isf(.5*(1.-confidence), dof) if dof > 0 else np.nan
    std = np.full(idx.shape, np.nan)
    width = std.copy()
    if np.isfinite(sigma):
        std = sigma*np.sqrt(variance)
        width = quantile*std
    if rank < n:
        status = "unobservable"
        std[np.isinf(variance)] = width[np.isinf(variance)] = np.inf
    return StateUncertainty(status, method, rank, dof, sigma, confidence, idx.copy(), std, width,
                            x[idx]-width, x[idx]+width, direction, response, relative), step


def _estimate_weights(result):
    from model.meas_model import MEAS_STATUS_NORMAL, MEAS_STATUS_PSEUDO

    table = result.measurement_table
    if not result.converged or result.H is None or table is None:
        raise ValueError("A converged estimate, final Jacobian and measurement table are required")
    valid = np.asarray(table.valid, dtype=bool)
    status = table.status_code
    if status is None:
        status = np.full(valid.shape, MEAS_STATUS_NORMAL)
    status = np.asarray(status)
    mask = valid & np.isin(status, (MEAS_STATUS_NORMAL, MEAS_STATUS_PSEUDO))
    w = np.where(mask, table.weight, 0.)
    return w, (w > 0.) & (status == MEAS_STATUS_PSEUDO)


def estimate_uncertainty(result, **options):
    """Use the final estimate's Jacobian and active measurement weights.

    Pseudo observations participate as weighted priors. Their count is
    reported so conditional intervals can be distinguished from data alone.
    """
    w, pseudo = _estimate_weights(result)
    info = linearized_uncertainty(result.H, w, result.x, residual=result.residual, **options)
    return replace(info, pseudo_count=int(np.count_nonzero(pseudo)))
