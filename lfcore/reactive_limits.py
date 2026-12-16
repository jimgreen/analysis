"""Optional reactive-limit outer loop for the AC power flow."""
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .ac_lf import ACPowerFlowCalc, CTRL_PQ, CTRL_PV, CTRL_SLACK, GEN_COLS, SHUNT_COLS, SHUNT_V
from .common import isolated_lf_ppc


@dataclass(frozen=True)
class ReactiveLimitResult:
    status: str
    solution: Optional[ACPowerFlowCalc]
    limited_rows: Tuple[int, ...]
    passes: int


def solve_ac_with_q_limits(ppc, *, parameters=None, max_passes=20):
    """Solve an ac_ppc_v1 snapshot, switching saturated PV generators to PQ.

    Only explicit bounds of live machines are checked. Keep slack references
    and fixed dispatch intact. A solution is returned only when the power
    balance, active limits and regulated voltage directions agree. Row numbers
    are zero-based indices into the caller's generator table.
    """
    if not isinstance(max_passes, int) or isinstance(max_passes, bool) or max_passes <= 0:
        raise ValueError("max_passes must be a positive integer")
    # Store (fixed Q, sign of the limit, original bus voltage target).
    active = {}
    seen = set()
    for iteration in range(1, max_passes + 1):
        rows = tuple(sorted(active))
        key = tuple((i, active[i][1]) for i in rows)
        if key in seen:
            return ReactiveLimitResult("switch_cycle", None, rows, iteration - 1)
        seen.add(key)
        work = isolated_lf_ppc(ppc)
        for row in rows:
            work["gen"][row, GEN_COLS["control_type"]] = CTRL_PQ
            work["gen"][row, GEN_COLS["q_set"]] = active[row][0]

        calc = ACPowerFlowCalc(work, parameters=parameters, result_mode="array")
        calc.prepare()
        lo, hi = _q_bounds(calc)
        if calc.run() != 0:
            return ReactiveLimitResult("power_flow_failed", None, rows, iteration)

        live = calc.ppc_gen_rows
        q = calc.result["gen"][live, GEN_COLS["q"]]
        if not np.isfinite(q).all():
            return ReactiveLimitResult("power_flow_failed", None, rows, iteration)
        tol = calc.tol
        above, below = q > hi + tol, q < lo - tol
        pv = (calc.ppc_gen_control == CTRL_PV) & ~calc.ppc_auto_slack_mask
        # Write-back has already shared Q between co-located voltage sources.
        # Release a bound if a subsequent switch moved V to the wrong side.
        proposed = active.copy()
        if active:
            voltage = calc._extract_state_vars(calc.x, update_cache=False)[1]
            for i in np.flatnonzero(np.isin(live, rows)):
                row = int(live[i])
                _, sign, ref = active[row]
                if lo[i] < hi[i] and sign * (voltage[calc.ppc_gen_pos[i]] - ref) > tol:
                    del proposed[row]
        for i in np.flatnonzero(pv & (above | below)):
            sign = 1 if above[i] else -1
            bound = hi[i] if above[i] else lo[i]
            proposed[int(live[i])] = (float(bound), sign, float(calc.V_spec[calc.ppc_gen_pos[i]]))

        if proposed == active:
            if np.any(above | below):
                return ReactiveLimitResult("fixed_limit_violation", None, rows, iteration)
            return ReactiveLimitResult("solved", calc, rows, iteration)
        active = proposed
    return ReactiveLimitResult("pass_limit", None, rows, max_passes)


@dataclass(frozen=True)
class ReactiveEvent:
    """One change of active limits at a fraction of the original path."""
    fraction: float
    action: str
    rows: Tuple[int, ...]
    side: str


def _q_bounds(calc):
    lo = np.where(np.isnan(calc.ppc_gen_q_min), -np.inf, calc.ppc_gen_q_min)
    hi = np.where(np.isnan(calc.ppc_gen_q_max), np.inf, calc.ppc_gen_q_max)
    if np.any((lo > hi) | np.isposinf(lo) | np.isneginf(hi)):
        raise ValueError("Inconsistent generator reactive limits")
    return lo, hi


def _regulated_q(calc, x):
    """Total reactive output required from voltage regulators, by solver bus."""
    _, q = calc._calc_power_balance(*calc._extract_state_vars(x))
    if calc.N_acac:
        q += calc._acac_node_power_injections(calc._acac_state_view(x))[1]
    return q


def _interior_peak(u, v, w, tol):
    valid = np.isfinite(u) & np.isfinite(v) & np.isfinite(w)
    u, v, w = u[valid], v[valid], w[valid]
    quadratic = 2.*(u+w-2.*v)
    linear = w-u-quadratic
    inside = (linear > 0.) & (linear + 2.*quadratic < 0.)
    peak = -.5*linear[inside]/quadratic[inside]
    high = u[inside] + .5*linear[inside]*peak > tol
    return float(np.min(peak[high])) if high.any() else None


class _ReactiveMonitor:
    """Evaluate bound or release events on one fixed-control segment."""

    def __init__(self, base, target, x, active):
        self.calc = target
        self.lo, self.hi = _q_bounds(target)
        self.live = target.ppc_gen_rows
        self.pos = target.ppc_gen_pos
        self.slack = (target.ppc_gen_control == CTRL_SLACK) | target.ppc_auto_slack_mask
        self.regulators = self.slack | (target.ppc_gen_control == CTRL_PV)
        pos = self.pos[self.regulators]
        self.lower = np.bincount(pos, weights=self.lo[self.regulators], minlength=target.N)
        self.upper = np.bincount(pos, weights=self.hi[self.regulators], minlength=target.N)
        if target.ppc_shunt_rows.size:
            shunts = target.ppc["shunt"][target.ppc_shunt_rows]
            free = target.ppc_shunt_pos[shunts[:, SHUNT_COLS["control_type"]] == SHUNT_V]
            self.lower[free] = -np.inf
            self.upper[free] = np.inf
        self.q0 = base.ppc["gen"][self.live, GEN_COLS["q_set"]]
        self.dq = target.ppc["gen"][self.live, GEN_COLS["q_set"]] - self.q0
        # The usual Newton residual omits PV-bus Q. Its injection ramp can
        # therefore be nonzero even when all rows of F_target-F_base vanish.
        self.change = _regulated_q(target, x) - _regulated_q(base, x)
        self.active = active
        self.clamped = np.flatnonzero(np.isin(self.live, list(active)) & (self.lo < self.hi))
        self.sign = np.asarray([active[int(self.live[i])][1] for i in self.clamped])
        self.ref = np.asarray([active[int(self.live[i])][2] for i in self.clamped])
        self.tol = min(target.tol, 1.e-8)

    def margins(self, y):
        """Positive entries indicate overproduction, underproduction or release."""
        x = y[:-1]
        q = _regulated_q(self.calc, x) - (1.-y[-1])*self.change
        if not np.isfinite(q).all():
            raise ArithmeticError("nonfinite regulator demand")
        voltage = self.calc._extract_state_vars(x, update_cache=False)[1]
        release = self.sign*(voltage[self.pos[self.clamped]]-self.ref)
        return q[self.pos]-self.upper[self.pos], self.lower[self.pos]-q[self.pos], release

    def event(self, y, margins=None):
        f = float(y[-1])
        fixed = self.q0 + f*self.dq
        bad = ~self.regulators & ((fixed < self.lo-self.tol) | (fixed > self.hi+self.tol))
        if np.any(bad):
            return ReactiveEvent(f, "fixed", tuple(self.live[bad].tolist()), "fixed")
        upper, lower, release = self.margins(y) if margins is None else margins
        rows = self.live[self.clamped[release > self.tol]]
        if rows.size:
            return ReactiveEvent(f, "release", tuple(rows.tolist()), "voltage")
        for side, excess in (("upper", upper), ("lower", lower)):
            hit = self.regulators & (excess > self.tol)
            if np.any(hit):
                # A saturated reference group cannot surrender its angle.
                action = "fixed" if np.any(hit & self.slack) else "limit"
                return ReactiveEvent(f, action, tuple(self.live[hit].tolist()), side)
        return None

    def interior_peak(self, start, middle, end):
        """Predict an interior maximum of a bound margin on a corrected chord."""
        def finite(values):
            a, b, c = values
            return np.concatenate((a[self.regulators], b[self.regulators], c))

        u, v, w = map(finite, (start, middle, end))
        return _interior_peak(u, v, w, self.tol)

    def apply(self, event):
        if event.action == "release":
            for row in event.rows:
                del self.active[row]
        else:
            high = event.side == "upper"
            for i in np.flatnonzero(np.isin(self.live, event.rows)):
                bound = self.hi[i] if high else self.lo[i]
                ref = self.calc.V_spec[self.pos[i]]
                self.active[int(self.live[i])] = (float(bound), 1 if high else -1, float(ref))
