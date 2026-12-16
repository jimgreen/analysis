"""Continuation of a coupled electrical network with explicit DCAC limits."""
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Tuple

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from model.dc_array_model import GEN_COLS, LOAD_COLS
from model.hybrid_array_model import (
    DCAC_AC_CONTROL_CODE as AC, DCAC_DC_CONTROL_CODE as DC, DCAC_COLS as C,
)
from .continuation import ContinuationResult, _fixed_inputs, _trace_segment, _validate_steps
from .hybrid_lf import HybridPowerFlowCalc, _build_lf_network_from_hybrid_ppc
from .reactive_limits import _interior_peak


@dataclass(frozen=True)
class ConverterEvent:
    fraction: float
    action: str
    rows: Tuple[int, ...]
    quantity: str
    side: str


@dataclass(frozen=True)
class _Bound:
    pos: int
    row: int
    quantity: str
    side: str
    value: float

    @property
    def key(self):
        return self.row, self.quantity[0]  # AC and DC active power share one control.


def _bounds(ppc, live):
    limits = ppc.get("_device_limits", {}).get("dcac", {})
    n = len(ppc["dcac"])
    bounds = []
    for q in ("p_ac", "p_dc", "q_ac", "v_ac", "v_dc", "i_ac", "i_dc"):
        lo, hi = (np.asarray(limits.get(q + suffix, np.full(n, np.nan)), dtype=float)
                  for suffix in ("_min", "_max"))
        if lo.shape != (n,) or hi.shape != (n,):
            raise ValueError(f"DCAC {q} limits must match the converter table")
        if np.any((lo > hi) | np.isposinf(lo) | np.isneginf(hi)):
            raise ValueError(f"Inconsistent DCAC {q} limits")
        for side, values in (("lower", lo), ("upper", hi)):
            for i in np.flatnonzero(np.isfinite(values[live])):
                row = int(live[i])
                bounds.append(_Bound(int(i), row, q, side, float(values[row])))
    return tuple(bounds)


def _prepared(ppc, parameters, active):
    work = deepcopy(ppc)
    for b in active.values():
        row = work["dcac"][b.row]
        if b.quantity == "p_dc":
            row[C["ac_control_type"]], row[C["dc_control_type"]] = AC["NONE"], DC["P"]
        elif b.quantity == "p_ac":
            row[C["ac_control_type"]], row[C["dc_control_type"]] = AC["PQ"], DC["NONE"]
        row[C[b.quantity + "_set"]] = b.value
    calc = HybridPowerFlowCalc(_build_lf_network_from_hybrid_ppc(work),
                               parameters=parameters, result_mode="array")
    calc.prepare()
    return calc


def _same_layout(a, b):
    return (a.ac_calc is not None and b.ac_calc is not None
            and a.dc_calc is not None and b.dc_calc is not None
            and a.N_dcac > 0 and a.x.shape == b.x.shape and a.ac_size == b.ac_size
            and np.array_equal(a.dcac_row_pos, b.dcac_row_pos)
            and np.array_equal(a.ac_calc.active_node_rows, b.ac_calc.active_node_rows)
            and np.array_equal(a.ac_calc.active_node_solver_pos, b.ac_calc.active_node_solver_pos)
            and np.array_equal(a.dc_calc.alive_node_ids, b.dc_calc.alive_node_ids)
            and np.array_equal(a.ac_calc.theta_unknown, b.ac_calc.theta_unknown)
            and np.array_equal(a.ac_calc.V_unknown, b.ac_calc.V_unknown))


def _fixed_network(c):
    table = c.network.ppc["dcac"].copy()
    table[:, [C[q + "_set"] for q in ("p_ac", "p_dc", "q_ac", "v_dc")]] = 0.
    return (c.network.ppc["base"], _fixed_inputs(c.ac_calc, ramp_voltage=True),
            _fixed_inputs(c.dc_calc, GEN_COLS, LOAD_COLS, ("p",)), table.tobytes())


def _has_other_reference(c, indices):
    """Only a voltage controller on the same conductive DC island counts."""
    dc = c.dc_calc
    a = np.r_[dc.branch_i, dc.zero_i]
    b = np.r_[dc.branch_j, dc.zero_j]
    graph = csr_matrix((np.ones(a.size), (a, b)), shape=(dc.N, dc.N))
    _, label = connected_components(graph, directed=False)
    free = c.dcac_ctrl_dc_v_mask.copy()
    free[indices] = False
    refs = np.r_[dc.slack_node_arr, dc.dcdc_i[dc.dcdc_i_ctrl_v_mask],
                 dc.dcdc_j[dc.dcdc_j_ctrl_v_mask], c.dcac_dc_pos[free]]
    return bool(np.all(np.isin(label[c.dcac_dc_pos[indices]], label[refs])))


class _VoltageRamp:
    """Interpolate fixed AC bus voltages in the private Newton workspace."""

    def __init__(self, base, target):
        self.calc = target
        self.ac = target.ac_calc
        self.fixed = self.ac._fixed_voltage_mask
        self.final = self.ac.V_spec[self.fixed]
        self.change = self.final - base.ac_calc.V_spec[self.fixed]

    def values(self, fraction):
        return self.final + (fraction-1.) * self.change

    def voltages(self, state, fraction):
        vm = state.copy()
        vm[self.fixed] = self.values(fraction)
        return vm

    def _evaluate(self, x, fraction, *, jacobian=False):
        try:
            self.ac._state_voltage[self.fixed] = self.values(fraction)
            if jacobian:
                return self.calc._build_newton_system(x)
            return self.calc.get_f(x)
        finally:
            self.ac._state_voltage[self.fixed] = self.final

    def additive_change(self, base, x):
        # Hold V fixed so this difference contains only additive commands.
        return self._evaluate(x, 0.) - base.get_f(x)

    def system(self, x, fraction, delta):
        # At fixed state the AC balance and DCAC losses are at most quadratic
        # in V. The ACAC loss term can be quartic. Centered differences of
        # order two/four differentiate those polynomials exactly in real arithmetic.
        def slope(h):
            return (self._evaluate(x, fraction+h) - self._evaluate(x, fraction-h)) / (2.*h)

        dv = slope(.25)
        if self.ac.N_acac:
            dv = (4.*dv - slope(.5)) / 3.
        f, j = self._evaluate(x, fraction, jacobian=True)
        return f, j, delta + dv


class _ConverterMonitor:
    def __init__(self, calc, original, bounds, active, ramp):
        self.ramp = ramp
        self.calc = calc
        self.first, self.last = original
        self.active = active
        self.bounds = bounds
        self.tol = max(1.e-10, 2.*min(calc.tol, 1.e-8))
        self.indices = np.array([b.pos for b in bounds])
        self.sign = np.array([1. if b.side == "upper" else -1. for b in bounds])
        self.limits = np.array([b.value for b in bounds])
        self.releases = {k for k, b in enumerate(bounds) if active.get(b.key) == b}
        self.groups = {}
        for k, b in enumerate(bounds):
            self.groups.setdefault(b.quantity, []).append(k)

    def _release_margin(self, b, values, fraction):
        """Positive when the original command can take over again."""
        i = b.pos
        direction = 1.
        if b.quantity == "q_ac":
            q = "q_ac"
        elif self.first.dcac_ctrl_dc_v_mask[i]:
            # More DC power into the converter lowers the DC voltage.
            # A remaining peer at the same bus still holds the voltage,
            # so use its unconstrained power share instead.
            peers = self.calc.dcac_ctrl_dc_v_mask & (self.calc.dcac_dc_pos == self.calc.dcac_dc_pos[i])
            direction = 1. if b.quantity == "p_dc" else -1.
            if peers.any():
                return direction * (values["p_dc"][i] - values["p_dc"][peers][0])
            q = "v_dc"
            direction *= -1.
        else:
            q = "p_ac" if self.first.dcac_ctrl_ac_p_mask[i] else "p_dc"
            if b.quantity != q:
                direction = -1.
        attr = "dcac_" + q + "_set"
        start = getattr(self.first, attr)[i]
        command = start + fraction * (getattr(self.last, attr)[i] - start)
        return direction * (values[q][i] - command)

    def margins(self, y):
        c = self.calc
        pd, pa, qa = y[c.dcac_start:-1].reshape(c.N_dcac, 3).T
        vd = y[c.dcac_dc_v_col]
        vm = c.ac_calc._extract_state_vars(y[:c.ac_size], update_cache=False)[1]
        if self.ramp is not None:
            vm = self.ramp.voltages(vm, y[-1])
        va = vm[c.dcac_ac_pos]
        values = dict(p_dc=pd, p_ac=pa, q_ac=qa, v_dc=vd, v_ac=va,
                      i_dc=np.abs(pd/vd), i_ac=np.hypot(pa, qa)/va)
        delta = -self.limits
        for q, ids in self.groups.items():
            delta[ids] += values[q][self.indices[ids]]
        for k in self.releases:
            delta[k] = self._release_margin(self.bounds[k], values, y[-1])
        return self.sign * delta

    def interior_peak(self, start, middle, end):
        return _interior_peak(start, middle, end, self.tol)

    def event(self, y, margins=None, *, locating=None):
        if margins is None:
            margins = self.margins(y)
        crossed = margins > self.tol
        if locating is not None:
            # Hysteresis decides whether an event is real. Locate its physical
            # boundary more tightly, without promoting unrelated near misses.
            rows = set(locating.rows)
            for k in self.groups[locating.quantity]:
                b = self.bounds[k]
                if b.row in rows and b.side == locating.side:
                    crossed[k] = margins[k] > 1.e-12
        hits = np.flatnonzero(crossed)
        if not hits.size:
            return None

        def action(k):
            b = self.bounds[k]
            if k in self.releases:
                return "release"
            if b.quantity[0] not in ("p", "q") or self.calc.dcac_ctrl_ac_v_mask[b.pos]:
                return "terminal_limit"
            old = self.active.get(b.key)
            if old is None:
                return "limit"
            # Both terminal powers are positive into the converter. An AC
            # upper bound and DC lower bound (or vice versa) constrain the
            # same transfer direction. Loss changes can swap the tighter port.
            if old.quantity != b.quantity and old.side != b.side:
                return "transfer"
            return "incompatible_limits"

        # At the same state, settle an independent Q command before
        # declaring competing P limits infeasible. Q changes converter loss.
        first = next((k for k in hits if self.bounds[k].quantity == "q_ac"
                      and action(k) in ("limit", "release")), hits[0])
        b = self.bounds[first]
        change = action(first)
        group = [self.bounds[k] for k in hits if self.bounds[k].quantity == b.quantity
                 and self.bounds[k].side == b.side and action(k) == change]
        if change == "limit" and b.quantity.startswith("p_"):
            exits = [q.pos for q in group if self.calc.dcac_ctrl_dc_v_mask[q.pos]]
            if exits and not _has_other_reference(self.calc, exits):
                change = "reference_lost"
        return ConverterEvent(float(y[-1]), change, tuple(q.row for q in group), b.quantity, b.side)


def trace_hybrid_continuation(base_ppc, target_ppc, *, parameters=None, max_steps=80,
                              max_step=.08, enforce_converter_limits=False, max_events=40):
    """Follow an electrical hybrid_ppc_v1 branch with fixed topology and ZIP slopes.

    Ramp constant injections, fixed AC voltages and DCAC P, Q, Vdc commands.
    Optionally switch saturated P/Q controls while retaining converter losses.
    Current, voltage and grid-forming bounds stop the trace. Converter rows are
    zero-based. Only a verified target in its final mode publishes a solution.
    """
    _validate_steps(max_steps, max_step, max_events)
    if any(p.get("format") != "hybrid_ppc_v1" or p.get("ac") is None or p.get("dc") is None
           or p.get("dcac") is None for p in (base_ppc, target_ppc)):
        raise ValueError("Both hybrid_ppc_v1 snapshots require AC, DC and DCAC tables")
    active = {}
    base = _prepared(base_ppc, parameters, active)
    target = _prepared(target_ppc, parameters, active)
    if not _same_layout(base, target) or _fixed_network(base) != _fixed_network(target):
        raise ValueError("Hybrid continuation requires the same AC/DC topology, controls and ZIP slopes")
    original = base, target
    bounds = ()
    if enforce_converter_limits:
        bounds = _bounds(base_ppc, base.dcac_row_pos)
        if bounds != _bounds(target_ppc, target.dcac_row_pos):
            raise ValueError("DCAC limits must be fixed along the path")
    if base.run() != 0:
        return ContinuationResult("base_failed", ())
    x, fraction = base.x.copy(), 0.
    steps = iter(range(max_steps))
    points, events, seen = [], [], set()
    while True:
        ramp = _VoltageRamp(base, target)
        if not np.any(ramp.change):
            ramp = None
        monitor = _ConverterMonitor(target, original, bounds, active, ramp) if bounds else None
        result = _trace_segment(base, target, x, fraction, steps, max_step, points, monitor,
                                hybrid=True, ramp=ramp)
        if isinstance(result, ContinuationResult):
            return replace(result, events=tuple(events))
        event, boundary = result
        if event.action not in ("limit", "release", "transfer"):
            return ContinuationResult(event.action, tuple(points), events=tuple(events + [event]))
        if len(events) >= max_events:
            return ContinuationResult("event_limit", tuple(points), events=tuple(events))
        key = (round(event.fraction, 9), frozenset(active.values()), event.rows,
               event.action, event.quantity, event.side)
        if key in seen:
            return ContinuationResult("switch_cycle", tuple(points), events=tuple(events))
        seen.add(key)
        events.append(event)
        rows = set(event.rows)
        for b in bounds:
            if b.row in rows and b.quantity == event.quantity and b.side == event.side:
                if event.action == "release":
                    del active[b.key]
                else:
                    active[b.key] = b
        base = _prepared(base_ppc, parameters, active)
        target = _prepared(target_ppc, parameters, active)
        if not _same_layout(original[0], base) or not _same_layout(original[1], target):
            return ContinuationResult("reference_lost", tuple(points), events=tuple(events))
        x, fraction = boundary[:-1].copy(), event.fraction
