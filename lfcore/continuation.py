"""Predictor/corrector continuation for AC and coupled AC/DC systems."""
from dataclasses import dataclass, replace
from typing import Generic, Optional, Tuple, TypeVar

import numpy as np
from scipy.sparse import bmat, csc_matrix
from scipy.sparse.linalg import splu

from .ac_lf import ACPowerFlowCalc, CTRL_PQ, GEN_COLS, LOAD_COLS
from .reactive_limits import _ReactiveMonitor, _q_bounds
from .common import isolated_lf_ppc, lf_input_signature


@dataclass(frozen=True)
class ContinuationPoint:
    fraction: float
    residual: float
    min_voltage: float
    tangent_fraction: float
    rcond_upper: float
    corrections: int


_Calc = TypeVar("_Calc")
_Event = TypeVar("_Event")


@dataclass(frozen=True)
class ContinuationResult(Generic[_Calc, _Event]):
    status: str
    points: Tuple[ContinuationPoint, ...]
    solution: Optional[_Calc] = None
    events: Tuple[_Event, ...] = ()

    @property
    def peak(self):
        return max(self.points, key=lambda p: p.fraction, default=None)


def _fixed_inputs(calc, gen_cols=GEN_COLS, load_cols=LOAD_COLS, quantities=("p", "q"), *, ramp_voltage=False):
    """Remove only constant injection terms. Preserve ZIP slopes and state order."""
    ppc = isolated_lf_ppc(calc.ppc)
    if ppc.get("gen") is not None:
        ppc["gen"][:, [gen_cols[q + "_set"] for q in quantities]] = 0.
        if ramp_voltage:
            ppc["gen"][:, gen_cols["v_set"]] = 0.
    if ppc.get("load") is not None:
        load = ppc["load"]
        for s in quantities:
            for degree in (1, 2):
                slope = load[:, load_cols[f"{s}v{degree}"]]
                slope *= load[:, load_cols[s + "base"]]
                # Reverse injections produce -0.0 on constant-power loads.
                slope[slope == 0.] = 0.
            load[:, [load_cols[s + "base"], load_cols[s + "v0"]]] = 0.
    return lf_input_signature(ppc)


def _norm(x):
    return float(np.max(np.abs(x), initial=0.))


def _bordered_step(jac, delta, plane, rhs, offset):
    """Solve J dx + delta dl = rhs, plane.T [dx, dl] = offset.

    Eliminate the border with a single sparse factorization at regular points.
    The augmented system can still be nonsingular at a simple fold of J.
    """
    try:
        lu = splu(jac, permc_spec="COLAMD")
        v = lu.solve(-delta)
        u = lu.solve(rhs) if np.any(rhs) else np.zeros_like(v)
        denominator = float(plane[-1] + plane[:-1] @ v)
        dl = float(offset - plane[:-1] @ u) / denominator
        step = np.r_[u + dl * v, dl]
        error = jac @ step[:-1] + delta * dl - rhs
        if (np.all(np.isfinite(step)) and _norm(error) <= 1e-9 * max(1., _norm(rhs))
                and abs(plane @ step - offset) <= 1e-9 * max(1., abs(offset))):
            return step
    except (RuntimeError, ArithmeticError):
        pass
    aug = bmat([[jac, csc_matrix(delta[:, None])],
                [csc_matrix(plane[None, :-1]), csc_matrix(plane[-1:].reshape(1, 1))]], format="csc")
    b = np.r_[rhs, offset]
    step = splu(aug, permc_spec="COLAMD").solve(b)
    if not np.all(np.isfinite(step)) or not _norm(aug @ step - b) <= 1e-8 * max(1., _norm(b)):
        raise ArithmeticError("inaccurate bordered solve")
    return step


def _validate_steps(max_steps, max_step, max_events):
    if (not isinstance(max_steps, int) or isinstance(max_steps, bool) or max_steps < 1
            or not np.isfinite(max_step) or max_step <= 0):
        raise ValueError("max_steps and max_step must be positive")
    if not isinstance(max_events, int) or isinstance(max_events, bool) or max_events < 0:
        raise ValueError("max_events must be a nonnegative integer")


def trace_ac_continuation(base_ppc, target_ppc, *, parameters=None, max_steps=80, max_step=None,
                          enforce_q_limits=False, max_events=40):
    """Follow a solved AC branch to the target or its first observed turning point.

    Both inputs are ac_ppc_v1 snapshots. The parameter interpolates constant
    injections with fixed reference angles and topology. With enforce_q_limits,
    locate PV saturation and release before continuing in the new mode.
    Omit max_step for curvature-based adaptation. With active monitoring
    keep the conservative 0.08 cap unless the caller specifies one.
    Only status 'target' publishes a solution. A fold describes this branch
    and says nothing about disconnected roots. No caller-owned tables change.
    """
    _validate_steps(max_steps, .08 if max_step is None else max_step, max_events)

    def prepared(ppc, active):
        calc = ACPowerFlowCalc(ppc, parameters=parameters, result_mode="array")
        for row, (q, _, _) in active.items():
            calc.ppc["gen"][row, GEN_COLS["control_type"]] = CTRL_PQ
            calc.ppc["gen"][row, GEN_COLS["q_set"]] = q
        calc.prepare()
        return calc

    active = {}
    base = prepared(base_ppc, active)
    target = prepared(target_ppc, active)
    if (base.ppc.get("base") != target.ppc.get("base") or _fixed_inputs(base) != _fixed_inputs(target)
            or not np.array_equal(base.theta_unknown, target.theta_unknown)
            or not np.array_equal(base.V_unknown, target.V_unknown)
            or base.x.shape != target.x.shape):
        raise ValueError("AC continuation requires identical network, controls and voltage-dependent terms")
    if base.run() != 0:
        return ContinuationResult("base_failed", ())
    x = base.x.copy()
    fraction = 0.
    steps = iter(range(max_steps))
    points, events = [], []
    if enforce_q_limits:
        lower, upper = _q_bounds(base)
        enforce_q_limits = bool(np.isfinite(lower).any() or np.isfinite(upper).any())
    seen = set()
    while True:
        monitor = _ReactiveMonitor(base, target, x, active) if enforce_q_limits else None
        result = _trace_segment(base, target, x, fraction, steps, max_step, points, monitor)
        if isinstance(result, ContinuationResult):
            return replace(result, events=tuple(events))
        event, boundary = result
        if event.action == "fixed":
            return ContinuationResult("fixed_limit_violation", tuple(points), events=tuple(events + [event]))
        if len(events) >= max_events:
            return ContinuationResult("event_limit", tuple(points), events=tuple(events))
        key = (round(event.fraction, 10), tuple(sorted(active)), event.rows, event.action, event.side)
        if key in seen:
            return ContinuationResult("switch_cycle", tuple(points), events=tuple(events))
        seen.add(key)
        events.append(event)
        monitor.apply(event)
        fraction = event.fraction
        previous = target
        base = prepared(base_ppc, active)
        target = prepared(target_ppc, active)
        # Switching creates or removes voltage unknowns. Copy physical
        # states, never positional slices across different equation layouts.
        theta, voltage, _, _ = previous._extract_state_vars(boundary[:-1], update_cache=False)
        x = target.x.copy()
        x[:target.n_theta] = theta[target.theta_unknown]
        x[target.n_theta:target.base_phi_re] = voltage[target.V_unknown]
        x[target.base_phi_re:] = boundary[previous.base_phi_re:-1]


def _trace_segment(base, target, x, fraction, steps, max_step, points, monitor, *, hybrid=False, ramp=None):
    """Follow one control mode until the next event, target or first fold."""
    delta = target.get_f(x) - base.get_f(x) if ramp is None else ramp.additive_change(base, x)
    tol = min(target.tol, 1e-8)
    # Zero-edge potentials are auxiliary variables, not voltage coordinates.
    # Include them in every equation, but not in the arclength metric.
    ac = target.ac_calc if hybrid else target
    ac_size = target.ac_size if hybrid else x.size
    n = ac.n_theta + ac.n_V
    voltage = slice(ac.n_theta, n)
    if hybrid:
        dc_end = ac_size + target.dc_calc.N
        voltage = np.r_[ac.n_theta:n, ac_size:dc_end]

    def plane_for(t):
        plane = t.copy()
        plane[n:ac_size] = 0.
        if hybrid:
            plane[dc_end:target.dcac_start] = 0.
        return plane

    def correct(pred, plane, radius, *, refine=False, tangent_plane=None):
        y = pred.copy()
        previous_error = np.inf
        for i in range(10):
            if (not np.isfinite(y).all() or np.any(y[voltage] <= target.min_voltage)
                    or np.linalg.norm(plane_for(y-pred)) > radius):
                return None
            if ramp is None:
                f, j = target._build_newton_system(y[:-1])
                derivative = delta
            else:
                f, j, derivative = ramp.system(y[:-1], y[-1], delta)
            r = f - (1. - y[-1]) * delta
            gap = float(plane @ (pred-y))
            if not np.all(np.isfinite(r)):
                return None
            # A chord close to the fold can already satisfy the ordinary
            # tolerance while its lambda still underestimates the maximum.
            threshold = min(tol, 1e-11) if refine and i == 0 else tol
            error = _norm(r)
            # Near the target a tolerance-sized error can move the apparent
            # fold across lambda=1. Polish while Newton still makes progress,
            # allowing for a higher arithmetic floor on large networks.
            if (abs(1. - y[-1]) < 32.*tol and i < 8
                    and (i < 2 or error < .75*previous_error)):
                threshold = min(threshold, 64.*np.finfo(float).eps)
            previous_error = error
            if error < threshold and abs(gap) < tol:
                direction = plane if tangent_plane is None else tangent_plane
                tangent = _bordered_step(j, derivative, direction, np.zeros_like(r), 1.)
                tangent /= np.linalg.norm(plane_for(tangent))
                if not np.all(np.isfinite(tangent)):
                    return None
                # ||Jv|| / (||J|| ||v||) bounds 1/cond_inf(J) from above.
                v = tangent[:-1]
                scale = _norm(np.asarray(abs(j).sum(axis=1))) * _norm(v)
                bound = _norm(j @ v) / scale if scale else 1.
                vm = ac._extract_state_vars(y[:ac_size], update_cache=False)[1]
                if ramp is not None:
                    vm = ramp.voltages(vm, y[-1])
                if hybrid:
                    vm = np.r_[vm, y[ac_size:dc_end]]
                point = ContinuationPoint(float(y[-1]), _norm(r), float(np.min(vm, initial=np.inf)),
                                          float(tangent[-1]), bound, i)
                return y, tangent, point
            y += _bordered_step(j, derivative, plane, -r, gap)
        return None

    fixed = np.zeros(x.size + 1)
    fixed[-1] = 1.

    def check_segment(left, right):
        if monitor is None:
            return None
        chord = plane_for(right-left)
        length = np.linalg.norm(chord)
        end = monitor.margins(right)
        event = monitor.event(right, end)
        if length > 1e-7:
            # A regulator can leave and re-enter its limit within one step.
            # Probe the midpoint and a predicted turning point of the margin.
            mid = correct(.5*(left+right), chord/length, .5*length)
            if mid is None:
                return ContinuationResult("correction_failed", tuple(points))
            middle = monitor.margins(mid[0])
            hit = monitor.event(mid[0], middle)
            if hit is not None:
                right, event = mid[0], hit
            elif event is None:
                alpha = monitor.interior_peak(monitor.margins(left), middle, end)
                if alpha is not None:
                    trial = correct(left+alpha*(right-left), chord/length, .5*length)
                    if trial is None:
                        return ContinuationResult("correction_failed", tuple(points))
                    right, event = trial[0], monitor.event(trial[0])
            elif not hybrid:
                left = mid[0]
        if event is None:
            return None
        # Locate the first change on this ascending arc, using corrected
        # states rather than linearly interpolating Q or V across a fold.
        for _ in range(36):
            chord = plane_for(right-left)
            length = np.linalg.norm(chord)
            if length <= 1e-10:
                break
            mid = correct(.5*(left+right), chord/length, .5*length, refine=hybrid)
            if mid is None:
                return ContinuationResult("correction_failed", tuple(points))
            candidate = monitor.event(mid[0], locating=event) if hybrid else monitor.event(mid[0])
            if candidate is None:
                left = mid[0]
            else:
                right, event = mid[0], candidate
        return event, right

    def publish(left, y, point):
        transition = check_segment(left, y)
        if transition is not None:
            return transition
        target.x = y[:-1].copy()
        if target.run() != 0:
            return ContinuationResult("target_failed", tuple(points))
        residual = _norm(target.get_f(target.x))
        if not residual < target.tol:
            return ContinuationResult("target_failed", tuple(points))
        if monitor is not None:
            final = np.r_[target.x, 1.]
            event = monitor.event(final)
            if event is not None:
                return event, final
        points.append(ContinuationPoint(1., residual, point.min_voltage, point.tangent_fraction,
                                        point.rcond_upper, point.corrections))
        return ContinuationResult("target", tuple(points), target)

    def finish(left, right, sample):
        # A corrected point exactly at the target already has a tangent.
        # Recomputing it with lambda fixed can be singular at the fold.
        if (abs(right[-1] - 1.) <= 512.*np.finfo(float).eps
                and _norm(target.get_f(right[:-1])) < tol):
            at_target = right.copy()
            at_target[-1] = 1.
            return publish(left, at_target, sample)
        # Interpolate a seed on the increasing branch, then require lambda=1
        # exactly and check the original target equations before publication.
        ratio = (1. - left[-1]) / (right[-1] - left[-1])
        guess = left + ratio * (right - left)
        guess[-1] = 1.
        # Fix lambda for the endpoint correction only. Near a fold the
        # derivative dx/dlambda can overflow the linear residual tolerance
        # even at a converged root. Normalize along the incoming arc instead.
        chord = plane_for(right-left)
        root = correct(guess, fixed, np.inf, tangent_plane=chord/np.linalg.norm(chord))
        if root is None:
            return ContinuationResult("target_failed", tuple(points))
        return publish(left, root[0], root[2])

    try:
        start = correct(np.r_[x, fraction], fixed, np.inf)
        if start is None:
            return ContinuationResult("base_failed", ())
        z, t, point = start
        if monitor is not None:
            event = monitor.event(z)
            if event is not None:
                return event, z
        points.append(point)
        if fraction >= 1.:
            points.pop()
            return publish(z, z, point)
        if not np.any(delta) and monitor is None and ramp is None:
            return publish(z, z, point)
        adaptive = max_step is None and monitor is None
        cap = (.40 if adaptive else .08) if max_step is None else max_step
        step = .08 / _norm(plane_for(t)) if adaptive else np.inf
        for _ in steps:
            plane = plane_for(t)
            step = min(step, cap / _norm(plane))
            for _ in range(12):
                candidate = correct(z + step*t, plane, .5*step)
                if candidate is not None:
                    if not adaptive or step * _norm(plane) <= .08:
                        break
                    # A large tangent rotation can hide the first turning
                    # point. Retry the same predictor before accepting it.
                    if np.linalg.norm(plane_for(candidate[1]-t)) <= .5:
                        break
                    candidate = None
                step *= .5
            if candidate is None:
                return ContinuationResult("correction_failed", tuple(points))
            y, tangent, point = candidate
            if tangent[-1] <= 0.:
                # Refine using sections perpendicular to the local chord.
                # Never bisect in lambda, which is not monotone at the fold.
                left, right = z, y
                descending = [point]
                for _ in range(18):
                    chord = plane_for(right-left)
                    length = np.linalg.norm(chord)
                    up = points[-1].tangent_fraction
                    down = descending[-1].tangent_fraction
                    close = max(left[-1], right[-1]) > 1. - 32.*tol
                    if length <= 1e-7 or length * max(up, -down) <= (1e-13 if close else 1e-11):
                        break
                    # Bracket the zero of d(lambda)/ds. Keep a margin on
                    # both sides, falling back to bisection on a curved arc.
                    alpha = min(.92, max(.08, up / (up-down)))
                    mid = correct(left+alpha*(right-left), chord/length, .5*length, refine=True)
                    if mid is None:
                        mid = correct(.5*(left+right), chord/length, .5*length)
                    if mid is None:
                        return ContinuationResult("correction_failed", tuple(points))
                    if mid[1][-1] > 0.:
                        if mid[0][-1] >= 1.:
                            return finish(left, mid[0], mid[2])
                        transition = check_segment(left, mid[0])
                        if transition is not None:
                            return transition
                        points.append(mid[2])
                        left = mid[0]
                    else:
                        descending.append(mid[2])
                        right = mid[0]
                if right[-1] >= 1.:
                    return finish(left, right, descending[-1])
                # At an endpoint exactly on the fold, roundoff may leave both
                # sides slightly below 1. Test the original equations directly.
                for near, sample in ((left, points[-1]), (right, descending[-1])):
                    if 1. - near[-1] <= 512.*np.finfo(float).eps and _norm(target.get_f(near[:-1])) < tol:
                        at_target = near.copy()
                        at_target[-1] = 1.
                        return publish(left, at_target, sample)
                points.extend(reversed(descending))
                return ContinuationResult("fold", tuple(points))
            if y[-1] >= 1.:
                return finish(z, y, point)
            transition = check_segment(z, y)
            if transition is not None:
                return transition
            points.append(point)
            if adaptive:
                # Scale the next arclength by the observed tangent change.
                # Near a simple fold aim just beyond d(lambda)/ds = 0, so
                # refinement sees both signs rather than approaching forever.
                turn = np.linalg.norm(plane_for(tangent-t))
                growth = min(2., max(.5, .12 / max(turn, 1.e-12)))
                if point.corrections > 3:
                    growth = min(growth, .75)
                drop = t[-1] - tangent[-1]
                if drop > 0.:
                    growth = min(growth, max(.125, 1.1*tangent[-1]/drop))
                step *= growth
            else:
                step *= 1.35 if point.corrections <= 3 else .75
            z, t = y, tangent
        return ContinuationResult("step_limit", tuple(points))
    except (RuntimeError, ArithmeticError):
        return ContinuationResult("linear_solve_failed", tuple(points))
