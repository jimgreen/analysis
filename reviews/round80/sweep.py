"""Trace independent two-bus targets over a reverse power sweep (per unit)."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from lfcore.ac_lf import GEN_COLS, BUS_COLS
from lfcore.continuation import trace_ac_continuation
from test_round79_ac_continuation import case, PARAMS


def run(root, p0, p1, lo, hi, step):
    first, end = (case(root, power=p, pv=100) for p in (p0, p1))
    for ppc in (first, end):
        ppc["_gen_q_min"] = np.array([np.nan, lo])
        ppc["_gen_q_max"] = np.array([np.nan, hi])
    trace = trace_ac_continuation(first, end, parameters=PARAMS, enforce_q_limits=True, max_step=step)
    assert trace.status == "target", (p0, p1, lo, hi, trace.status)
    calc = trace.solution
    raw = 2.-np.sqrt(4.-p1**2)
    q = np.clip(raw, lo, hi)
    vm = np.sqrt((1.+q+np.sqrt(1.+2*q-p1**2))/2.)
    q_actual = calc.result["gen"][1, GEN_COLS["q"]]
    v_actual = calc.result["bus"][1, BUS_COLS["voltage"]]
    residual = max(abs(calc.get_f(calc.x)))
    assert abs(vm-v_actual) < 1e-7 and abs(q-q_actual) < 1e-7 and residual < PARAMS.tol
    return dict(start=p0, target=float(p1), lower=lo, upper=hi, step=step, q=float(q_actual),
                v=float(v_actual), events=len(trace.events), v_error=float(abs(vm-v_actual)),
                q_error=float(abs(q-q_actual)), residual=float(residual))


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        for p0, lo, hi in [(-.9, -.2, .1), (.9, .05, .15), (-.9, -.2, .0001)]:
            for p1 in np.linspace(-.9, .9, 37):
                print(json.dumps(run(Path(directory), p0, p1, lo, hi, .17)))
