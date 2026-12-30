"""Isolate the injection ramp on the PEGASE case. Diagnostic only, no dispatch changes."""
import csv
import sys

import numpy as np
from scipy.sparse.linalg import splu

from scan import ROOT, HybridPowerFlowCalc, _default_lf_parameters, _read_lf_network_from_file, maxabs


def prepare(folder):
    c = HybridPowerFlowCalc(_read_lf_network_from_file(folder / "model.e"),
                            parameters=_default_lf_parameters(), verbose=False, result_mode="array")
    c.prepare()
    return c


def main():
    folder = ROOT / "ac_grid/case13659_pegase"
    base = prepare(folder)
    target = prepare(folder / "scenarios/sc1_heavy_load")
    if base.run() or base.x.shape != target.x.shape:
        raise ValueError("The base case and the target must share a solved state layout")
    x = base.x.copy()
    c = target.ac_calc

    def difference(y):
        return c.get_f(y.copy()) - base.ac_calc.get_f(y.copy())

    delta = difference(x)
    # This continuation assumes an additive change of the equations.
    np.testing.assert_allclose(difference(target.x.copy()), delta, atol=1e-9, rtol=1e-9)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["attempt", "fraction", "accepted", "newton_updates", "residual", "min_free_v", "target_residual"])
    fraction, step = 0., .2
    for attempt in range(1, 41):
        trial = min(1., fraction + step)
        y = x.copy()
        for updates in range(10):
            f, jac = c._build_newton_system(y)
            r = f - (1. - trial) * delta
            norm = maxabs(r)
            if norm < 1e-6 or norm > 50 or updates == 9:
                break
            y = y - splu(jac, permc_spec="MMD_AT_PLUS_A").solve(r)
        v = y[c.n_theta:c.n_theta + c.n_V]
        accepted = norm < 1e-6 and np.min(v) > c.min_voltage
        writer.writerow([attempt, trial, bool(accepted), updates, norm, np.min(v), maxabs(c.get_f(y.copy()))])
        if accepted:
            np.testing.assert_allclose(difference(y), delta, atol=1e-9, rtol=1e-9)
            x, fraction = y.copy(), trial
            if fraction >= 1.:
                break
            step = min(.3, step * 1.5)
        else:
            step /= 2.
            if step < 1e-4:
                break


if __name__ == "__main__":
    main()
