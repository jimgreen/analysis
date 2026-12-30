"""Reproduce the offline continuation runs and independently check the target solution."""
from dataclasses import asdict
import json
import time
from types import SimpleNamespace

import numpy as np

from lfcore.ac_lf import ACPowerFlowCalc
from lfcore.common import isolated_lf_ppc, lf_input_signature
from lfcore.continuation import trace_ac_continuation
from model.ac_array_model import GEN_COLS, LOAD_COLS
from scan import (ROOT, HybridPowerFlowCalc, _default_lf_parameters,
                  _read_lf_network_from_file, maxabs, power_errors)


def load_case(path, params):
    calc = HybridPowerFlowCalc(_read_lf_network_from_file(path), parameters=params, result_mode="array")
    calc.prepare()
    return calc.ac_calc


def interpolate(base, heavy, fraction):
    result = isolated_lf_ppc(base)
    for table, col in (("gen", GEN_COLS["p_set"]), ("load", LOAD_COLS["pv0"]), ("load", LOAD_COLS["qv0"])):
        first = base[table][:, col]
        result[table][:, col] = first + (heavy[table][:, col] - first) * fraction
    return result


def main():
    folder = ROOT / "ac_grid/case13659_pegase"
    defaults = _default_lf_parameters()
    base = load_case(folder / "model.e", defaults)
    heavy = load_case(folder / "scenarios/sc1_heavy_load/model.e", defaults)
    assert not (np.isfinite(heavy.ppc_gen_q_min) | np.isfinite(heavy.ppc_gen_q_max)).any()
    initial = [lf_input_signature(c.ppc) for c in (base, heavy)]
    assert lf_input_signature(interpolate(base.ppc, heavy.ppc, 1.)) == initial[1]
    for name, fraction, step, threshold in (
        ("default", 1., .08, defaults.zero_impedance_threshold),
        ("half_step", 1., .04, defaults.zero_impedance_threshold),
        ("lower_threshold", 1., .08, 1e-7),
        ("near_fold", .64634, .08, defaults.zero_impedance_threshold),
        ("past_fold", .64636, .08, defaults.zero_impedance_threshold),
    ):
        params = defaults.with_overrides(zero_impedance_threshold=threshold)
        target = heavy.ppc if fraction == 1. else interpolate(base.ppc, heavy.ppc, fraction)
        start = time.perf_counter()
        trace = trace_ac_continuation(base.ppc, target, parameters=params, max_step=step)
        row = dict(case=name, target=fraction, max_step=step, threshold=threshold,
                   seconds=time.perf_counter()-start, status=trace.status, points=len(trace.points),
                   peak_fraction=fraction*trace.peak.fraction, peak_vmin=trace.peak.min_voltage,
                   rcond_upper=trace.peak.rcond_upper, max_residual=max(p.residual for p in trace.points))
        if name == "near_fold":
            assert trace.status == "target"
            calc = trace.solution
            check = ACPowerFlowCalc(target, parameters=params, result_mode="array")
            check.prepare()
            row["check"] = maxabs(check.get_f(calc.x.copy()))
            grid = SimpleNamespace(ac_calc=calc, result={"ac":calc.result}, N_dcac=0)
            errors = power_errors(grid, "ac")
            row.update(p_error=errors["ac_p"], q_error=errors["ac_q"])
            assert max(row[k] for k in ("check", "p_error", "q_error")) < params.tol
        else:
            assert trace.status == "fold" and trace.solution is None
            assert trace.points[0].tangent_fraction > 0 > trace.points[-1].tangent_fraction
        assert row["max_residual"] < params.tol
        assert initial == [lf_input_signature(c.ppc) for c in (base, heavy)]
        print(json.dumps(dict(summary=row, path=[asdict(p) for p in trace.points])), flush=True)


if __name__ == "__main__":
    main()
