"""Repeat PEGASE branch checks on both sides of the first observed turn."""
import json
from time import perf_counter

from lfcore.ac_lf import ACPowerFlowCalc
from lfcore.continuation import trace_ac_continuation
from reviews.round79.pegase import ROOT, _default_lf_parameters, load_case, interpolate, maxabs


if __name__ == "__main__":
    folder = ROOT / "ac_grid/case13659_pegase"
    params = _default_lf_parameters()
    base = load_case(folder / "model.e", params).ppc
    end = load_case(folder / "scenarios/sc1_heavy_load/model.e", params).ppc
    for name, step, factor in (("default", .08, 1.), ("half_step", .04, 1.),
                                ("wide_step", .24, 1.), ("near", .24, .64634),
                                ("past", .24, .64636)):
        target = end if factor == 1. else interpolate(base, end, factor)
        start = perf_counter()
        result = trace_ac_continuation(base, target, parameters=params, max_step=step)
        elapsed = perf_counter()-start
        row = dict(case=name, max_step=step, target=factor, status=result.status,
                   seconds=elapsed, points=len(result.points),
                   corrections=sum(p.corrections for p in result.points),
                   peak_fraction=result.peak.fraction * factor, peak_vmin=result.peak.min_voltage,
                   max_residual=max(p.residual for p in result.points))
        if name == "near":
            assert result.status == "target"
            check = ACPowerFlowCalc(target, parameters=params, result_mode="array")
            check.prepare()
            row["check"] = maxabs(check.get_f(result.solution.x.copy()))
            assert row["check"] < params.tol
        else:
            assert result.status == "fold" and result.solution is None
            assert result.points[0].tangent_fraction > 0 > result.points[-1].tangent_fraction
            assert abs(row["peak_fraction"] - .64634658) < 1.e-7
        assert row["max_residual"] < params.tol
        print(json.dumps(row), flush=True)
