"""Check the two sides of the first PEGASE fold, with independently rebuilt targets."""
import json
from time import perf_counter
from types import SimpleNamespace

from lfcore.ac_lf import ACPowerFlowCalc
from lfcore.continuation import trace_ac_continuation
from reviews.round79.pegase import ROOT, _default_lf_parameters, load_case, interpolate, maxabs, power_errors


def run():
    folder = ROOT / "ac_grid/case13659_pegase"
    params = _default_lf_parameters()
    base = load_case(folder / "model.e", params).ppc
    end = load_case(folder / "scenarios/sc1_heavy_load/model.e", params).ppc
    for step in (None, .08, .24):
        for factor in (1., .64634657, .64634659, .646346579, .646346580):
            target = end if factor == 1. else interpolate(base, end, factor)
            start = perf_counter()
            result = trace_ac_continuation(base, target, parameters=params, max_step=step)
            elapsed = perf_counter()-start
            row = dict(mode="adaptive" if step is None else "capped", max_step=step, target=factor, status=result.status, seconds=elapsed,
                       points=len(result.points), corrections=sum(p.corrections for p in result.points),
                       peak_fraction=result.peak.fraction * factor, peak_vmin=result.peak.min_voltage,
                       max_residual=max(p.residual for p in result.points))
            if result.solution is not None:
                check = ACPowerFlowCalc(target, parameters=params, result_mode="array")
                check.prepare()
                row["check"] = maxabs(check.get_f(result.solution.x.copy()))
                grid = SimpleNamespace(ac_calc=result.solution, result={"ac":result.solution.result}, N_dcac=0)
                row.update(power_errors(grid, "ac"))
                assert max(row[k] for k in ("check", "ac_p", "ac_q")) < params.tol
            row["ascending"] = [round(p.fraction * factor, 12) for p in result.points if p.tangent_fraction > 0]
            print(json.dumps(row), flush=True)
            assert result.status == ("target" if factor < .64634657965 else "fold")
            if result.solution is None:
                assert abs(row["peak_fraction"]-.64634657966) < 1.e-10
            else:
                assert result.points[-1].tangent_fraction > 0.


if __name__ == "__main__":
    run()
