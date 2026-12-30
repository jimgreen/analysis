"""Read-only AC/DC path sweep. Run from repo root with reviews/round76 on PYTHONPATH."""
from time import perf_counter
import json
import numpy as np

from lfcore.hybrid_continuation import trace_hybrid_continuation
from scan import ROOT, _read_lf_network_from_file, _default_lf_parameters, maxabs, power_errors


def sweep(case, scenario):
    record = dict(case=case.name, scenario=scenario)
    a, b = [_read_lf_network_from_file(p / "model.e").ppc
            for p in (case, case / "scenarios" / scenario)]
    record["limits"] = bool(a.get("_device_limits", {}).get("dcac"))
    t = perf_counter()
    try:
        r = trace_hybrid_continuation(a, b, parameters=_default_lf_parameters(),
                                      enforce_converter_limits=True)
    except ValueError as e:
        return dict(record, status="rejected", reason=str(e))
    record.update(status=r.status, seconds=round(perf_counter()-t, 4), points=len(r.points),
                  events=len(r.events), peak=r.peak.fraction if r.peak else None)
    if r.solution is not None:
        c = r.solution
        record.update(power_errors(c, "ac"))
        record.update(power_errors(c, "dc"))
        ports = c.result["dcac"]
        if len(ports) != c.N_dcac:
            ports = ports[c.dcac_row_pos]
        pd, pa, qa, idc, iac = ports.T
        record.update(residual=maxabs(c.get_f(c.x.copy())), converters=int(c.N_dcac),
                      loss=maxabs(pd+pa-c.dcac_r1*idc**2-c.dcac_r2*iac**2))
    return record


if __name__ == "__main__":
    for folder in sorted((ROOT / "acdc_grid").iterdir()):
        for name in ("sc1_heavy_load", "sc2_light_reverse"):
            if (folder / "scenarios" / name / "model.e").is_file():
                print(json.dumps(sweep(folder, name)), flush=True)
