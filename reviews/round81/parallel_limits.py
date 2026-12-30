"""Synthetic simultaneous switching with a fixed total power ramp."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from lfcore.hybrid_continuation import trace_hybrid_continuation
from scan import maxabs, power_errors
from test_round81_hybrid_and_wls import C, PARAMS, parallel_pair


def check(root, n):
    a, b = parallel_pair(root, n)
    for p in (a, b):
        p["dcac"][:, [C["p_ac_set"], C["q_ac_set"]]] /= n
        p["_device_limits"]["dcac"] = {
            "p_ac_max": np.full(n, .035/n), "q_ac_max": np.full(n, .0283/n),
        }
    for reverse in (False, True):
        start = perf_counter()
        r = trace_hybrid_continuation(b if reverse else a, a if reverse else b,
                                      parameters=PARAMS.with_overrides(tol=1e-11),
                                      enforce_converter_limits=True, max_events=4)
        elapsed = perf_counter()-start
        assert r.status == "target", (r.status, len(r.events))
        c = r.solution
        pd, pa, qa, idc, iac = c.result["dcac"].T
        expected = [.3, .6] if reverse else [.4, .7]
        events = [e for e in r.events if e.action == ("release" if reverse else "limit")]
        assert len(events) == 2 and all(e.rows == tuple(range(n)) for e in r.events)
        err = maxabs(np.array([e.fraction for e in events])-expected)
        assert err < 5e-6
        np.testing.assert_allclose([sum(pa), sum(qa)], [.005, .001] if reverse else [.035, .0283], atol=1e-9)
        row = dict(n=n, reverse=reverse, events=len(r.events), first=events[0].fraction,
                   second=events[1].fraction, fraction_error=err, residual=maxabs(c.get_f(c.x.copy())),
                   loss=maxabs(pd+pa-c.dcac_r1*idc**2-c.dcac_r2*iac**2), seconds=elapsed)
        row.update(power_errors(c, "ac"))
        row.update(power_errors(c, "dc"))
        assert max(row[k] for k in ("loss", "ac_p", "ac_q", "dc_p", "residual")) < 1.e-8
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        for size in (1, 64, 1024):
            check(Path(tmp), size)
