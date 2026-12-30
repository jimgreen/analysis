"""Verify a changing active limit against ordinary fixed-mode solves."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from scipy.optimize import brentq
from lfcore.hybrid_lf import HybridPowerFlowCalc, _build_lf_network_from_hybrid_ppc
from lfcore.hybrid_continuation import trace_hybrid_continuation
from test_round81_hybrid_and_wls import PARAMS, pair, C


def check(root):
    a, b = pair(root, {"p_ac_max": .04, "p_dc_min": -.03998})

    def margin(fraction, fixed):
        point = deepcopy(a)
        row = point["dcac"][0]
        row[C["p_ac_set"]] = .04 if fixed else .005 + .075*fraction
        row[C["q_ac_set"]] = .001 + .039*fraction
        calc = HybridPowerFlowCalc(_build_lf_network_from_hybrid_ppc(point), result_mode="array",
                                   parameters=PARAMS.with_overrides(tol=1e-12))
        assert calc.run() == 0
        return calc.result["dcac"][0, 0] + .03998

    initial = brentq(margin, 0., 1., args=(False,))
    transfer = brentq(margin, initial, 1., args=(True,))
    for step in (.04, .08, .24):
        for rev in (False, True):
            trace = trace_hybrid_continuation(b if rev else a, a if rev else b, parameters=PARAMS,
                                              max_step=step, enforce_converter_limits=True)
            assert trace.status == "target"
            endpoint = trace.solution
            action = "release" if rev else "limit"
            first, = [q for q in trace.events if q.action == action and q.quantity == "p_dc"]
            switch, = [q for q in trace.events if q.action == "transfer"]
            change = 1.-switch.fraction if rev else switch.fraction
            start = 1.-first.fraction if rev else first.fraction
            error = max(abs(start-initial), abs(change-transfer))
            pd, pa, qa, idc, iac = endpoint.result["dcac"][0]
            loss_error = abs(pd+pa-endpoint.dcac_r1[0]*idc**2-endpoint.dcac_r2[0]*iac**2)
            assert pd >= -.03998-1e-9 and pa <= .04+1e-9 and loss_error <= 1e-9
            print(json.dumps(dict(step=step, reverse=rev, initial=start, initial_check=initial,
                                  transfer=change, transfer_check=transfer, error=error,
                                  p_ac=pa, p_dc=pd, q_ac=qa, loss_error=loss_error)), flush=True)
            assert error < 5e-6


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        check(Path(tmp))
