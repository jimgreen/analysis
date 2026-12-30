"""Stop the slow case at entry to LM. This is a path probe, not a full convergence run."""
import time
from unittest.mock import patch

import lfcore.ac_lf as ac
from scan import ROOT, HybridPowerFlowCalc, _read_lf_network_from_file, _default_lf_parameters


class StopAtFallback(Exception):
    pass


def main():
    path = ROOT / "ac_grid/case13659_pegase/scenarios/sc1_heavy_load/model.e"
    calc = HybridPowerFlowCalc(_read_lf_network_from_file(path), parameters=_default_lf_parameters(),
                               verbose=False, result_mode="array")
    start = time.perf_counter()
    core = ac.ACPowerFlowCalc._run_newton_raphson_core

    def observe_nr(self, *args, **kwargs):
        rc = core(self, *args, **kwargs)
        print("NR", rc, "iter", self.iterations, "norm", self.normF, "reason", self.failure_reason, flush=True)
        return rc

    def stop(x, *args, **kwargs):
        print("Reached LM", len(x), "variables", kwargs["max_iter"], "iterations per start",
              round(time.perf_counter()-start, 3), "s to entry", flush=True)
        raise StopAtFallback

    with patch.object(ac.ACPowerFlowCalc, "_run_newton_raphson_core", observe_nr), patch.object(
            ac, "_run_sparse_lm_fallback", stop):
        try:
            print("Full solve without LM", calc.run())
        except StopAtFallback:
            pass


if __name__ == "__main__":
    main()
