"""Hydrogen-network state estimation (historical module name: hydro)."""

from __future__ import annotations

from pathlib import Path
import sys


ROOT_DIR = Path(__file__).resolve().parents[1]
for path in (ROOT_DIR, ROOT_DIR / "model", ROOT_DIR / "lfcore", ROOT_DIR / "secore"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from model.hydro_model import load_hydro_network_from_e_file
from paths import measurement_file, model_file
from secore.fluid_se import FluidStateEstimator, run_fluid_cli


DEFAULT_CASE = model_file("hydro", "hydro_net_3.e")
DEFAULT_MEAS = measurement_file("hydro", "hydro_net_3.meas")


class HydroStateEstimator(FluidStateEstimator):
    pass


def main(argv=None) -> int:
    return run_fluid_cli(
        description="Hydrogen-network state estimation",
        estimator_cls=HydroStateEstimator,
        loader_fn=load_hydro_network_from_e_file,
        default_case=DEFAULT_CASE,
        default_meas=DEFAULT_MEAS,
        argv=argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
