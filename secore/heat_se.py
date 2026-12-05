"""District-heating hydraulic and thermal state estimation."""

from __future__ import annotations

from pathlib import Path
import sys


ROOT_DIR = Path(__file__).resolve().parents[1]
for path in (ROOT_DIR, ROOT_DIR / "model", ROOT_DIR / "lfcore", ROOT_DIR / "secore"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from model.heat_model import load_heat_network_from_e_file
from paths import measurement_file, model_file
from secore.fluid_se import FluidStateEstimator, run_fluid_cli


DEFAULT_CASE = model_file("heat", "heat_net_3.e")
DEFAULT_MEAS = measurement_file("heat", "heat_net_3.meas")


class HeatStateEstimator(FluidStateEstimator):
    pass


def main(argv=None) -> int:
    return run_fluid_cli(
        description="District-heating state estimation",
        estimator_cls=HeatStateEstimator,
        loader_fn=load_heat_network_from_e_file,
        default_case=DEFAULT_CASE,
        default_meas=DEFAULT_MEAS,
        argv=argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
