"""Steam-network pressure, mass-flow, and enthalpy state estimation."""

from __future__ import annotations

from pathlib import Path
import sys


ROOT_DIR = Path(__file__).resolve().parents[1]
for path in (ROOT_DIR, ROOT_DIR / "model", ROOT_DIR / "lfcore", ROOT_DIR / "secore"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from model.steam_model import load_steam_network_from_e_file
from paths import measurement_file, model_file
from secore.fluid_se import FluidStateEstimator, run_fluid_cli


DEFAULT_CASE = model_file("steam", "steam_net_5.e")
DEFAULT_MEAS = measurement_file("steam", "steam_net_5.meas")


class SteamStateEstimator(FluidStateEstimator):
    pass


def main(argv=None) -> int:
    return run_fluid_cli(
        description="Steam-network state estimation",
        estimator_cls=SteamStateEstimator,
        loader_fn=load_steam_network_from_e_file,
        default_case=DEFAULT_CASE,
        default_meas=DEFAULT_MEAS,
        argv=argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
