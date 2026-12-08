"""供水管网（Water）加权最小二乘状态估计器。"""

from __future__ import annotations

from pathlib import Path
import sys


ROOT_DIR = Path(__file__).resolve().parents[1]
for path in (ROOT_DIR, ROOT_DIR / "model", ROOT_DIR / "lfcore", ROOT_DIR / "secore"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from model.water_model import load_water_network_from_e_file
from secore.fluid_se import FluidStateEstimator, run_fluid_cli


class WaterStateEstimator(FluidStateEstimator):
    """供水管网状态估计器。"""


def main(argv=None) -> int:
    """命令行入口：执行供水管网状态估计。"""
    return run_fluid_cli(
        description="Water-network state estimation",
        estimator_cls=WaterStateEstimator,
        loader_fn=load_water_network_from_e_file,
        default_case=None,
        default_meas=None,
        argv=argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
