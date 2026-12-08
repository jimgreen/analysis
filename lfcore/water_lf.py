"""供水管网（Water）稳态水力潮流求解器。"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT_DIR = Path(__file__).resolve().parents[1]
for path in (ROOT_DIR, ROOT_DIR / "model", ROOT_DIR / "lfcore"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from lfcore.fluid_lf import FluidLFResult, FluidPowerFlowCalc, print_fluid_result
from model.water_model import load_water_network_from_e_file


class WaterLFResult(FluidLFResult):
    """供水管网潮流计算结果。"""


class WaterPowerFlowCalc(FluidPowerFlowCalc):
    """供水管网稳态水力潮流计算器。"""

    result_class = WaterLFResult


def print_water_result(calc: WaterPowerFlowCalc, rc: int) -> None:
    """打印供水管网潮流摘要。"""
    print_fluid_result(calc, rc)


def main(argv=None) -> int:
    """命令行入口：求解指定 E-file 供水管网潮流。"""
    parser = argparse.ArgumentParser(description="Steady-state water-network load flow")
    parser.add_argument("case", help="Path to water-network E-file")
    parser.add_argument("--tol", type=float)
    parser.add_argument("--max-iter", type=int)
    parser.add_argument("--result-mode", default="full", choices=("full", "summary", "array", "none"))
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    calc = WaterPowerFlowCalc(
        load_water_network_from_e_file(args.case),
        tol=args.tol,
        max_iter=args.max_iter,
        result_mode=args.result_mode,
        verbose=args.verbose,
    )
    rc = calc.run()
    print_water_result(calc, rc)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
