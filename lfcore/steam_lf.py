"""Steady-state steam-network pressure, mass-flow, and enthalpy calculation."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
for path in (ROOT_DIR, ROOT_DIR / "model", ROOT_DIR / "lfcore"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from lfcore.fluid_lf import FluidLFResult, FluidPowerFlowCalc, print_fluid_result
from model.steam_model import load_steam_network_from_e_file
from paths import model_file


DEFAULT_CASE = model_file("steam", "steam_net_5.e")


class SteamLFResult(FluidLFResult):
    pass


class SteamPowerFlowCalc(FluidPowerFlowCalc):
    result_class = SteamLFResult

    def _write_back(self) -> None:
        super()._write_back()
        net = self.network
        attenuation = self._edge_attenuation()
        ambient = float(net.medium.ambient_enthalpy)
        feedwater = float(net.medium.feedwater_enthalpy)
        edge_i_enthalpy = np.empty(len(net.edges), dtype=np.float64)
        edge_j_enthalpy = np.empty(len(net.edges), dtype=np.float64)
        for edge_pos, edge in enumerate(net.edges):
            i = int(net.edge_i[edge_pos])
            j = int(net.edge_j[edge_pos])
            factor = float(attenuation[edge_pos])
            flow_e = float(self.edge_flow[edge_pos])
            if abs(flow_e) <= 1.0e-12:
                # 零流管段无上下游输运方向，两端各取本端节点比焓以消除 0+/0- 处左右极限跳变
                i_enthalpy = self.enthalpy[i]
                j_enthalpy = self.enthalpy[j]
            elif flow_e > 0.0:
                i_enthalpy = self.enthalpy[i]
                j_enthalpy = ambient + (self.enthalpy[i] - ambient) * factor
            else:
                j_enthalpy = self.enthalpy[j]
                i_enthalpy = ambient + (self.enthalpy[j] - ambient) * factor
            edge_i_enthalpy[edge_pos] = i_enthalpy
            edge_j_enthalpy[edge_pos] = j_enthalpy
        edge_i_temperature = self._steam_temperature(edge_i_enthalpy)
        edge_j_temperature = self._steam_temperature(edge_j_enthalpy)
        # 蒸汽流量单位 t/h，比焓单位 kJ/kg：1 (t/h)*(kJ/kg) = (1000/3600) kW = (1/3.6) kW，与多能耦合方程同口径
        edge_i_heat_power = self.edge_flow * (edge_i_enthalpy - feedwater) / 3.6
        edge_j_heat_power = -self.edge_flow * (edge_j_enthalpy - feedwater) / 3.6
        edge_heat_loss = edge_i_heat_power + edge_j_heat_power
        # 当汽源/储汽设备处于反向吸汽（source_flow < 0）时，按所在节点真实比焓计算出口比焓与热功率
        if net.source_node_pos.size:
            source_node_enthalpy = self.enthalpy[net.source_node_pos]
            source_enthalpy = np.where(self.source_flow >= 0.0, net.source_enthalpy_set, source_node_enthalpy).astype(
                np.float64, copy=True
            )
            source_temperature = self._steam_temperature(source_enthalpy)
            source_heat_power = self.source_flow * (source_enthalpy - feedwater) / 3.6
        else:
            source_enthalpy = np.empty(0, dtype=np.float64)
            source_temperature = np.empty(0, dtype=np.float64)
            source_heat_power = np.empty(0, dtype=np.float64)
        if net.load_node_pos.size:
            load_enthalpy = self.enthalpy[net.load_node_pos].copy()
            load_temperature = self.temperature[net.load_node_pos].copy()
            load_flow = (
                np.asarray(self.lf_result.arrays.get("load_flow", net.load_flow_set), dtype=np.float64)
                if self.lf_result is not None
                else np.asarray(net.load_flow_set, dtype=np.float64)
            )
            load_heat_power = load_flow * (load_enthalpy - net.load_condensate_enthalpy) / 3.6
        else:
            load_enthalpy = np.empty(0, dtype=np.float64)
            load_temperature = np.empty(0, dtype=np.float64)
            load_heat_power = np.empty(0, dtype=np.float64)
        if self.lf_result is None:
            return
        self.lf_result.arrays.update(
            node_enthalpy=self.enthalpy.copy(),
            node_temperature=self.temperature.copy(),
            edge_i_enthalpy=edge_i_enthalpy,
            edge_j_enthalpy=edge_j_enthalpy,
            edge_i_temperature=edge_i_temperature,
            edge_j_temperature=edge_j_temperature,
            edge_i_heat_power=edge_i_heat_power,
            edge_j_heat_power=edge_j_heat_power,
            edge_heat_loss=edge_heat_loss,
            source_enthalpy=source_enthalpy,
            source_temperature=source_temperature,
            source_heat_power=source_heat_power,
            storage_enthalpy=source_enthalpy[net.storage_source_pos].copy(),
            storage_temperature=source_temperature[net.storage_source_pos].copy(),
            storage_heat_power=source_heat_power[net.storage_source_pos].copy(),
            load_enthalpy=load_enthalpy,
            load_temperature=load_temperature,
            load_heat_power=load_heat_power,
        )
        if self.result_mode != "full":
            return
        for pos, node in enumerate(net.nodes):
            result = self.lf_result.nodes[node.name]
            result.enthalpy = float(self.enthalpy[pos])
            result.temperature = float(self.temperature[pos])
        for edge_pos, edge in enumerate(net.edges):
            collection = (
                self.lf_result.pipes
                if edge.kind == "pipe"
                else self.lf_result.valves
                if edge.kind == "valve"
                else self.lf_result.controllers
            )
            result = collection[edge.name]
            i_enthalpy = edge_i_enthalpy[edge_pos]
            j_enthalpy = edge_j_enthalpy[edge_pos]
            result.i_enthalpy = float(i_enthalpy)
            result.j_enthalpy = float(j_enthalpy)
            result.i_temperature = float(edge_i_temperature[edge_pos])
            result.j_temperature = float(edge_j_temperature[edge_pos])
            result.i_heat_power = float(edge_i_heat_power[edge_pos])
            result.j_heat_power = float(edge_j_heat_power[edge_pos])
            result.heat_loss = float(edge_heat_loss[edge_pos])
        for source_pos, source in enumerate(net.sources):
            collection = (
                self.lf_result.storages
                if bool(net.source_is_storage[source_pos])
                else self.lf_result.sources
            )
            result = collection[source.name]
            result.enthalpy = float(source_enthalpy[source_pos])
            result.temperature = float(source_temperature[source_pos])
            result.heat_power = float(source_heat_power[source_pos])
        for load_pos, load in enumerate(net.loads):
            result = self.lf_result.loads[load.name]
            result.enthalpy = float(load_enthalpy[load_pos])
            result.temperature = float(load_temperature[load_pos])
            result.heat_power = float(load_heat_power[load_pos])


def print_steam_result(calc: SteamPowerFlowCalc, rc: int) -> None:
    print_fluid_result(calc, rc)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Steady-state steam-network load flow")
    parser.add_argument("case", nargs="?", default=str(DEFAULT_CASE))
    parser.add_argument("--tol", type=float)
    parser.add_argument("--max-iter", type=int)
    parser.add_argument("--result-mode", default="full", choices=("full", "summary", "array", "none"))
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    calc = SteamPowerFlowCalc(
        load_steam_network_from_e_file(args.case),
        tol=args.tol,
        max_iter=args.max_iter,
        result_mode=args.result_mode,
        verbose=args.verbose,
    )
    rc = calc.run()
    print_steam_result(calc, rc)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
