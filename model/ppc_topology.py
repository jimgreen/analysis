"""Shared E-file to PPC loaders with precomputed topology arrays."""

import hashlib
from pathlib import Path
from typing import Dict

import numpy as np

from efile_read import _read_efile_rows
from model import topology as network_topology
from model.ac_array_model import (
    ACAC_COLS as AC_ACAC_COLS,
    BRANCH_COLS as AC_BRANCH_COLS,
    BREAK_COLS as AC_BREAK_COLS,
    BUS_COLS as AC_BUS_COLS,
    CTRL_SLACK as AC_CTRL_SLACK,
    GEN_COLS as AC_GEN_COLS,
    LOAD_COLS as AC_LOAD_COLS,
    SHUNT_COLS as AC_SHUNT_COLS,
    SWITCH_COLS as AC_SWITCH_COLS,
    THREE_WINDING_TRANSFORMER_COLS as AC_THREE_WINDING_TRANSFORMER_COLS,
    TRANSFORMER_COLS as AC_TRANSFORMER_COLS,
    ZERO_BRANCH_COLS as AC_ZERO_BRANCH_COLS,
    build_ac_ppc_from_efile_rows,
    ensure_ac_ppc_gen_columns,
)
from model.dc_array_model import (
    BRANCH_COLS as DC_BRANCH_COLS,
    BREAK_COLS as DC_BREAK_COLS,
    BUS_COLS as DC_BUS_COLS,
    DCDC_COLS as DC_DCDC_COLS,
    CTRL_V as DC_CTRL_V,
    GEN_COLS as DC_GEN_COLS,
    LOAD_COLS as DC_LOAD_COLS,
    SWITCH_COLS as DC_SWITCH_COLS,
    ZERO_BRANCH_COLS as DC_ZERO_BRANCH_COLS,
    build_dc_ppc_from_efile_rows,
)
from model.hybrid_array_model import (
    DCAC_AC_CONTROL_CODE,
    DCAC_COLS,
    DCAC_DC_CONTROL_CODE,
    build_hybrid_ppc_only_from_efile_rows,
)


_HYBRID_DCAC_AC_REFERENCE_STATE_KEY = "_hybrid_dcac_ac_reference_state"
_HYBRID_DCAC_DC_REFERENCE_STATE_KEY = "_hybrid_dcac_dc_reference_state"


def _update_signature_table(digest, ppc: Dict, key: str, columns) -> None:
    raw = ppc.get(key)
    if raw is None:
        digest.update(key.encode("ascii"))
        digest.update(b"\x00")
        return
    table = raw if isinstance(raw, np.ndarray) and raw.dtype == np.float64 else np.asarray(raw, dtype=np.float64)
    digest.update(key.encode("ascii"))
    digest.update(np.asarray(table.shape, dtype=np.int64))
    if table.ndim == 2 and table.size:
        values = np.ascontiguousarray(table[:, columns])
        digest.update(values)


def _update_signature_array(digest, ppc: Dict, key: str, dtype) -> None:
    raw = ppc.get(key)
    if raw is None:
        digest.update(key.encode("ascii"))
        digest.update(b"\x00")
        return
    values = np.ascontiguousarray(raw if isinstance(raw, np.ndarray) and raw.dtype == dtype else np.asarray(raw, dtype=dtype))
    digest.update(key.encode("ascii"))
    digest.update(np.asarray(values.shape, dtype=np.int64))
    digest.update(values)


def _ac_topology_signature(ppc: Dict) -> bytes:
    digest = hashlib.blake2b(digest_size=16)
    _update_signature_table(
        digest,
        ppc,
        "gen",
        [
            AC_GEN_COLS["idx"],
            AC_GEN_COLS["node"],
            AC_GEN_COLS["control_type"],
            AC_GEN_COLS["p_set"],
            AC_GEN_COLS["alpha"],
            AC_GEN_COLS["run_stat"],
            AC_GEN_COLS["p_max"],
        ],
    )
    _update_signature_table(digest, ppc, "bus", [AC_BUS_COLS["idx"], AC_BUS_COLS["run_stat"]])
    _update_signature_table(
        digest,
        ppc,
        "load",
        [AC_LOAD_COLS["node"], AC_LOAD_COLS["run_stat"]],
    )
    _update_signature_table(
        digest,
        ppc,
        "shunt",
        [AC_SHUNT_COLS["node"], AC_SHUNT_COLS["run_stat"]],
    )
    _update_signature_table(
        digest,
        ppc,
        "branch",
        [AC_BRANCH_COLS["i_node"], AC_BRANCH_COLS["j_node"], AC_BRANCH_COLS["run_stat"]],
    )
    _update_signature_table(
        digest,
        ppc,
        "transformer",
        [AC_TRANSFORMER_COLS["i_node"], AC_TRANSFORMER_COLS["j_node"], AC_TRANSFORMER_COLS["run_stat"]],
    )
    _update_signature_table(
        digest,
        ppc,
        "three_winding_transformer",
        [
            AC_THREE_WINDING_TRANSFORMER_COLS["i_node"],
            AC_THREE_WINDING_TRANSFORMER_COLS["j_node"],
            AC_THREE_WINDING_TRANSFORMER_COLS["k_node"],
            AC_THREE_WINDING_TRANSFORMER_COLS["run_stat"],
        ],
    )
    _update_signature_table(
        digest,
        ppc,
        "zero_branch",
        [AC_ZERO_BRANCH_COLS["i_node"], AC_ZERO_BRANCH_COLS["j_node"], AC_ZERO_BRANCH_COLS["run_stat"]],
    )
    for key, columns in (
        (
            "switch",
            [
                AC_SWITCH_COLS["i_node"],
                AC_SWITCH_COLS["j_node"],
                AC_SWITCH_COLS["closed_status"],
                AC_SWITCH_COLS["closed_status_set"],
                AC_SWITCH_COLS["run_stat"],
            ],
        ),
        (
            "break",
            [
                AC_BREAK_COLS["i_node"],
                AC_BREAK_COLS["j_node"],
                AC_BREAK_COLS["closed_status"],
                AC_BREAK_COLS["closed_status_set"],
                AC_BREAK_COLS["run_stat"],
            ],
        ),
        (
            "acac",
            [
                AC_ACAC_COLS["i_node"],
                AC_ACAC_COLS["j_node"],
                AC_ACAC_COLS["i_control_type"],
                AC_ACAC_COLS["j_control_type"],
                AC_ACAC_COLS["run_stat"],
            ],
        ),
    ):
        _update_signature_table(digest, ppc, key, columns)
    _update_signature_array(
        digest,
        ppc,
        "_external_angle_reference_node_ids",
        np.int64,
    )
    _update_signature_array(
        digest,
        ppc,
        network_topology.HYBRID_DCAC_AC_REFERENCE_NODE_IDS_KEY,
        np.int64,
    )
    _update_signature_array(
        digest,
        ppc,
        network_topology.HYBRID_DCAC_AC_REFERENCE_VALUES_KEY,
        np.float64,
    )
    digest.update(bytes((bool(ppc.get("_defer_operational_island_filter", False)),)))
    return digest.digest()


def _dc_topology_signature(ppc: Dict) -> bytes:
    digest = hashlib.blake2b(digest_size=16)
    _update_signature_table(
        digest,
        ppc,
        "gen",
        [
            DC_GEN_COLS["idx"],
            DC_GEN_COLS["node"],
            DC_GEN_COLS["control_type"],
            DC_GEN_COLS["run_stat"],
        ],
    )
    _update_signature_table(digest, ppc, "bus", [DC_BUS_COLS["idx"], DC_BUS_COLS["run_stat"]])
    _update_signature_table(
        digest,
        ppc,
        "load",
        [DC_LOAD_COLS["node"], DC_LOAD_COLS["run_stat"]],
    )
    _update_signature_table(
        digest,
        ppc,
        "branch",
        [DC_BRANCH_COLS["i_node"], DC_BRANCH_COLS["j_node"], DC_BRANCH_COLS["run_stat"]],
    )
    _update_signature_table(
        digest,
        ppc,
        "zero_branch",
        [
            DC_ZERO_BRANCH_COLS["i_node"],
            DC_ZERO_BRANCH_COLS["j_node"],
            DC_ZERO_BRANCH_COLS["run_stat"],
        ],
    )
    for key, columns in (
        (
            "switch",
            [
                DC_SWITCH_COLS["i_node"],
                DC_SWITCH_COLS["j_node"],
                DC_SWITCH_COLS["closed_status"],
                DC_SWITCH_COLS["closed_status_set"],
                DC_SWITCH_COLS["run_stat"],
            ],
        ),
        (
            "break",
            [
                DC_BREAK_COLS["i_node"],
                DC_BREAK_COLS["j_node"],
                DC_BREAK_COLS["closed_status"],
                DC_BREAK_COLS["closed_status_set"],
                DC_BREAK_COLS["run_stat"],
            ],
        ),
        (
            "dcdc",
            [
                DC_DCDC_COLS["i_node"],
                DC_DCDC_COLS["j_node"],
                DC_DCDC_COLS["i_control_type"],
                DC_DCDC_COLS["j_control_type"],
                DC_DCDC_COLS["run_stat"],
            ],
        ),
    ):
        _update_signature_table(digest, ppc, key, columns)
    _update_signature_array(
        digest,
        ppc,
        "_external_voltage_reference_node_ids",
        np.int64,
    )
    _update_signature_array(
        digest,
        ppc,
        network_topology.HYBRID_DCAC_DC_REFERENCE_NODE_IDS_KEY,
        np.int64,
    )
    _update_signature_array(
        digest,
        ppc,
        network_topology.HYBRID_DCAC_DC_REFERENCE_VALUES_KEY,
        np.float64,
    )
    digest.update(bytes((bool(ppc.get("_defer_operational_island_filter", False)),)))
    return digest.digest()


def _hybrid_converter_topology_signature(ppc: Dict) -> bytes:
    digest = hashlib.blake2b(digest_size=16)
    _update_signature_table(
        digest,
        ppc,
        "dcac",
        [
            DCAC_COLS["ac_node"],
            DCAC_COLS["dc_node"],
            DCAC_COLS["ac_control_type"],
            DCAC_COLS["dc_control_type"],
            DCAC_COLS["run_stat"],
        ],
    )
    return digest.digest()


def _ensure_ac_ppc_topology_with_signature(ppc: Dict, signature: bytes) -> Dict:
    if ppc.get("_topology_arrays") is None or ppc.get("_ac_topology_signature") != signature:
        ppc.pop("_topology_input", None)
        ppc["_topology_arrays"] = network_topology.prepare_ac_topology_ppc(ppc)
        ppc["_ac_topology_signature"] = signature
    return ppc


def ensure_ac_ppc_topology(ppc: Dict) -> Dict:
    """Attach AC PPC topology arrays when they are not already present."""
    ensure_ac_ppc_gen_columns(ppc)
    return _ensure_ac_ppc_topology_with_signature(ppc, _ac_topology_signature(ppc))


def _ensure_dc_ppc_topology_with_signature(ppc: Dict, signature: bytes) -> Dict:
    if ppc.get("_topology_arrays") is None or ppc.get("_dc_topology_signature") != signature:
        ppc.pop("_topology_input", None)
        ppc["_topology_arrays"] = network_topology.prepare_dc_topology_ppc(ppc)
        ppc["_dc_topology_signature"] = signature
    return ppc


def ensure_dc_ppc_topology(ppc: Dict) -> Dict:
    """Attach DC PPC topology arrays when they are not already present."""
    return _ensure_dc_ppc_topology_with_signature(ppc, _dc_topology_signature(ppc))


def ensure_hybrid_ppc_topology(ppc: Dict) -> Dict:
    """Attach AC/DC topology arrays to a hybrid PPC dictionary."""
    ac_ppc = ppc.get("ac")
    dc_ppc = ppc.get("dc")
    hybrid_signature = _hybrid_converter_topology_signature(ppc)
    rebuild_both = ppc.get("_hybrid_converter_topology_signature") != hybrid_signature
    if rebuild_both:
        ppc["_hybrid_converter_topology_signature"] = hybrid_signature
    prev_ac_defer = (
        ("_defer_operational_island_filter" in ac_ppc, ac_ppc.get("_defer_operational_island_filter"))
        if ac_ppc is not None
        else None
    )
    prev_dc_defer = (
        ("_defer_operational_island_filter" in dc_ppc, dc_ppc.get("_defer_operational_island_filter"))
        if dc_ppc is not None
        else None
    )
    try:
        if ac_ppc is not None:
            ensure_ac_ppc_gen_columns(ac_ppc)
        if dc_ppc is not None:
            _attach_hybrid_dc_reference_nodes(ppc)
        if ac_ppc is not None:
            _attach_hybrid_ac_reference_nodes(ppc)
        # 在置入临时 _defer_operational_island_filter 之前计算稳态缓存签名，避免与退出 finally 复原后的签名失配导致每次全量重建
        ac_steady_sig = _ac_topology_signature(ac_ppc) if ac_ppc is not None else None
        dc_steady_sig = _dc_topology_signature(dc_ppc) if dc_ppc is not None else None
        if ac_ppc is not None:
            rebuild_both = rebuild_both or (
                ac_ppc.get("_topology_arrays") is None
                or ac_ppc.get("_ac_topology_signature") != ac_steady_sig
            )
        if dc_ppc is not None:
            rebuild_both = rebuild_both or (
                dc_ppc.get("_topology_arrays") is None
                or dc_ppc.get("_dc_topology_signature") != dc_steady_sig
            )
        applied_signature = (hybrid_signature, ac_steady_sig, dc_steady_sig)
        if not rebuild_both and ppc.get("_hybrid_topology_applied_signature") == applied_signature:
            return ppc
        if ac_ppc is not None:
            ac_ppc["_defer_operational_island_filter"] = True
        if dc_ppc is not None:
            dc_ppc["_defer_operational_island_filter"] = True
        ac_signature = _ac_topology_signature(ac_ppc) if ac_ppc is not None else None
        dc_signature = _dc_topology_signature(dc_ppc) if dc_ppc is not None else None
        if rebuild_both:
            if ac_ppc is not None:
                ac_ppc.pop("_topology_arrays", None)
            if dc_ppc is not None:
                dc_ppc.pop("_topology_arrays", None)
        if dc_ppc is not None:
            _ensure_dc_ppc_topology_with_signature(dc_ppc, dc_signature)
        if ac_ppc is not None:
            _ensure_ac_ppc_topology_with_signature(ac_ppc, ac_signature)
        _apply_hybrid_operational_island_filter(ppc)
        ppc["_hybrid_topology_applied_signature"] = applied_signature
        return ppc
    finally:
        if ac_ppc is not None and prev_ac_defer is not None:
            if prev_ac_defer[0]:
                ac_ppc["_defer_operational_island_filter"] = prev_ac_defer[1]
            else:
                ac_ppc.pop("_defer_operational_island_filter", None)
            if ac_ppc.get("_topology_arrays") is not None:
                ac_ppc["_ac_topology_signature"] = _ac_topology_signature(ac_ppc)
        if dc_ppc is not None and prev_dc_defer is not None:
            if prev_dc_defer[0]:
                dc_ppc["_defer_operational_island_filter"] = prev_dc_defer[1]
            else:
                dc_ppc.pop("_defer_operational_island_filter", None)
            if dc_ppc.get("_topology_arrays") is not None:
                dc_ppc["_dc_topology_signature"] = _dc_topology_signature(dc_ppc)


def _apply_hybrid_operational_island_filter(ppc: Dict) -> None:
    ac_ppc = ppc.get("ac")
    dc_ppc = ppc.get("dc")
    ac_topology = None if ac_ppc is None else ac_ppc.get("_topology_arrays")
    dc_topology = None if dc_ppc is None else dc_ppc.get("_topology_arrays")
    if ac_topology is None and dc_topology is None:
        return

    ac_input = None if ac_ppc is None else ac_ppc.get("_topology_input")
    dc_input = None if dc_ppc is None else dc_ppc.get("_topology_input")
    ac_linked = ()
    dc_linked = ()
    if ac_input is not None:
        ac_linked = (ac_input.terminals.get("acac"),)
    if dc_input is not None:
        dc_linked = (dc_input.terminals.get("dcdc"),)

    dcac = np.asarray(ppc.get("dcac", ()), dtype=np.float64)
    if dcac.size:
        dcac_ac_nodes = dcac[:, DCAC_COLS["ac_node"]]
        dcac_dc_nodes = dcac[:, DCAC_COLS["dc_node"]]
        dcac_run = dcac[:, DCAC_COLS["run_stat"]].astype(np.int64, copy=False) == 1
    else:
        dcac_ac_nodes = np.empty(0, dtype=np.int64)
        dcac_dc_nodes = np.empty(0, dtype=np.int64)
        dcac_run = np.empty(0, dtype=bool)

    ac_gen_rows = np.empty(0, dtype=np.int32)
    ac_gen_islands = np.empty(0, dtype=np.int32)
    ac_load_islands = np.empty(0, dtype=np.int32)
    ac_balance_islands = np.empty(0, dtype=np.int32)
    if ac_topology is not None and ac_input is not None:
        ac_gen_rows, ac_gen_islands = network_topology._online_single_device_rows_and_islands(
            ac_topology,
            ac_input.singles.get("gen"),
        )
        _ac_load_rows, ac_load_islands = network_topology._online_single_device_rows_and_islands(
            ac_topology,
            ac_input.singles.get("load"),
        )
        if ac_gen_rows.size:
            ac_gen = np.asarray(ac_ppc["gen"], dtype=np.float64)
            balance_rows = (
                ac_gen[ac_gen_rows, AC_GEN_COLS["control_type"]].astype(
                    np.int64,
                    copy=False,
                )
                == AC_CTRL_SLACK
            )
            auto_slack_rows = np.asarray(
                ac_ppc.get("_auto_slack_gen_rows", ()),
                dtype=np.int32,
            )
            if auto_slack_rows.size:
                balance_rows |= np.isin(ac_gen_rows, auto_slack_rows)
            ac_balance_islands = ac_gen_islands[balance_rows]
        # 补计 ACAC PH 侧与外部角度参考节点所在交流孤岛
        extra_ac_bal = []
        ac_acac = np.asarray(ac_ppc.get("acac", np.zeros((0, 0), dtype=np.float64)), dtype=np.float64)
        acac_in = ac_input.terminals.get("acac")
        if ac_acac.size and acac_in is not None and acac_in.run_mask.size == ac_acac.shape[0]:
            from .ac_array_model import ACAC_COLS as AC_ACAC_COLS, ACAC_SIDE_CONTROL_CODE as AC_ACAC_CTRL
            valid_acac = (
                np.asarray(acac_in.run_mask, dtype=bool)
                & (acac_in.i_node_pos >= 0)
                & (acac_in.j_node_pos >= 0)
                & (acac_in.i_node_pos < ac_topology.node_ids.size)
                & (acac_in.j_node_pos < ac_topology.node_ids.size)
                & (acac_in.i_node_pos != acac_in.j_node_pos)
            )
            if np.any(valid_acac):
                vr = np.flatnonzero(valid_acac)
                valid_acac[vr] &= (
                    ac_topology.node_run_mask[acac_in.i_node_pos[vr]]
                    & ac_topology.node_run_mask[acac_in.j_node_pos[vr]]
                )
            for n_pos, c_col in (
                (acac_in.i_node_pos, AC_ACAC_COLS["i_control_type"]),
                (acac_in.j_node_pos, AC_ACAC_COLS["j_control_type"]),
            ):
                ph_m = valid_acac & (ac_acac[:, c_col].astype(np.int64, copy=False) == AC_ACAC_CTRL["PH"])
                if np.any(ph_m):
                    isls = ac_topology.node_to_island_pos[n_pos[ph_m]]
                    isls = isls[isls >= 0]
                    if isls.size:
                        extra_ac_bal.append(isls.astype(np.int32, copy=False))
        ext_ac_nodes, _ = network_topology._merged_reference_metadata(
            ac_ppc,
            "_external_angle_reference_node_ids",
            "_external_voltage_reference_pu",
            network_topology.HYBRID_DCAC_AC_REFERENCE_NODE_IDS_KEY,
            network_topology.HYBRID_DCAC_AC_REFERENCE_VALUES_KEY,
        )
        if ext_ac_nodes.size and ac_topology.node_ids.size:
            ac_lookup = network_topology._make_node_pos_lookup(ac_topology.node_ids)
            ext_pos = network_topology._map_node_positions(ext_ac_nodes, ac_lookup)
            ext_pos = ext_pos[(ext_pos >= 0) & (ext_pos < ac_topology.node_ids.size)]
            if ext_pos.size:
                ext_pos = ext_pos[ac_topology.node_run_mask[ext_pos]]
                ext_isls = ac_topology.node_to_island_pos[ext_pos]
                ext_isls = ext_isls[ext_isls >= 0]
                if ext_isls.size:
                    extra_ac_bal.append(ext_isls.astype(np.int32, copy=False))
        if extra_ac_bal:
            ac_balance_islands = np.concatenate((ac_balance_islands, *extra_ac_bal)).astype(np.int32, copy=False)
            ac_gen_islands = np.concatenate((ac_gen_islands, *extra_ac_bal)).astype(np.int32, copy=False)

    dc_gen_rows = np.empty(0, dtype=np.int32)
    dc_gen_islands = np.empty(0, dtype=np.int32)
    dc_load_islands = np.empty(0, dtype=np.int32)
    dc_balance_islands = np.empty(0, dtype=np.int32)
    if dc_topology is not None and dc_input is not None:
        dc_gen_rows, dc_gen_islands = network_topology._online_single_device_rows_and_islands(
            dc_topology,
            dc_input.singles.get("gen"),
        )
        _dc_load_rows, dc_load_islands = network_topology._online_single_device_rows_and_islands(
            dc_topology,
            dc_input.singles.get("load"),
        )
        if dc_gen_rows.size:
            dc_gen = np.asarray(dc_ppc["gen"], dtype=np.float64)
            balance_rows = (
                dc_gen[dc_gen_rows, DC_GEN_COLS["control_type"]].astype(
                    np.int64,
                    copy=False,
                )
                == DC_CTRL_V
            )
            dc_balance_islands = dc_gen_islands[balance_rows]
        # 补计 DCDC 定压控制侧（V 控制）与直流外部电压参考节点所在直流孤岛，与纯 DC 拓扑存活口径对齐
        dc_dcdc = np.asarray(dc_ppc.get("dcdc", np.zeros((0, 0), dtype=np.float64)), dtype=np.float64)
        dcdc_in = dc_input.terminals.get("dcdc")
        extra_dc_bal = []
        if dc_dcdc.size and dcdc_in is not None and dcdc_in.run_mask.size == dc_dcdc.shape[0]:
            dcdc_run = np.asarray(dcdc_in.run_mask, dtype=bool)
            valid_dcdc = (
                dcdc_run
                & (dcdc_in.i_node_pos >= 0)
                & (dcdc_in.j_node_pos >= 0)
                & (dcdc_in.i_node_pos < dc_topology.node_ids.size)
                & (dcdc_in.j_node_pos < dc_topology.node_ids.size)
                & (dcdc_in.i_node_pos != dcdc_in.j_node_pos)
            )
            if np.any(valid_dcdc):
                vr = np.flatnonzero(valid_dcdc)
                valid_dcdc[vr] &= (
                    dc_topology.node_run_mask[dcdc_in.i_node_pos[vr]]
                    & dc_topology.node_run_mask[dcdc_in.j_node_pos[vr]]
                )
            for side_pos_arr, ctrl_col in (
                (dcdc_in.i_node_pos, DC_DCDC_COLS["i_control_type"]),
                (dcdc_in.j_node_pos, DC_DCDC_COLS["j_control_type"]),
            ):
                side_v = valid_dcdc & (dc_dcdc[:, ctrl_col].astype(np.int64, copy=False) == DC_CTRL_V)
                if np.any(side_v):
                    side_isls = dc_topology.node_to_island_pos[side_pos_arr[side_v]]
                    side_isls = side_isls[side_isls >= 0]
                    if side_isls.size:
                        extra_dc_bal.append(side_isls.astype(np.int32, copy=False))
        ext_dc_nodes, _ = network_topology._merged_reference_metadata(
            dc_ppc,
            "_external_voltage_reference_node_ids",
            "_external_voltage_reference_pu",
            network_topology.HYBRID_DCAC_DC_REFERENCE_NODE_IDS_KEY,
            network_topology.HYBRID_DCAC_DC_REFERENCE_VALUES_KEY,
        )
        if ext_dc_nodes.size and dc_topology.node_ids.size:
            dc_lookup = network_topology._make_node_pos_lookup(dc_topology.node_ids)
            ext_pos = network_topology._map_node_positions(ext_dc_nodes, dc_lookup)
            ext_pos = ext_pos[(ext_pos >= 0) & (ext_pos < dc_topology.node_ids.size)]
            if ext_pos.size:
                ext_pos = ext_pos[dc_topology.node_run_mask[ext_pos]]
                ext_isls = dc_topology.node_to_island_pos[ext_pos]
                ext_isls = ext_isls[ext_isls >= 0]
                if ext_isls.size:
                    extra_dc_bal.append(ext_isls.astype(np.int32, copy=False))
        if extra_dc_bal:
            dc_balance_islands = np.concatenate((dc_balance_islands, *extra_dc_bal)).astype(np.int32, copy=False)
            dc_gen_islands = np.concatenate((dc_gen_islands, *extra_dc_bal)).astype(np.int32, copy=False)

    ac_operational, dc_operational = network_topology.hybrid_operational_island_masks(
        ac_topology,
        dc_topology,
        ac_balance_generator_islands=ac_balance_islands,
        ac_generator_islands=ac_gen_islands,
        ac_load_islands=ac_load_islands,
        dc_balance_generator_islands=dc_balance_islands,
        dc_generator_islands=dc_gen_islands,
        dc_load_islands=dc_load_islands,
        ac_linked_terminals=ac_linked,
        dc_linked_terminals=dc_linked,
        dcac_ac_node_ids=dcac_ac_nodes,
        dcac_dc_node_ids=dcac_dc_nodes,
        dcac_run_mask=dcac_run,
    )
    if ac_topology is not None:
        network_topology.apply_operational_island_filter(
            ac_topology,
            ac_operational,
            ac_input,
        )
        auto_slack_rows = np.asarray(ac_ppc.get("_auto_slack_gen_rows", ()), dtype=np.int32)
        gen_topology = ac_topology.devices.get("gen")
        if auto_slack_rows.size and gen_topology is not None:
            valid = (auto_slack_rows >= 0) & (auto_slack_rows < gen_topology.alive_mask.size)
            auto_slack_rows = auto_slack_rows[valid]
            ac_ppc["_auto_slack_gen_rows"] = auto_slack_rows[
                gen_topology.alive_mask[auto_slack_rows]
            ]
    if dc_topology is not None:
        network_topology.apply_operational_island_filter(
            dc_topology,
            dc_operational,
            dc_input,
        )


def _running_node_ids(ppc, cols):
    table = None if ppc is None else np.asarray(ppc.get("bus", ()), dtype=np.float64)
    if table is None or not table.size:
        return np.empty(0, dtype=np.int64)
    running = table[:, cols["run_stat"]].astype(np.int64, copy=False) == 1
    return table[running, cols["idx"]].astype(np.int64, copy=False)


def _reference_view(child_ppc: Dict, node_key: str, value_key: str):
    return {
        "node_present": node_key in child_ppc,
        "value_present": value_key in child_ppc,
        "nodes": np.asarray(child_ppc.get(node_key, ()), dtype=np.int64)
        .reshape(-1)
        .copy(),
        "values": np.asarray(child_ppc.get(value_key, ()), dtype=np.float64)
        .reshape(-1)
        .copy(),
    }


def _reference_views_equal(left, right) -> bool:
    if left is None or right is None:
        return False
    return (
        left["node_present"] == right["node_present"]
        and left["value_present"] == right["value_present"]
        and np.array_equal(left["nodes"], right["nodes"])
        and np.array_equal(left["values"], right["values"], equal_nan=True)
    )


def _write_reference_view(
    child_ppc: Dict,
    node_key: str,
    value_key: str,
    view,
) -> None:
    if view["node_present"]:
        child_ppc[node_key] = view["nodes"].copy()
    else:
        child_ppc.pop(node_key, None)
    if view["value_present"]:
        child_ppc[value_key] = view["values"].copy()
    else:
        child_ppc.pop(value_key, None)


def _merge_reference_view(caller_view, hybrid_nodes, hybrid_values):
    caller_nodes = caller_view["nodes"]
    caller_values = np.full(caller_nodes.size, np.nan, dtype=np.float64)
    caller_value_count = min(caller_nodes.size, caller_view["values"].size)
    if caller_value_count:
        caller_values[:caller_value_count] = caller_view["values"][:caller_value_count]

    nodes = np.concatenate((caller_nodes, hybrid_nodes))
    values = np.concatenate((caller_values, hybrid_values))
    unique_nodes, first_positions = np.unique(nodes, return_index=True)
    return {
        "node_present": True,
        "value_present": True,
        "nodes": unique_nodes,
        "values": values[first_positions],
    }


def _sync_hybrid_reference_metadata(
    child_ppc: Dict,
    external_node_key: str,
    external_value_key: str,
    hybrid_node_key: str,
    hybrid_value_key: str,
    state_key: str,
    ref_nodes,
    ref_values,
) -> None:
    ref_nodes = np.asarray(ref_nodes, dtype=np.int64).reshape(-1)
    ref_values = np.asarray(ref_values, dtype=np.float64).reshape(-1)
    if ref_nodes.size != ref_values.size:
        raise ValueError("Hybrid reference nodes and values must stay aligned")

    current_external = _reference_view(
        child_ppc,
        external_node_key,
        external_value_key,
    )
    state = child_ppc.get(state_key)
    if isinstance(state, dict) and _reference_views_equal(
        current_external,
        state.get("effective"),
    ):
        caller_view = state["caller"]
    else:
        caller_view = current_external

    old_hybrid = _reference_view(child_ppc, hybrid_node_key, hybrid_value_key)
    if ref_nodes.size:
        hybrid_view = {
            "node_present": True,
            "value_present": True,
            "nodes": ref_nodes.copy(),
            "values": ref_values.copy(),
        }
        effective_view = _merge_reference_view(
            caller_view,
            ref_nodes,
            ref_values,
        )
    else:
        hybrid_view = {
            "node_present": False,
            "value_present": False,
            "nodes": np.empty(0, dtype=np.int64),
            "values": np.empty(0, dtype=np.float64),
        }
        effective_view = caller_view

    hybrid_changed = not _reference_views_equal(old_hybrid, hybrid_view)
    effective_changed = not _reference_views_equal(current_external, effective_view)
    _write_reference_view(
        child_ppc,
        hybrid_node_key,
        hybrid_value_key,
        hybrid_view,
    )
    _write_reference_view(
        child_ppc,
        external_node_key,
        external_value_key,
        effective_view,
    )
    child_ppc[state_key] = {
        "caller": {
            key: value.copy() if isinstance(value, np.ndarray) else value
            for key, value in caller_view.items()
        },
        "effective": {
            key: value.copy() if isinstance(value, np.ndarray) else value
            for key, value in effective_view.items()
        },
    }
    if hybrid_changed or effective_changed:
        child_ppc.pop("_topology_arrays", None)


def _attach_hybrid_dc_reference_nodes(ppc: Dict) -> None:
    ac_ppc = ppc.get("ac")
    dc_ppc = ppc.get("dc")
    if dc_ppc is None:
        return
    ref_nodes = np.empty(0, dtype=np.int64)
    ref_values = np.empty(0, dtype=np.float64)
    dcac = np.asarray(ppc.get("dcac", ()), dtype=np.float64)
    if ac_ppc is not None and dcac.ndim == 2 and dcac.size:
        ctrl = dcac[:, DCAC_COLS["dc_control_type"]].astype(np.int64, copy=False)
        run = dcac[:, DCAC_COLS["run_stat"]].astype(np.int64, copy=False) == 1
        active_ac_ids = _running_node_ids(ac_ppc, AC_BUS_COLS)
        active_dc_ids = _running_node_ids(dc_ppc, DC_BUS_COLS)
        dcv_mask = (
            run
            & (ctrl == DCAC_DC_CONTROL_CODE["V"])
            & np.isin(
                dcac[:, DCAC_COLS["ac_node"]].astype(np.int64, copy=False),
                active_ac_ids,
            )
            & np.isin(
                dcac[:, DCAC_COLS["dc_node"]].astype(np.int64, copy=False),
                active_dc_ids,
            )
        )
        if np.any(dcv_mask):
            ref_nodes, unique_pos = np.unique(
                dcac[dcv_mask, DCAC_COLS["dc_node"]].astype(
                    np.int64,
                    copy=False,
                ),
                return_index=True,
            )
            ref_values = dcac[
                dcv_mask,
                DCAC_COLS["v_dc_set"],
            ][unique_pos].astype(np.float64, copy=False)
    _sync_hybrid_reference_metadata(
        dc_ppc,
        "_external_voltage_reference_node_ids",
        "_external_voltage_reference_pu",
        network_topology.HYBRID_DCAC_DC_REFERENCE_NODE_IDS_KEY,
        network_topology.HYBRID_DCAC_DC_REFERENCE_VALUES_KEY,
        _HYBRID_DCAC_DC_REFERENCE_STATE_KEY,
        ref_nodes,
        ref_values,
    )


def _attach_hybrid_ac_reference_nodes(ppc: Dict) -> None:
    ac_ppc = ppc.get("ac")
    dc_ppc = ppc.get("dc")
    if ac_ppc is None:
        return
    ref_nodes = np.empty(0, dtype=np.int64)
    ref_values = np.empty(0, dtype=np.float64)
    dcac = np.asarray(ppc.get("dcac", ()), dtype=np.float64)
    if dc_ppc is not None and dcac.ndim == 2 and dcac.size:
        ctrl = dcac[:, DCAC_COLS["ac_control_type"]].astype(np.int64, copy=False)
        run = dcac[:, DCAC_COLS["run_stat"]].astype(np.int64, copy=False) == 1
        active_ac_ids = _running_node_ids(ac_ppc, AC_BUS_COLS)
        active_dc_ids = _running_node_ids(dc_ppc, DC_BUS_COLS)
        acv_mask = (
            run
            & (ctrl == DCAC_AC_CONTROL_CODE["PH"])
            & np.isin(
                dcac[:, DCAC_COLS["ac_node"]].astype(np.int64, copy=False),
                active_ac_ids,
            )
            & np.isin(
                dcac[:, DCAC_COLS["dc_node"]].astype(np.int64, copy=False),
                active_dc_ids,
            )
        )
        if np.any(acv_mask):
            ref_nodes, unique_pos = np.unique(
                dcac[acv_mask, DCAC_COLS["ac_node"]].astype(
                    np.int64,
                    copy=False,
                ),
                return_index=True,
            )
            ref_values = dcac[
                acv_mask,
                DCAC_COLS["v_ac_set"],
            ][unique_pos].astype(np.float64, copy=False)
    _sync_hybrid_reference_metadata(
        ac_ppc,
        "_external_angle_reference_node_ids",
        "_external_voltage_reference_pu",
        network_topology.HYBRID_DCAC_AC_REFERENCE_NODE_IDS_KEY,
        network_topology.HYBRID_DCAC_AC_REFERENCE_VALUES_KEY,
        _HYBRID_DCAC_AC_REFERENCE_STATE_KEY,
        ref_nodes,
        ref_values,
    )


def build_ac_ppc_with_topology_from_e_file(file_path) -> Dict:
    """Read an AC E file once into PPC and attach topology arrays."""
    source = Path(file_path).resolve()
    return build_ac_ppc_with_topology_from_efile_rows(source, _read_efile_rows(source))


def build_ac_ppc_with_topology_from_efile_rows(file_path, rows) -> Dict:
    """Build AC PPC from already loaded E rows and attach topology arrays."""
    source = file_path if isinstance(file_path, Path) and file_path.is_absolute() else Path(file_path).resolve()
    ppc = build_ac_ppc_from_efile_rows(source, rows)
    ppc["source"] = str(source)
    return ensure_ac_ppc_topology(ppc)


def build_dc_ppc_with_topology_from_e_file(file_path) -> Dict:
    """Read a DC E file once into PPC and attach topology arrays."""
    source = Path(file_path).resolve()
    return build_dc_ppc_with_topology_from_efile_rows(source, _read_efile_rows(source))


def build_dc_ppc_with_topology_from_efile_rows(file_path, rows) -> Dict:
    """Build DC PPC from already loaded E rows and attach topology arrays."""
    source = file_path if isinstance(file_path, Path) and file_path.is_absolute() else Path(file_path).resolve()
    ppc = build_dc_ppc_from_efile_rows(source, rows)
    ppc["source"] = str(source)
    return ensure_dc_ppc_topology(ppc)


def build_hybrid_ppc_with_topology_from_efile_rows(file_path, rows) -> Dict:
    """Build hybrid PPC from already loaded E rows and attach AC/DC topology arrays."""
    source = file_path if isinstance(file_path, Path) and file_path.is_absolute() else Path(file_path).resolve()
    ppc = build_hybrid_ppc_only_from_efile_rows(source, rows)
    ppc["source"] = str(source)
    if ppc.get("ac") is not None:
        ppc["ac"]["source"] = str(source)
    if ppc.get("dc") is not None:
        ppc["dc"]["source"] = str(source)
    return ensure_hybrid_ppc_topology(ppc)


def build_hybrid_ppc_with_topology_from_e_file(file_path) -> Dict:
    """Read a hybrid E file once into PPC and attach AC/DC topology arrays."""
    source = Path(file_path).resolve()
    rows = _read_efile_rows(source)
    return build_hybrid_ppc_with_topology_from_efile_rows(source, rows)
