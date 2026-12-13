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
    CTRL_PV as AC_CTRL_PV,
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
        [AC_SHUNT_COLS["node"], AC_SHUNT_COLS["control_type"], AC_SHUNT_COLS["run_stat"]],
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
        "_external_voltage_control_node_ids",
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
        "_external_voltage_control_node_ids",
        np.int64,
    )
    _update_signature_array(
        digest,
        ppc,
        "_external_dc_voltage_control_node_ids",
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
    dcac_sig_cols = [
        DCAC_COLS["ac_node"],
        DCAC_COLS["dc_node"],
        DCAC_COLS["ac_control_type"],
        DCAC_COLS["dc_control_type"],
        DCAC_COLS["run_stat"],
    ]
    for opt_c in ("v_ac_set", "v_dc_set"):
        if opt_c in DCAC_COLS:
            dcac_sig_cols.append(DCAC_COLS[opt_c])
    _update_signature_table(
        digest,
        ppc,
        "dcac",
        dcac_sig_cols,
    )
    if "acac" in ppc and ppc.get("acac") is not None:
        acac_cols_map = ppc.get("acac_cols")
        if not isinstance(acac_cols_map, dict):
            from model.ac_array_model import ACAC_COLS as _ACAC_COLS
            acac_cols_map = _ACAC_COLS
        acac_sig_cols = [
            acac_cols_map[k]
            for k in ("i_node", "j_node", "i_control_type", "j_control_type", "i_v_set", "j_v_set", "run_stat")
            if k in acac_cols_map
        ]
        if acac_sig_cols:
            _update_signature_table(digest, ppc, "acac", acac_sig_cols)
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
        # 在调用 _attach_hybrid_* 之前检测基础签名是否已变更；若已变更，先清除陈旧 _topology_arrays，
        # 防止挂载参考节点误读旧拓扑缓存里的过期存活状态。
        ac_pre_sig = _ac_topology_signature(ac_ppc) if ac_ppc is not None else None
        dc_pre_sig = _dc_topology_signature(dc_ppc) if dc_ppc is not None else None
        if ac_ppc is not None:
            rebuild_both = rebuild_both or (
                ac_ppc.get("_topology_arrays") is None
                or ac_ppc.get("_ac_topology_signature") != ac_pre_sig
            )
        if dc_ppc is not None:
            rebuild_both = rebuild_both or (
                dc_ppc.get("_topology_arrays") is None
                or dc_ppc.get("_dc_topology_signature") != dc_pre_sig
            )
        applied_signature = (hybrid_signature, ac_pre_sig, dc_pre_sig)
        if not rebuild_both and ppc.get("_hybrid_topology_applied_signature") == applied_signature:
            return ppc
        if ac_ppc is not None:
            ac_ppc.pop("_topology_arrays", None)
        if dc_ppc is not None:
            dc_ppc.pop("_topology_arrays", None)
        if dc_ppc is not None:
            _attach_hybrid_dc_reference_nodes(ppc)
        if ac_ppc is not None:
            _attach_hybrid_ac_reference_nodes(ppc)
        if ac_ppc is not None:
            ac_ppc["_defer_operational_island_filter"] = True
        if dc_ppc is not None:
            dc_ppc["_defer_operational_island_filter"] = True
        ac_signature = _ac_topology_signature(ac_ppc) if ac_ppc is not None else None
        dc_signature = _dc_topology_signature(dc_ppc) if dc_ppc is not None else None
        if dc_ppc is not None:
            _ensure_dc_ppc_topology_with_signature(dc_ppc, dc_signature)
        if ac_ppc is not None:
            _ensure_ac_ppc_topology_with_signature(ac_ppc, ac_signature)
        _apply_hybrid_operational_island_filter(ppc)
        # 跨网运行岛收口后，统一基于最新存活掩码重新同步 DCAC 外部参考节点元数据（保留已收口的 _topology_arrays）
        if dc_ppc is not None:
            _attach_hybrid_dc_reference_nodes(ppc, invalidate_topology=False)
        if ac_ppc is not None:
            _attach_hybrid_ac_reference_nodes(ppc, invalidate_topology=False)
        if ac_ppc is not None:
            ac_ppc.pop("_defer_operational_island_filter", None)
        if dc_ppc is not None:
            dc_ppc.pop("_defer_operational_island_filter", None)
        ac_steady_sig = _ac_topology_signature(ac_ppc) if ac_ppc is not None else None
        dc_steady_sig = _dc_topology_signature(dc_ppc) if dc_ppc is not None else None
        ppc["_hybrid_topology_applied_signature"] = (hybrid_signature, ac_steady_sig, dc_steady_sig)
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
        # 仅计入调用方显式授权的外部交流角度参考节点（不将 DCAC 自动附带参考或无源 ACAC 误计为独立物理源）
        caller_ac_ref = (
            ac_ppc.get(_HYBRID_DCAC_AC_REFERENCE_STATE_KEY, {})
            .get("caller", {})
            .get("nodes", np.empty(0, dtype=np.int64))
        )
        caller_ac_ref = np.asarray(caller_ac_ref, dtype=np.int64).reshape(-1)
        if caller_ac_ref.size and ac_topology.node_ids.size:
            ac_lookup = network_topology._make_node_pos_lookup(ac_topology.node_ids)
            ext_pos = network_topology._map_node_positions(caller_ac_ref, ac_lookup)
            ext_pos = ext_pos[(ext_pos >= 0) & (ext_pos < ac_topology.node_ids.size)]
            if ext_pos.size:
                ext_pos = ext_pos[ac_topology.node_run_mask[ext_pos]]
                ext_isls = ac_topology.node_to_island_pos[ext_pos]
                ext_isls = ext_isls[ext_isls >= 0]
                if ext_isls.size:
                    ac_balance_islands = np.concatenate((ac_balance_islands, ext_isls.astype(np.int32, copy=False))).astype(np.int32, copy=False)
                    ac_gen_islands = np.concatenate((ac_gen_islands, ext_isls.astype(np.int32, copy=False))).astype(np.int32, copy=False)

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
        # 仅计入调用方显式授权的外部直流电压参考节点（不将 DCAC 自动附带参考或无源 DCDC 误计为独立物理源）
        caller_dc_ref = (
            dc_ppc.get(_HYBRID_DCAC_DC_REFERENCE_STATE_KEY, {})
            .get("caller", {})
            .get("nodes", np.empty(0, dtype=np.int64))
        )
        caller_dc_ref = np.asarray(caller_dc_ref, dtype=np.int64).reshape(-1)
        if caller_dc_ref.size and dc_topology.node_ids.size:
            dc_lookup = network_topology._make_node_pos_lookup(dc_topology.node_ids)
            ext_pos = network_topology._map_node_positions(caller_dc_ref, dc_lookup)
            ext_pos = ext_pos[(ext_pos >= 0) & (ext_pos < dc_topology.node_ids.size)]
            if ext_pos.size:
                ext_pos = ext_pos[dc_topology.node_run_mask[ext_pos]]
                ext_isls = dc_topology.node_to_island_pos[ext_pos]
                ext_isls = ext_isls[ext_isls >= 0]
                if ext_isls.size:
                    dc_balance_islands = np.concatenate((dc_balance_islands, ext_isls.astype(np.int32, copy=False))).astype(np.int32, copy=False)
                    dc_gen_islands = np.concatenate((dc_gen_islands, ext_isls.astype(np.int32, copy=False))).astype(np.int32, copy=False)

    # 跨交直流全网有向构网边（ACAC PH / DCDC V / DCAC PH / DCAC V）最小不动点传播，过滤连死岛产生的伪活岛
    ac_n_isl = 0 if ac_topology is None else int(ac_topology.island_ids.size)
    dc_n_isl = 0 if dc_topology is None else int(dc_topology.island_ids.size)
    ac_reach = np.zeros(ac_n_isl, dtype=bool)
    dc_reach = np.zeros(dc_n_isl, dtype=bool)
    if ac_n_isl and ac_balance_islands.size:
        valid_ab = (ac_balance_islands >= 0) & (ac_balance_islands < ac_n_isl)
        ac_reach[ac_balance_islands[valid_ab]] = True
    if dc_n_isl and dc_balance_islands.size:
        valid_db = (dc_balance_islands >= 0) & (dc_balance_islands < dc_n_isl)
        dc_reach[dc_balance_islands[valid_db]] = True
    # 收集构网有向边：(src_is_dc, src_isl, dst_is_dc, dst_isl, dst_bus)
    forming_edges = []
    if ac_topology is not None and ac_input is not None:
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
            for dst_arr, src_arr, c_col, other_col in (
                (acac_in.i_node_pos, acac_in.j_node_pos, AC_ACAC_COLS["i_control_type"], AC_ACAC_COLS["j_control_type"]),
                (acac_in.j_node_pos, acac_in.i_node_pos, AC_ACAC_COLS["j_control_type"], AC_ACAC_COLS["i_control_type"]),
            ):
                # 构网侧为 PH 且对侧不同时处于 PH 构网冲突态时，才作为有源支撑边传播
                ph_m = (
                    valid_acac
                    & (ac_acac[:, c_col].astype(np.int64, copy=False) == AC_ACAC_CTRL["PH"])
                    & (ac_acac[:, other_col].astype(np.int64, copy=False) != AC_ACAC_CTRL["PH"])
                )
                if np.any(ph_m):
                    s_isls = ac_topology.node_to_island_pos[src_arr[ph_m]]
                    d_isls = ac_topology.node_to_island_pos[dst_arr[ph_m]]
                    d_buses = ac_topology.node_to_bus_pos[dst_arr[ph_m]]
                    ok = (s_isls >= 0) & (d_isls >= 0) & (d_buses >= 0)
                    for si, di, db in zip(s_isls[ok], d_isls[ok], d_buses[ok]):
                        forming_edges.append((False, int(si), False, int(di), int(db)))
    if dc_topology is not None and dc_input is not None:
        dc_dcdc = np.asarray(dc_ppc.get("dcdc", np.zeros((0, 0), dtype=np.float64)), dtype=np.float64)
        dcdc_in = dc_input.terminals.get("dcdc")
        if dc_dcdc.size and dcdc_in is not None and dcdc_in.run_mask.size == dc_dcdc.shape[0]:
            from .dc_array_model import CTRL_NONE as DC_CTRL_NONE
            valid_dcdc = (
                np.asarray(dcdc_in.run_mask, dtype=bool)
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
            ic_arr = dc_dcdc[:, DC_DCDC_COLS["i_control_type"]].astype(np.int64, copy=False)
            jc_arr = dc_dcdc[:, DC_DCDC_COLS["j_control_type"]].astype(np.int64, copy=False)
            for dst_arr, src_arr, mask_v in (
                (dcdc_in.i_node_pos, dcdc_in.j_node_pos, valid_dcdc & (ic_arr == DC_CTRL_V) & (jc_arr == DC_CTRL_NONE)),
                (dcdc_in.j_node_pos, dcdc_in.i_node_pos, valid_dcdc & (jc_arr == DC_CTRL_V) & (ic_arr == DC_CTRL_NONE)),
            ):
                if np.any(mask_v):
                    s_isls = dc_topology.node_to_island_pos[src_arr[mask_v]]
                    d_isls = dc_topology.node_to_island_pos[dst_arr[mask_v]]
                    d_buses = dc_topology.node_to_bus_pos[dst_arr[mask_v]]
                    ok = (s_isls >= 0) & (d_isls >= 0) & (d_buses >= 0)
                    for si, di, db in zip(s_isls[ok], d_isls[ok], d_buses[ok]):
                        forming_edges.append((True, int(si), True, int(di), int(db)))
    if ac_topology is not None and dc_topology is not None and dcac.size:
        ac_lkp = network_topology._make_node_pos_lookup(ac_topology.node_ids)
        dc_lkp = network_topology._make_node_pos_lookup(dc_topology.node_ids)
        ac_pos = network_topology._map_node_positions(dcac_ac_nodes, ac_lkp)
        dc_pos = network_topology._map_node_positions(dcac_dc_nodes, dc_lkp)
        valid_dcac = (
            dcac_run
            & (ac_pos >= 0)
            & (dc_pos >= 0)
            & (ac_pos < ac_topology.node_ids.size)
            & (dc_pos < dc_topology.node_ids.size)
        )
        if np.any(valid_dcac):
            vr = np.flatnonzero(valid_dcac)
            valid_dcac[vr] &= ac_topology.node_run_mask[ac_pos[vr]] & dc_topology.node_run_mask[dc_pos[vr]]
        if np.any(valid_dcac):
            ac_ctrl = dcac[:, DCAC_COLS["ac_control_type"]].astype(np.int64, copy=False)
            dc_ctrl = dcac[:, DCAC_COLS["dc_control_type"]].astype(np.int64, copy=False)
            # 仅当构网侧处于定压/构网模式且对侧非冲突构网态时才形成有效跨网支撑边
            m_dc_v = (
                valid_dcac
                & (dc_ctrl == DCAC_DC_CONTROL_CODE["V"])
                & (ac_ctrl != DCAC_AC_CONTROL_CODE["PH"])
            )
            if np.any(m_dc_v):
                s_isls = ac_topology.node_to_island_pos[ac_pos[m_dc_v]]
                d_isls = dc_topology.node_to_island_pos[dc_pos[m_dc_v]]
                d_buses = dc_topology.node_to_bus_pos[dc_pos[m_dc_v]]
                ok = (s_isls >= 0) & (d_isls >= 0) & (d_buses >= 0)
                for si, di, db in zip(s_isls[ok], d_isls[ok], d_buses[ok]):
                    forming_edges.append((False, int(si), True, int(di), int(db)))
            m_ac_ph = (
                valid_dcac
                & (ac_ctrl == DCAC_AC_CONTROL_CODE["PH"])
                & (dc_ctrl != DCAC_DC_CONTROL_CODE["V"])
            )
            if np.any(m_ac_ph):
                s_isls = dc_topology.node_to_island_pos[dc_pos[m_ac_ph]]
                d_isls = ac_topology.node_to_island_pos[ac_pos[m_ac_ph]]
                d_buses = ac_topology.node_to_bus_pos[ac_pos[m_ac_ph]]
                ok = (s_isls >= 0) & (d_isls >= 0) & (d_buses >= 0)
                for si, di, db in zip(s_isls[ok], d_isls[ok], d_buses[ok]):
                    forming_edges.append((True, int(si), False, int(di), int(db)))
    ac_native_ref = ac_reach.copy()
    dc_native_ref = dc_reach.copy()
    if ac_topology is not None and ac_n_isl:
        ac_topology.island_reference_bus_pos[~ac_native_ref] = -1
    if dc_topology is not None and dc_n_isl:
        dc_topology.island_reference_bus_pos[~dc_native_ref] = -1

    def _run_forming_fixed_point() -> None:
        if not forming_edges:
            return
        changed_fp = True
        while changed_fp:
            changed_fp = False
            for src_dc, si, dst_dc, di, db in forming_edges:
                src_alive = dc_reach[si] if src_dc else ac_reach[si]
                if not src_alive:
                    continue
                if dst_dc:
                    if not dc_reach[di]:
                        dc_reach[di] = True
                        changed_fp = True
                    # 仅对无原生定压源的孤岛按确定性最小 bus_id 选定跨网构网参考母线，禁止覆盖原生物理定压源
                    if (not dc_native_ref[di]) or int(dc_topology.island_reference_bus_pos[di]) < 0:
                        network_topology._mark_reference_bus(
                            dc_topology.island_reference_bus_pos, di, db, dc_topology.bus_ids
                        )
                else:
                    if not ac_reach[di]:
                        ac_reach[di] = True
                        changed_fp = True
                    # 仅对无原生平衡机的孤岛按确定性最小 bus_id 选定跨网构网参考母线，禁止覆盖原生物理平衡机
                    if (not ac_native_ref[di]) or int(ac_topology.island_reference_bus_pos[di]) < 0:
                        network_topology._mark_reference_bus(
                            ac_topology.island_reference_bus_pos, di, db, ac_topology.bus_ids
                        )

    _run_forming_fixed_point()

    # 跨网构网不动点完成后，对仍无任何原生平衡机或存活跨网构网参考但含在线 PV 发电机的独立 AC 孤岛补选自动平衡机，
    # 防止连死岛的 DCAC(PH) 提前占坑误杀独立 AC PV 孤岛；补选后再跑一轮跨网构网传播点亮其下游子岛。
    if ac_topology is not None and ac_input is not None and ac_n_isl:
        ac_gen_arr = np.asarray(ac_ppc.get("gen", ()), dtype=np.float64)
        ac_gen_in = ac_input.singles.get("gen")
        if ac_gen_arr.ndim == 2 and ac_gen_arr.shape[0] > 0 and ac_gen_in is not None:
            g_nodes_h = ac_gen_in.node_pos
            g_run_h = ac_gen_in.run_mask
            g_valid_h = g_nodes_h >= 0
            g_isls_h = np.full(ac_gen_arr.shape[0], -1, dtype=np.int32)
            g_buses_h = np.full(ac_gen_arr.shape[0], -1, dtype=np.int32)
            if np.any(g_valid_h):
                g_isls_h[g_valid_h] = ac_topology.node_to_island_pos[g_nodes_h[g_valid_h]]
                g_buses_h[g_valid_h] = ac_topology.node_to_bus_pos[g_nodes_h[g_valid_h]]
            has_ref_now = ac_reach | (ac_topology.island_reference_bus_pos >= 0)
            new_auto_slack = network_topology._select_ac_auto_slack_gen_rows(
                ac_gen_arr,
                g_isls_h,
                g_run_h,
                g_valid_h,
                has_ref_now,
                AC_GEN_COLS,
                AC_CTRL_PV,
            )
            if new_auto_slack.size:
                prev_auto = np.asarray(ac_ppc.get("_auto_slack_gen_rows", ()), dtype=np.int32)
                merged_auto = (
                    np.unique(np.concatenate((prev_auto, new_auto_slack)).astype(np.int32, copy=False))
                    if prev_auto.size
                    else new_auto_slack
                )
                ac_ppc["_auto_slack_gen_rows"] = merged_auto
                auto_isls = g_isls_h[new_auto_slack]
                auto_buses = g_buses_h[new_auto_slack]
                valid_ai = (auto_isls >= 0) & (auto_isls < ac_n_isl)
                if np.any(valid_ai):
                    ac_reach[auto_isls[valid_ai]] = True
                    ac_native_ref[auto_isls[valid_ai]] = True
                    for isl_p, bus_p in zip(auto_isls[valid_ai], auto_buses[valid_ai]):
                        network_topology._mark_reference_bus(
                            ac_topology.island_reference_bus_pos, int(isl_p), int(bus_p), ac_topology.bus_ids
                        )
                    ac_balance_islands = np.concatenate(
                        (ac_balance_islands, auto_isls[valid_ai].astype(np.int32, copy=False))
                    ).astype(np.int32, copy=False)
                    _run_forming_fixed_point()
    if ac_topology is not None:
        ac_topology.island_alive_mask[:] = ac_reach
    if dc_topology is not None:
        dc_topology.island_alive_mask[:] = dc_reach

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
    *,
    invalidate_topology: bool = True,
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
    if invalidate_topology and (hybrid_changed or effective_changed):
        child_ppc.pop("_topology_arrays", None)


def _attach_hybrid_dc_reference_nodes(ppc: Dict, *, invalidate_topology: bool = True) -> None:
    ac_ppc = ppc.get("ac")
    dc_ppc = ppc.get("dc")
    if dc_ppc is None:
        return
    ref_nodes = np.empty(0, dtype=np.int64)
    ref_values = np.empty(0, dtype=np.float64)
    dcac = np.asarray(ppc.get("dcac", ()), dtype=np.float64)
    if ac_ppc is not None and dcac.ndim == 2 and dcac.size:
        ctrl = dcac[:, DCAC_COLS["dc_control_type"]].astype(np.int64, copy=False)
        ac_ctrl = dcac[:, DCAC_COLS["ac_control_type"]].astype(np.int64, copy=False)
        run = dcac[:, DCAC_COLS["run_stat"]].astype(np.int64, copy=False) == 1
        ac_topo_c = ac_ppc.get("_topology_arrays")
        dc_topo_c = dc_ppc.get("_topology_arrays")
        active_ac_ids = (
            np.asarray(ac_topo_c.node_ids[ac_topo_c.node_alive_mask], dtype=np.int64)
            if ac_topo_c is not None
            else _running_node_ids(ac_ppc, AC_BUS_COLS)
        )
        active_dc_ids = (
            np.asarray(dc_topo_c.node_ids[dc_topo_c.node_alive_mask], dtype=np.int64)
            if dc_topo_c is not None
            else _running_node_ids(dc_ppc, DC_BUS_COLS)
        )
        dcv_mask = (
            run
            & (ctrl == DCAC_DC_CONTROL_CODE["V"])
            & (ac_ctrl != DCAC_AC_CONTROL_CODE["PH"])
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
        invalidate_topology=invalidate_topology,
    )


def _attach_hybrid_ac_reference_nodes(ppc: Dict, *, invalidate_topology: bool = True) -> None:
    ac_ppc = ppc.get("ac")
    dc_ppc = ppc.get("dc")
    if ac_ppc is None:
        return
    ref_nodes = np.empty(0, dtype=np.int64)
    ref_values = np.empty(0, dtype=np.float64)
    dcac = np.asarray(ppc.get("dcac", ()), dtype=np.float64)
    if dc_ppc is not None and dcac.ndim == 2 and dcac.size:
        ctrl = dcac[:, DCAC_COLS["ac_control_type"]].astype(np.int64, copy=False)
        dc_ctrl = dcac[:, DCAC_COLS["dc_control_type"]].astype(np.int64, copy=False)
        run = dcac[:, DCAC_COLS["run_stat"]].astype(np.int64, copy=False) == 1
        ac_topo_c = ac_ppc.get("_topology_arrays")
        dc_topo_c = dc_ppc.get("_topology_arrays")
        active_ac_ids = (
            np.asarray(ac_topo_c.node_ids[ac_topo_c.node_alive_mask], dtype=np.int64)
            if ac_topo_c is not None
            else _running_node_ids(ac_ppc, AC_BUS_COLS)
        )
        active_dc_ids = (
            np.asarray(dc_topo_c.node_ids[dc_topo_c.node_alive_mask], dtype=np.int64)
            if dc_topo_c is not None
            else _running_node_ids(dc_ppc, DC_BUS_COLS)
        )
        acv_mask = (
            run
            & (ctrl == DCAC_AC_CONTROL_CODE["PH"])
            & (dc_ctrl != DCAC_DC_CONTROL_CODE["V"])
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
        invalidate_topology=invalidate_topology,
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
