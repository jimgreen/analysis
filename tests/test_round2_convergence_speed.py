"""第二轮收敛性与提速改动回归测试。

覆盖验证：
1. 委托/子估计器收到与自身共享的 active_measurements 对象时复用已缓存的活跃量测计划，且求值/雅可比结果不变；
2. 流体平启动零流量奇点停滞重试：仅在确为平启动起点且模型初值不同于平启动时提供重试种子，
   且重试仅作用于非限步完整求解并保留结果择优与写回恢复逻辑。
"""

import inspect
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from secore import fluid_se
from secore.ac_se import ACStateEstimator
from secore.fluid_se import FluidStateEstimator
from tests.test_se_consistency import SE_PARAMS, _generate_ac_case


def test_active_measurements_object_reuses_cached_plan_tables(tmp_path: Path):
    ac_e, ac_m = _generate_ac_case(18, tmp_path, seed=2041, inject_bad=False)
    est = ACStateEstimator(e_file=ac_e, meas_file=ac_m, parameters=SE_PARAMS, flat_start=True)
    est.prepare()
    active_tables = est._active_measurement_plan_tables_ref()
    assert est._measurement_plan_tables_for(est.active_measurements) is active_tables
    assert est._measurement_plan_tables_for(None) is active_tables

    x0 = est.initial_state()
    z_none = est.evaluate(x0)
    z_obj = est.evaluate(x0, est.active_measurements)
    assert np.array_equal(z_none, z_obj)
    H_none = est.jacobian_sparse(x0).tocsr()
    H_obj = est.jacobian_sparse(x0, est.active_measurements).tocsr()
    assert H_none.shape == H_obj.shape
    assert abs(H_none - H_obj).max() == 0.0


def _fake_fluid(flat_start: bool, x_model):
    est = FluidStateEstimator.__new__(FluidStateEstimator)
    est.prepared = True
    est.params = SimpleNamespace(flat_start=flat_start)
    x_flat = np.zeros(4, dtype=np.float64)
    est.initial_state = lambda flat_start=None: (
        x_flat.copy() if (flat_start if flat_start is not None else est.params.flat_start) else np.asarray(x_model).copy()
    )
    return est, x_flat


def test_fluid_flat_start_retry_seed_conditions():
    x_model = np.array([1.0, 0.5, 0.25, 0.125], dtype=np.float64)

    # 平启动参数 + 未显式初值：返回模型初值
    est, x_flat = _fake_fluid(True, x_model)
    seed = est._flat_start_retry_seed(None)
    assert seed is not None and np.array_equal(seed, x_model)

    # 显式传入平启动初值：返回模型初值
    assert np.array_equal(est._flat_start_retry_seed(x_flat), x_model)

    # 显式传入非平启动初值：不提供种子
    assert est._flat_start_retry_seed(x_model) is None

    # 非平启动参数且未显式初值：不提供种子
    est2, _ = _fake_fluid(False, x_model)
    assert est2._flat_start_retry_seed(None) is None

    # 模型初值与平启动相同：不提供种子
    est3, x_flat3 = _fake_fluid(True, np.zeros(4))
    assert est3._flat_start_retry_seed(None) is None


def test_fluid_estimate_flat_stall_retry_guards_present():
    src = inspect.getsource(fluid_se.FluidStateEstimator.estimate)
    # 仅非限步完整求解停滞时才构造种子（正常收敛零开销）；种子须在写回网络模型前取得；重试仅一次且未改善时恢复首次结果与写回
    assert "and _max_iter_cap is None" in src
    assert "_allow_flat_stall_retry=False" in src
    assert "self.result = result" in src
    seed_pos = src.index("flat_retry_seed = self._flat_start_retry_seed(x0)")
    assert seed_pos < src.index("self._write_back_state(x)")
