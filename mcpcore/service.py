"""综合能源系统分析核心业务无状态封装层（Python >=3.11 兼容）。

将仓库内的核心分析能力封装为结构化 JSON 字典接口，供 MCP Server 与外部调用方复用：
- 环境能力与数据文件发现（``get_system_capabilities``、``list_project_data_files``）
- E-file 结构检视与算法参数读取（``inspect_efile``、``get_algorithm_parameters``）
- 交直流及气/热/氢/水/蒸汽多能统一潮流计算与病态潮流三阶段求解/可解性判别/最小代价恢复（``run_power_flow``、``screen_power_flow_solvability``、``restore_power_flow_feasibility``）
- 多能/交直流状态估计、坏数据辨识与预过滤/可观测性诊断（``run_state_estimation``、``analyze_observability_and_prefilter``）
- N-0 越限与 N-1 预想故障开断静态安全分析（``run_contingency_analysis``）
- 多柴发与构网型储能一次调频时域仿真（``simulate_frequency_response``）
- E-file 厂站接线正交拓扑 SVG 绘图（``render_station_svg``）
"""

from __future__ import annotations

import contextlib
from collections import Counter
from dataclasses import asdict, is_dataclass
import math
from pathlib import Path
import platform
import sys
import tempfile
import time
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
for _p in (ROOT_DIR, ROOT_DIR / "lfcore", ROOT_DIR / "model"):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

from algorithm_parameters import (  # noqa: E402
    DEFAULT_LF_PARAMETER_FILE,
    DEFAULT_SE_PARAMETER_FILE,
    PowerFlowParameters,
    StateEstimationParameters,
    load_lf_parameters,
    load_se_parameters,
)
from efile_read import EBook  # noqa: E402
from paths import (  # noqa: E402
    DATA_DIR,
    LF_PARAMETER_DIR,
    MEAS_DATA_DIR,
    MODEL_DATA_DIR,
    PROJECT_ROOT,
    SE_PARAMETER_DIR,
    resolve_project_file,
)


def _clean_json(value: Any) -> Any:
    """将 numpy/Path/dataclass/非有限浮点递归清洗为严格合法的 JSON 原生类型。"""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        py_val = value.item()
        if isinstance(py_val, float) and not math.isfinite(py_val):
            return None
        return py_val
    if isinstance(value, np.ndarray):
        return [_clean_json(x) for x in value.tolist()]
    if is_dataclass(value) and not isinstance(value, type):
        return _clean_json(asdict(value))
    if isinstance(value, dict):
        if hasattr(value, "_ensure") and callable(value._ensure):
            value._ensure()
        return {str(k): _clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean_json(v) for v in value]
    return str(value)


def _clamp_max_rows(max_rows: int, *, default: int = 100, upper: int = 2000) -> int:
    """限制返回行数避免万节点算例撑爆 AI 上下文窗口；显式拒绝布尔值伪装整数。"""
    if isinstance(max_rows, bool):
        raise ValueError("max_rows 必须为整数而非布尔值")
    try:
        n = int(max_rows)
    except (TypeError, ValueError):
        return default
    if n < 0:
        return 0
    return min(n, upper)


def _default_lf_parameters() -> PowerFlowParameters:
    """返回不依赖外部 lf.para 文件的标准潮流默认参数。"""
    return PowerFlowParameters(
        tol=1e-6,
        max_iter=50,
        min_voltage=1e-6,
        divergence_threshold=1e8,
    )


def _default_se_parameters() -> StateEstimationParameters:
    """返回不依赖外部 se.para 文件的标准状态估计默认参数。"""
    return StateEstimationParameters(
        tol=1e-6,
        max_iter=200,
        diff_step=1e-6,
        flat_start=False,
        bad_threshold=3.0,
        max_remove=None,
        targeted_pseudo_measurement_max=200000,
        targeted_pseudo_measurement_redundancy_ratio=0.0,
        targeted_pseudo_measurement_step=10,
        voltage_floor=0.05,
        min_current_voltage=0.1,
        power_flow_tol=1e-6,
        power_flow_max_iter=50,
        power_flow_min_voltage=1e-6,
    )


_PROTECTED_SOURCE_SUBDIRS = frozenset(
    {
        ".git",
        "secore",
        "lfcore",
        "cacore",
        "model",
        "mcpcore",
        "drawcore",
        "simu",
        "tests",
        "scripts",
        "benchmarks",
        "docs",
        "__pycache__",
    }
)
_MCP_WRITE_SUFFIXES = frozenset({".e", ".svg", ".rslt", ".n0rslt", ".n1rslt", ".txt", ".json", ".csv"})
_MCP_READ_SUFFIXES = frozenset(
    {".e", ".meas", ".para", ".calmt", ".limit", ".mat", ".m", ".rslt", ".n0rslt", ".n1rslt", ".svg", ".txt", ".json", ".csv"}
)
_MCP_FORBIDDEN_READ_SUFFIXES = frozenset(
    {".py", ".pyc", ".pyo", ".pyd", ".cpp", ".c", ".h", ".hpp", ".dll", ".so", ".env", ".pem", ".key", ".p12"}
)


def _allowed_mcp_roots() -> Tuple[Path, ...]:
    """返回 MCP 文件只读/扫描允许访问的根目录白名单（不含项目顶层源码根，仅开放 data、独立参数目录、临时目录及显式授权目录）。"""
    import os

    proj_root = PROJECT_ROOT.resolve()
    roots: List[Path] = [DATA_DIR.resolve()]
    for param_dir in (LF_PARAMETER_DIR, SE_PARAMETER_DIR):
        try:
            rp = param_dir.resolve()
        except OSError:
            continue
        if rp != proj_root:
            roots.append(rp)
    strict_temp = os.environ.get("HYBRID_MCP_STRICT_TEMP", "").strip().lower() in {"1", "true", "yes"}
    if strict_temp:
        roots.append((Path(tempfile.gettempdir()) / "hybrid_mcp_workspace").resolve())
    else:
        roots.append(Path(tempfile.gettempdir()).resolve())
    for env_key in ("HYBRID_MCP_ALLOWED_DIRS", "HYBRID_MCP_OUTPUT_DIRS"):
        extra_env = os.environ.get(env_key, "").strip()
        if extra_env:
            for chunk in extra_env.split(os.pathsep):
                part = chunk.strip()
                if part:
                    try:
                        roots.append(Path(part).expanduser().resolve())
                    except OSError:
                        continue
    dedup: List[Path] = []
    seen = set()
    for r in roots:
        if r not in seen:
            seen.add(r)
            dedup.append(r)
    return tuple(dedup)


def _allowed_mcp_exact_read_files() -> Tuple[Path, ...]:
    """返回项目级默认参数文件的精确只读白名单（避免放开整个 PROJECT_ROOT 顶层目录）。"""
    exact: List[Path] = []
    for p in (DEFAULT_LF_PARAMETER_FILE, DEFAULT_SE_PARAMETER_FILE):
        try:
            exact.append(p.resolve())
        except OSError:
            continue
    return tuple(exact)


def _allowed_mcp_write_roots() -> Tuple[Path, ...]:
    """返回 MCP 文件写入允许访问的目录白名单（仅限 data、临时目录及显式环境变量授权输出目录，严禁覆写源码与 .git）。"""
    import os

    strict_temp = os.environ.get("HYBRID_MCP_STRICT_TEMP", "").strip().lower() in {"1", "true", "yes"}
    temp_root = (
        (Path(tempfile.gettempdir()) / "hybrid_mcp_workspace").resolve()
        if strict_temp
        else Path(tempfile.gettempdir()).resolve()
    )
    roots: List[Path] = [DATA_DIR.resolve(), temp_root]
    extra_env = os.environ.get("HYBRID_MCP_OUTPUT_DIRS", "").strip()
    if extra_env:
        for chunk in extra_env.split(os.pathsep):
            part = chunk.strip()
            if part:
                try:
                    roots.append(Path(part).expanduser().resolve())
                except OSError:
                    continue
    dedup: List[Path] = []
    seen = set()
    for r in roots:
        if r not in seen:
            seen.add(r)
            dedup.append(r)
    return tuple(dedup)


def _has_forbidden_hidden_segment(rel_path: Path) -> bool:
    """检查相对于允许根目录的子路径中是否包含隐藏点文件/目录或 .env 敏感名。"""
    for part in rel_path.parts:
        low = part.lower()
        if low.startswith(".") or ".env" in low:
            return True
    return False


def _validate_mcp_path(
    path: str | Path,
    *,
    label: str,
    resolve_project: bool = True,
    for_write: bool = False,
    expect_dir: bool = False,
    allowed_suffixes: Optional[Sequence[str]] = None,
) -> Path:
    """校验 MCP 工具读写路径位于对应白名单内，禁止 Path Traversal、符号链接逃逸、隐藏敏感文件(.env等)读取与覆写项目源码。"""
    raw_p = Path(path)
    if resolve_project:
        candidate = resolve_project_file(path)
    elif for_write and not raw_p.is_absolute():
        candidate = PROJECT_ROOT / raw_p
    else:
        candidate = raw_p
    raw_expanded = candidate.expanduser()
    try:
        # 悬空符号链接 exists() 返回 False，直接判断 is_symlink() 防止先建悬空链接再写入目标外文件
        if for_write and raw_expanded.is_symlink():
            raise PermissionError(f"{label}禁止通过符号链接写入: {path}")
        resolved = raw_expanded.resolve(strict=False)
    except OSError as exc:
        raise ValueError(f"{label}路径非法: {path}") from exc

    roots = _allowed_mcp_write_roots() if for_write else _allowed_mcp_roots()
    matched_root: Optional[Path] = None
    for root in roots:
        try:
            if resolved.is_relative_to(root):
                matched_root = root
                break
        except ValueError:
            continue
    is_exact_allowed_file = (
        (not for_write)
        and (not expect_dir)
        and (resolved in _allowed_mcp_exact_read_files())
    )
    if matched_root is None and not is_exact_allowed_file:
        raise PermissionError(f"{label}路径越出允许{'写入' if for_write else '访问'}目录范围: {path}")

    if matched_root is not None:
        rel_from_root = resolved.relative_to(matched_root)
        if _has_forbidden_hidden_segment(rel_from_root):
            raise PermissionError(f"{label}禁止访问隐藏或敏感路径: {path}")

    fname_low = resolved.name.lower()
    if fname_low.startswith(".") or ".env" in fname_low:
        raise PermissionError(f"{label}禁止访问隐藏或凭据文件: {path}")

    proj_root = PROJECT_ROOT.resolve()
    try:
        rel_proj = resolved.relative_to(proj_root)
    except ValueError:
        rel_proj = None

    if not expect_dir and resolved.exists() and resolved.is_dir():
        raise ValueError(f"{label}路径指向目录而非文件: {resolved.name}")

    if for_write:
        if rel_proj is not None:
            if rel_proj.parts and rel_proj.parts[0].lower() in _PROTECTED_SOURCE_SUBDIRS:
                raise PermissionError(f"{label}禁止写入受保护项目目录: {path}")
            if len(rel_proj.parts) == 1:
                raise PermissionError(f"{label}禁止直接写入项目根目录: {path}")
        suffix = resolved.suffix.lower()
        valid_suffixes = (
            {s.lower() if s.startswith(".") else f".{s.lower()}" for s in allowed_suffixes}
            if allowed_suffixes is not None
            else _MCP_WRITE_SUFFIXES
        )
        if suffix not in valid_suffixes:
            raise PermissionError(f"{label}输出文件扩展名 {suffix!r} 不在允许列表 {sorted(valid_suffixes)} 内")
    else:
        # 只读路径同步拦截 .git/源码目录与非白名单敏感文件，防止通过只读工具读取仓库源码或无后缀/点文件凭据
        if rel_proj is not None and rel_proj.parts and rel_proj.parts[0].lower() in _PROTECTED_SOURCE_SUBDIRS:
            raise PermissionError(f"{label}禁止读取受保护项目目录: {path}")
        if not expect_dir:
            suffix = resolved.suffix.lower()
            valid_read_suffixes = (
                {s.lower() if s.startswith(".") else f".{s.lower()}" for s in allowed_suffixes}
                if allowed_suffixes is not None
                else _MCP_READ_SUFFIXES
            )
            if suffix in _MCP_FORBIDDEN_READ_SUFFIXES or suffix not in valid_read_suffixes:
                raise PermissionError(f"{label}禁止读取非数据文件类型 {suffix!r}: {path}")
    return resolved


def _resolve_lf_parameters(
    parameter_file: Optional[str] = None,
    *,
    tol: Optional[float] = None,
    max_iter: Optional[int] = None,
    min_voltage: Optional[float] = None,
) -> Tuple[PowerFlowParameters, str]:
    """加载潮流参数并应用覆盖项；默认参数文件不存在时自动回退内置默认值。"""
    if parameter_file:
        p = _validate_mcp_path(parameter_file, label="潮流参数文件")
        if not p.exists():
            raise FileNotFoundError(f"未找到潮流参数文件: {parameter_file}")
        base = load_lf_parameters(p)
        src = str(p)
    elif DEFAULT_LF_PARAMETER_FILE.exists():
        base = load_lf_parameters(DEFAULT_LF_PARAMETER_FILE)
        src = str(DEFAULT_LF_PARAMETER_FILE)
    else:
        base = _default_lf_parameters()
        src = "builtin_default"
    for _pname, _pval in (("tol", tol), ("max_iter", max_iter), ("min_voltage", min_voltage)):
        if isinstance(_pval, bool):
            raise ValueError(f"潮流参数 {_pname} 必须为数值而非布尔值")
    eff_max_iter = int(base.max_iter if max_iter is None else max_iter)
    if eff_max_iter < 1 or eff_max_iter > 10_000:
        raise ValueError(f"潮流参数 max_iter 超出安全范围 [1, 10000]: {eff_max_iter}")
    return (
        PowerFlowParameters(
            tol=float(base.tol if tol is None else tol),
            max_iter=eff_max_iter,
            min_voltage=float(base.min_voltage if min_voltage is None else min_voltage),
            divergence_threshold=float(base.divergence_threshold),
            zero_impedance_threshold=float(base.zero_impedance_threshold),
        ),
        src,
    )


def _resolve_se_parameters(
    parameter_file: Optional[str] = None,
    *,
    tol: Optional[float] = None,
    max_iter: Optional[int] = None,
    flat_start: Optional[bool] = None,
    bad_threshold: Optional[float] = None,
    max_remove: Optional[int] = None,
    max_remove_per_round: Optional[int] = None,
    enable_measurement_prefilter: Optional[bool] = None,
) -> Tuple[StateEstimationParameters, str]:
    """加载状态估计参数并应用覆盖项；默认参数文件不存在时自动回退内置默认值。"""
    if parameter_file:
        p = _validate_mcp_path(parameter_file, label="状态估计参数文件")
        if not p.exists():
            raise FileNotFoundError(f"未找到状态估计参数文件: {parameter_file}")
        base = load_se_parameters(p)
        src = str(p)
    elif DEFAULT_SE_PARAMETER_FILE.exists():
        base = load_se_parameters(DEFAULT_SE_PARAMETER_FILE)
        src = str(DEFAULT_SE_PARAMETER_FILE)
    else:
        base = _default_se_parameters()
        src = "builtin_default"
    for _pname, _pval in (
        ("tol", tol),
        ("max_iter", max_iter),
        ("bad_threshold", bad_threshold),
        ("max_remove", max_remove),
        ("max_remove_per_round", max_remove_per_round),
    ):
        if isinstance(_pval, bool):
            raise ValueError(f"状态估计参数 {_pname} 必须为数值而非布尔值")
    overrides: Dict[str, Any] = {}
    if tol is not None:
        overrides["tol"] = float(tol)
    if max_iter is not None:
        _se_mi = int(max_iter)
        if _se_mi < 1 or _se_mi > 10_000:
            raise ValueError(f"状态估计参数 max_iter 超出安全范围 [1, 10000]: {_se_mi}")
        overrides["max_iter"] = _se_mi
    if flat_start is not None:
        overrides["flat_start"] = flat_start
    if bad_threshold is not None:
        overrides["bad_threshold"] = float(bad_threshold)
    if max_remove is not None:
        overrides["max_remove"] = int(max_remove)
    if max_remove_per_round is not None:
        overrides["max_remove_per_round"] = int(max_remove_per_round)
    if enable_measurement_prefilter is not None:
        overrides["enable_measurement_prefilter"] = enable_measurement_prefilter
    eff = base.with_overrides(**overrides) if overrides else base
    return eff, src


@contextlib.contextmanager
def _materialize_input_file(
    file_path: Optional[str],
    inline_text: Optional[str],
    *,
    suffix: str,
    label: str,
) -> Iterator[Path]:
    """支持本地路径或内联文本输入的上下文管理器，内联文本自动落盘临时文件并清理。"""
    if file_path and inline_text is not None:
        raise ValueError(f"{label} 不能同时指定文件路径与内联文本，请二选一。")
    if file_path:
        resolved = _validate_mcp_path(file_path, label=label)
        if not resolved.exists():
            raise FileNotFoundError(f"未找到{label}: {file_path} (解析路径: {resolved})")
        yield resolved
        return
    if inline_text is not None:
        if not isinstance(inline_text, str):
            raise ValueError(f"{label} 内联文本必须为字符串。")
        if "\x00" in inline_text:
            raise ValueError(f"{label} 内联文本包含非法 NUL 字节。")
        if len(inline_text.encode("utf-8")) > 64 * 1024 * 1024:
            raise ValueError(f"{label} 内联文本超过 64 MB 安全上限。")
        with tempfile.TemporaryDirectory(prefix="energy_mcp_") as tmp_dir:
            tmp_path = Path(tmp_dir) / f"inline{suffix}"
            tmp_path.write_text(inline_text, encoding="utf-8")
            yield tmp_path
        return
    raise ValueError(f"必须提供{label}的文件路径或内联文本。")


def get_system_capabilities() -> Dict[str, Any]:
    """返回当前综合能源分析引擎的运行环境、Python 版本、加速内核及支持能力清单。"""
    from secore.mkl_pardiso import is_mkl_pardiso_available
    from secore.native_kernels import is_native_kernels_available

    cholmod_ok = False
    try:
        from secore.se_math import CHOLMOD_ANALYZE_AAT, CHOLMOD_CHOLESKY_AAT

        cholmod_ok = bool(CHOLMOD_ANALYZE_AAT is not None or CHOLMOD_CHOLESKY_AAT is not None)
    except Exception:
        cholmod_ok = False

    import importlib.metadata as _meta

    try:
        mcp_sdk_ver = _meta.version("mcp")
    except Exception:
        mcp_sdk_ver = "unknown"

    return _clean_json(
        {
            "service_name": "hybrid-energy-analysis",
            "python_version": platform.python_version(),
            "python_requirement": ">=3.11",
            "mcp_sdk_version": mcp_sdk_ver,
            "mcp_protocol_version": "2026-07-28",
            "platform": platform.platform(),
            "project_root": str(PROJECT_ROOT),
            "accelerators": {
                "native_cpp_kernels": bool(is_native_kernels_available()),
                "mkl_pardiso": bool(is_mkl_pardiso_available()),
                "cholmod_aat": bool(cholmod_ok),
            },
            "supported_domains": [
                "ac_electric",
                "dc_electric",
                "hybrid_ac_dc",
                "natural_gas",
                "district_heat",
                "hydrogen_hydro",
                "steam",
                "water",
                "multi_energy_coupled",
            ],
            "capabilities": [
                "power_flow",
                "ill_conditioned_power_flow",
                "solvability_screening_and_restoration",
                "state_estimation",
                "observability_analysis",
                "measurement_prefilter",
                "bad_data_identification",
                "n1_contingency_analysis",
                "primary_frequency_response",
                "station_svg_rendering",
                "efile_inspection",
            ],
            "default_paths": {
                "data_dir": str(DATA_DIR),
                "data_dir_exists": DATA_DIR.exists(),
                "lf_parameter_file": str(DEFAULT_LF_PARAMETER_FILE),
                "lf_parameter_exists": DEFAULT_LF_PARAMETER_FILE.exists(),
                "se_parameter_file": str(DEFAULT_SE_PARAMETER_FILE),
                "se_parameter_exists": DEFAULT_SE_PARAMETER_FILE.exists(),
            },
        }
    )


def list_project_data_files(
    directory: Optional[str] = None,
    *,
    extensions: Optional[Sequence[str]] = None,
    max_files: int = 200,
) -> Dict[str, Any]:
    """扫描项目 data 目录或指定目录下可用的 E-file 模型、量测、参数与限值文件。"""
    import os

    base_dir = _validate_mcp_path(directory, label="扫描目录", expect_dir=True) if directory else DATA_DIR
    limit = _clamp_max_rows(max_files, default=200, upper=2000)
    if extensions is None:
        raw_ext_set = {".e", ".meas", ".para", ".calmt", ".m", ".svg"}
    else:
        ext_iter = [extensions] if isinstance(extensions, str) else list(extensions)
        raw_ext_set = {
            e.lower() if e.startswith(".") else f".{e.lower()}"
            for e in ext_iter
            if str(e).strip()
        }
    # 严格限制在只读数据文件白名单内，禁止枚举源码、二进制、无后缀或凭据文件
    ext_set = (raw_ext_set & _MCP_READ_SUFFIXES) - _MCP_FORBIDDEN_READ_SUFFIXES
    if not base_dir.exists() or not base_dir.is_dir():
        return _clean_json(
            {
                "directory": str(base_dir),
                "exists": False,
                "total_files": 0,
                "truncated": False,
                "files": [],
            }
        )
    matched: List[Dict[str, Any]] = []
    total = 0
    resolved_base = base_dir.resolve()
    proj_root = PROJECT_ROOT.resolve()
    discovered: List[Path] = []
    max_walk_depth = 8
    max_walk_entries = 10000
    walk_entries = 0
    base_parts_len = len(resolved_base.parts)
    for root_str, dir_names, file_names in os.walk(resolved_base):
        root_path = Path(root_str)
        cur_depth = len(root_path.parts) - base_parts_len
        if cur_depth >= max_walk_depth or walk_entries >= max_walk_entries:
            dir_names[:] = []
            if walk_entries >= max_walk_entries:
                break
        # 实时剪枝跳过受保护源码目录及 .git / __pycache__，禁止遍历仓库源码
        pruned_dirs: List[str] = []
        if cur_depth < max_walk_depth:
            for dname in sorted(dir_names):
                dlow = dname.lower()
                if dlow.startswith(".") or dlow in {"__pycache__", "venv"}:
                    continue
                cand_dir = root_path / dname
                try:
                    # 无条件解析真实目标目录并验证位于允许根目录内，彻底阻断 symlink 与 Windows NTFS Junction 越界枚举
                    target_dir = cand_dir.resolve(strict=False)
                    if not target_dir.is_relative_to(resolved_base):
                        continue
                    rel_d = target_dir.relative_to(proj_root)
                    if rel_d.parts and rel_d.parts[0].lower() in _PROTECTED_SOURCE_SUBDIRS:
                        continue
                except ValueError:
                    pass
                except OSError:
                    continue
                pruned_dirs.append(dname)
        dir_names[:] = pruned_dirs
        for fname in sorted(file_names):
            walk_entries += 1
            if walk_entries > max_walk_entries:
                break
            flow = fname.lower()
            if flow.startswith(".") or ".env" in flow:
                continue
            discovered.append(root_path / fname)
        if walk_entries >= max_walk_entries:
            break

    for path in sorted(discovered):
        try:
            if path.is_symlink():
                target = path.resolve(strict=True)
                if not target.is_relative_to(resolved_base):
                    continue
                target_rel = target.relative_to(resolved_base)
                if _has_forbidden_hidden_segment(target_rel) or ".env" in target.name.lower():
                    continue
                try:
                    target_proj_rel = target.relative_to(proj_root)
                    if target_proj_rel.parts and target_proj_rel.parts[0].lower() in _PROTECTED_SOURCE_SUBDIRS:
                        continue
                except ValueError:
                    pass
                if target.suffix.lower() in _MCP_FORBIDDEN_READ_SUFFIXES:
                    continue
            if not path.is_file():
                continue
            suf = path.suffix.lower()
            if suf in _MCP_FORBIDDEN_READ_SUFFIXES or suf not in ext_set:
                continue
            size_bytes = path.stat().st_size
        except OSError:
            continue
        total += 1
        if len(matched) < limit:
            try:
                rel = str(path.relative_to(PROJECT_ROOT))
            except ValueError:
                rel = str(path)
            matched.append(
                {
                    "path": str(path),
                    "relative_path": rel,
                    "extension": path.suffix.lower(),
                    "size_bytes": size_bytes,
                }
            )
    return _clean_json(
        {
            "directory": str(base_dir),
            "exists": True,
            "total_files": total,
            "truncated": total > len(matched),
            "files": matched,
        }
    )


def inspect_efile(
    *,
    file_path: Optional[str] = None,
    efile_text: Optional[str] = None,
    table_names: Optional[Sequence[str]] = None,
    preview_rows: int = 10,
) -> Dict[str, Any]:
    """解析 E-file 文件或内联文本，返回各数据表的字段列表、行数统计及前若干行预览。"""
    limit = _clamp_max_rows(preview_rows, default=10, upper=500)
    if table_names is None:
        want_tables = None
    elif isinstance(table_names, str):
        want_tables = {table_names}
    else:
        want_tables = set(table_names)
    with _materialize_input_file(file_path, efile_text, suffix=".e", label="E-file") as path:
        book = EBook(path)
        merged_blocks = book.to_dict()
        tables: List[Dict[str, Any]] = []
        total_rows = 0
        for name, blk in merged_blocks.items():
            blk_rows = list(blk.get("data") or [])
            row_count = len(blk_rows)
            total_rows += row_count
            if want_tables is not None and name not in want_tables:
                continue
            tables.append(
                {
                    "table_name": name,
                    "headers": list(blk.get("header_list") or []),
                    "row_count": row_count,
                    "preview_rows": blk_rows[:limit] if limit > 0 else [],
                    "truncated": row_count > limit,
                }
            )
        return _clean_json(
            {
                "source": str(path) if file_path else "<inline>",
                "table_count": len(merged_blocks),
                "total_rows": total_rows,
                "filtered_table_count": len(tables),
                "tables": tables,
            }
        )


def get_algorithm_parameters(
    kind: str = "all",
    *,
    lf_parameter_file: Optional[str] = None,
    se_parameter_file: Optional[str] = None,
) -> Dict[str, Any]:
    """读取潮流计算（``lf``）与/或状态估计（``se``）算法参数配置。"""
    mode = str(kind or "all").strip().lower()
    if mode not in {"lf", "se", "all"}:
        raise ValueError(f"不支持的参数类别: {kind!r}，可选值为 'lf' / 'se' / 'all'。")
    result: Dict[str, Any] = {"kind": mode}
    if mode in {"lf", "all"}:
        lf_params, lf_src = _resolve_lf_parameters(lf_parameter_file)
        result["lf"] = {"source": lf_src, "parameters": asdict(lf_params)}
    if mode in {"se", "all"}:
        se_params, se_src = _resolve_se_parameters(se_parameter_file)
        se_dict = asdict(se_params)
        se_dict.pop("_explicit_pseudo_max", None)
        result["se"] = {"source": se_src, "parameters": se_dict}
    return _clean_json(result)


def run_power_flow(
    *,
    model_file: Optional[str] = None,
    model_text: Optional[str] = None,
    parameter_file: Optional[str] = None,
    tol: Optional[float] = None,
    max_iter: Optional[int] = None,
    min_voltage: Optional[float] = None,
    linear_solver: Optional[str] = None,
    solver_mode: str = "auto",
    enforce_q_limits: bool = False,
    result_mode: str = "full",
    max_rows: int = 100,
) -> Dict[str, Any]:
    """执行交直流及气/热/氢/水/蒸汽多能统一潮流计算，支持标准 NR / ESPR 病态求解与无功限值 PV–PQ 切换。"""
    from lfcore.hybrid_lf import HybridPowerFlowCalc, _read_lf_network_from_file

    t0 = time.perf_counter()
    limit = _clamp_max_rows(max_rows, default=100, upper=2000)
    mode = str(result_mode or "full").strip().lower()
    if mode not in {"full", "array", "summary", "none"}:
        raise ValueError(f"不支持的 result_mode: {result_mode!r}")
    s_mode = str(solver_mode or "auto").strip().lower()
    if s_mode not in {"auto", "standard", "espr"}:
        raise ValueError(f"不支持的 solver_mode: {solver_mode!r}，可选 'auto' / 'standard' / 'espr'")

    lf_params, para_src = _resolve_lf_parameters(
        parameter_file,
        tol=tol,
        max_iter=max_iter,
        min_voltage=min_voltage,
    )

    with _materialize_input_file(model_file, model_text, suffix=".e", label="潮流模型文件") as path:
        network = _read_lf_network_from_file(path)
        calc = HybridPowerFlowCalc(
            network,
            parameters=lf_params,
            tol=lf_params.tol,
            max_iter=lf_params.max_iter,
            min_voltage=lf_params.min_voltage,
            linear_solver=linear_solver,
            result_mode=mode,
            verbose=False,
            solver_mode=s_mode,
        )
        q_limit_summary: Optional[Dict[str, Any]] = None
        if enforce_q_limits:
            calc.prepare()
            has_fluid = bool(getattr(calc, "fluid_calcs", None))
            if has_fluid:
                from lfcore.multi_energy_ill_solver import solve_me_with_q_limits

                ql_res = solve_me_with_q_limits(calc, tol=lf_params.tol)
            else:
                from lfcore.ill_conditioned_solver import solve_hybrid_with_q_limits

                ql_res = solve_hybrid_with_q_limits(calc, tol=lf_params.tol)
            rc = 0 if bool(getattr(ql_res, "converged", False)) else 1
            calc.converged = bool(getattr(ql_res, "converged", False))
            q_limit_summary = {
                "converged": bool(getattr(ql_res, "converged", False)),
                "passes": int(getattr(ql_res, "passes", 0)),
                "switched_to_pq": _clean_json(getattr(ql_res, "switched_to_pq", [])),
                "reverted_to_pv": _clean_json(getattr(ql_res, "reverted_to_pv", [])),
                "lib_detected": bool(getattr(ql_res, "lib_detected", False)),
                "failure_reason": getattr(ql_res, "failure_reason", None),
            }
        else:
            rc = calc.run()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        res = getattr(calc, "lf_result", None)
        espr_diag = getattr(calc, "espr_diagnostics", None)

        summary: Dict[str, Any] = {
            "source": str(path) if model_file else "<inline>",
            "parameter_source": para_src,
            "solver_mode": s_mode,
            "enforce_q_limits": bool(enforce_q_limits),
            "return_code": int(rc),
            "converged": bool(calc.converged),
            "iterations": int(calc.iterations),
            "norm_f": float(calc.normF),
            "failure_reason": getattr(calc, "failure_reason", None),
            "elapsed_ms": round(elapsed_ms, 2),
            "espr_diagnostics": _clean_json(espr_diag) if espr_diag is not None else None,
            "q_limits": q_limit_summary,
            "subsystems": {},
        }

        def _sum_alive_p(items) -> float:
            total = 0.0
            for obj in items:
                raw_rs = getattr(obj, "run_stat", 1)
                try:
                    rs_int = int(float(1 if raw_rs in (None, "") else raw_rs))
                except (TypeError, ValueError):
                    rs_int = 0
                if rs_int != 1 or not bool(getattr(obj, "is_alive", True)):
                    continue
                p_val = getattr(obj, "p", None)
                if p_val is None:
                    continue
                try:
                    pf = float(p_val)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(pf):
                    total += pf
            return float(total)

        if res is not None:
            if res.ac_calc is not None:
                ac_nodes = list(res.ac_network.nodes) if res.ac_network is not None else []
                ac_gens = list(res.ac_network.generators) if res.ac_network is not None else []
                ac_loads = list(res.ac_network.loads) if res.ac_network is not None else []
                summary["subsystems"]["ac"] = {
                    "converged": bool(res.ac_calc.converged),
                    "iterations": int(res.ac_calc.iterations),
                    "norm_f": float(res.ac_calc.normF),
                    "node_count": len(ac_nodes),
                    "total_gen_p_pu": _sum_alive_p(ac_gens),
                    "total_load_p_pu": _sum_alive_p(ac_loads),
                    "nodes_preview": [
                        {
                            "idx": getattr(n, "idx", None),
                            "name": getattr(n, "name", ""),
                            "v_pu": getattr(n, "voltage", getattr(n, "v", None)),
                            "angle_rad": getattr(n, "angle", None),
                        }
                        for n in ac_nodes[:limit]
                    ],
                    "nodes_truncated": len(ac_nodes) > limit,
                }
            if res.dc_calc is not None:
                dc_nodes = list(res.dc_network.nodes) if res.dc_network is not None else []
                dc_gens = list(res.dc_network.generators) if res.dc_network is not None else []
                dc_loads = list(res.dc_network.loads) if res.dc_network is not None else []
                summary["subsystems"]["dc"] = {
                    "converged": bool(res.dc_calc.converged),
                    "iterations": int(res.dc_calc.iterations),
                    "norm_f": float(res.dc_calc.normF),
                    "node_count": len(dc_nodes),
                    "total_gen_p_pu": _sum_alive_p(dc_gens),
                    "total_load_p_pu": _sum_alive_p(dc_loads),
                    "nodes_preview": [
                        {
                            "idx": getattr(n, "idx", None),
                            "name": getattr(n, "name", ""),
                            "v_pu": getattr(n, "voltage", getattr(n, "v", None)),
                        }
                        for n in dc_nodes[:limit]
                    ],
                    "nodes_truncated": len(dc_nodes) > limit,
                }
            if res.fluid_calcs:
                fluid_summary: Dict[str, Any] = {}
                for fname, fcalc in res.fluid_calcs.items():
                    fnet = getattr(fcalc, "network", None)
                    fnodes = list(fnet.nodes) if fnet is not None else []
                    fedges = list(fnet.edges) if fnet is not None else []
                    p_arr = getattr(fcalc, "pressure", None)
                    t_arr = getattr(fcalc, "temperature", None)
                    ts_arr = getattr(fcalc, "supply_temperature", None)
                    tr_arr = getattr(fcalc, "return_temperature", None)
                    h_arr = getattr(fcalc, "enthalpy", None)

                    def _arr_val(arr_v, pos_i: int, fallback_v):
                        if arr_v is not None and pos_i < len(arr_v):
                            try:
                                fv = float(arr_v[pos_i])
                                return fv if math.isfinite(fv) else fallback_v
                            except (TypeError, ValueError):
                                return fallback_v
                        return fallback_v

                    nodes_preview_f: List[Dict[str, Any]] = []
                    for pos_n, n in enumerate(fnodes[:limit]):
                        entry_f: Dict[str, Any] = {
                            "idx": getattr(n, "idx", None),
                            "name": getattr(n, "name", ""),
                            "pressure": _arr_val(p_arr, pos_n, getattr(n, "pressure", getattr(n, "p", None))),
                            "temperature": _arr_val(t_arr, pos_n, getattr(n, "temperature", getattr(n, "t", None))),
                            "enthalpy": _arr_val(h_arr, pos_n, getattr(n, "enthalpy", getattr(n, "h", None))),
                        }
                        if ts_arr is not None and pos_n < len(ts_arr):
                            entry_f["supply_temperature"] = _arr_val(ts_arr, pos_n, getattr(n, "supply_temperature", None))
                        if tr_arr is not None and pos_n < len(tr_arr):
                            entry_f["return_temperature"] = _arr_val(tr_arr, pos_n, getattr(n, "return_temperature", None))
                        nodes_preview_f.append(entry_f)

                    fluid_summary[str(fname)] = {
                        "converged": bool(fcalc.converged),
                        "iterations": int(fcalc.iterations),
                        "norm_f": float(fcalc.normF),
                        "node_count": len(fnodes),
                        "edge_count": len(fedges),
                        "nodes_preview": nodes_preview_f,
                        "nodes_truncated": len(fnodes) > limit,
                    }
                summary["subsystems"]["fluid"] = fluid_summary
            if res.couplings:
                summary["couplings"] = [
                    {
                        "table_name": getattr(c, "table_name", ""),
                        "name": getattr(c, "name", ""),
                        "status": getattr(c, "status", ""),
                        "t1_value": getattr(c, "t1_value", None),
                        "t1_unit": getattr(c, "t1_unit", ""),
                        "t2_value": getattr(c, "t2_value", None),
                        "t2_unit": getattr(c, "t2_unit", ""),
                        "residual": getattr(c, "residual", None),
                    }
                    for c in res.couplings[:limit]
                ]
                summary["couplings_total"] = len(res.couplings)
                summary["couplings_truncated"] = len(res.couplings) > limit
        else:
            # result_mode="none" 或未构造完整 lf_result 时，直接从子计算器与数组字段提取分域收敛与规模摘要
            ac_calc_c = getattr(calc, "ac_calc", None)
            if ac_calc_c is not None:
                ac_res_c = getattr(ac_calc_c, "result", None)
                ac_ppc_c = getattr(ac_calc_c, "ppc", None) or {}
                ac_bus_c = ac_res_c.get("bus") if isinstance(ac_res_c, dict) else None
                if ac_bus_c is None and isinstance(ac_res_c, dict):
                    ac_bus_c = ac_res_c.get("node_id")
                if ac_bus_c is None and isinstance(ac_ppc_c, dict):
                    ac_bus_c = ac_ppc_c.get("bus")
                summary["subsystems"]["ac"] = {
                    "converged": bool(getattr(ac_calc_c, "converged", False)),
                    "iterations": int(getattr(ac_calc_c, "iterations", 0)),
                    "norm_f": float(getattr(ac_calc_c, "normF", float("nan"))),
                    "node_count": int(ac_bus_c.shape[0]) if hasattr(ac_bus_c, "shape") else (len(ac_bus_c) if ac_bus_c is not None else 0),
                }
            dc_calc_c = getattr(calc, "dc_calc", None)
            if dc_calc_c is not None:
                dc_res_c = getattr(dc_calc_c, "result", None)
                dc_ppc_c = getattr(dc_calc_c, "ppc", None) or {}
                dc_bus_c = dc_res_c.get("bus") if isinstance(dc_res_c, dict) else None
                if dc_bus_c is None and isinstance(dc_res_c, dict):
                    dc_bus_c = dc_res_c.get("node_id")
                if dc_bus_c is None and isinstance(dc_ppc_c, dict):
                    dc_bus_c = dc_ppc_c.get("bus")
                summary["subsystems"]["dc"] = {
                    "converged": bool(getattr(dc_calc_c, "converged", False)),
                    "iterations": int(getattr(dc_calc_c, "iterations", 0)),
                    "norm_f": float(getattr(dc_calc_c, "normF", float("nan"))),
                    "node_count": int(dc_bus_c.shape[0]) if hasattr(dc_bus_c, "shape") else (len(dc_bus_c) if dc_bus_c is not None else 0),
                }
            fluid_calcs_c = getattr(calc, "fluid_calcs", None) or {}
            if fluid_calcs_c:
                fluid_summary_c: Dict[str, Any] = {}
                for fname, fcalc in fluid_calcs_c.items():
                    fnet_c = getattr(fcalc, "network", None)
                    fluid_summary_c[str(fname)] = {
                        "converged": bool(getattr(fcalc, "converged", False)),
                        "iterations": int(getattr(fcalc, "iterations", 0)),
                        "norm_f": float(getattr(fcalc, "normF", float("nan"))),
                        "node_count": len(getattr(fnet_c, "nodes", ())) if fnet_c is not None else 0,
                        "edge_count": len(getattr(fnet_c, "edges", ())) if fnet_c is not None else 0,
                    }
                summary["subsystems"]["fluid"] = fluid_summary_c
            cpl_plans_c = getattr(calc, "energy_coupling_plans", None) or ()
            net_cpls_c = (
                getattr(getattr(calc, "multi_energy", None), "couplings", None)
                or getattr(getattr(calc, "network", None), "energy_couplings", None)
                or getattr(getattr(calc, "network", None), "couplings", None)
                or ()
            )
            raw_cpls_c = [getattr(p, "coupling", p) for p in cpl_plans_c] if cpl_plans_c else list(net_cpls_c)
            if raw_cpls_c:
                summary["couplings"] = [
                    {
                        "name": getattr(c, "name", ""),
                        "table_name": getattr(c, "table_name", ""),
                        "control_type": getattr(c, "control_type", ""),
                        "status": "active" if bool(getattr(c, "active", True)) else "inactive",
                    }
                    for c in raw_cpls_c[:limit]
                ]
                summary["couplings_total"] = len(raw_cpls_c)
                summary["couplings_truncated"] = len(raw_cpls_c) > limit

        return _clean_json(summary)


def run_state_estimation(
    *,
    model_file: Optional[str] = None,
    model_text: Optional[str] = None,
    meas_file: Optional[str] = None,
    meas_text: Optional[str] = None,
    parameter_file: Optional[str] = None,
    remove_bad_data: bool = True,
    flat_start: Optional[bool] = None,
    tol: Optional[float] = None,
    max_iter: Optional[int] = None,
    bad_threshold: Optional[float] = None,
    max_remove: Optional[int] = None,
    max_remove_per_round: Optional[int] = None,
    enable_measurement_prefilter: Optional[bool] = None,
    result_mode: str = "summary",
    output_e_file: Optional[str] = None,
    max_rows: int = 100,
) -> Dict[str, Any]:
    """执行完整的多能/交直流状态估计（预过滤、可观测性、伪量测、WLS 与坏数据辨识 BDR）。"""
    from secore.hybrid_se import HybridStateEstimator

    t0 = time.perf_counter()
    limit = _clamp_max_rows(max_rows, default=100, upper=2000)
    raw_mode = str(result_mode or "summary").strip().lower()
    if raw_mode not in {"full", "summary", "array", "none"}:
        raise ValueError(f"不支持的 result_mode: {result_mode!r}")
    eff_mode = "full" if output_e_file else raw_mode

    se_params, para_src = _resolve_se_parameters(
        parameter_file,
        tol=tol,
        max_iter=max_iter,
        flat_start=flat_start,
        bad_threshold=bad_threshold,
        max_remove=max_remove,
        max_remove_per_round=max_remove_per_round,
        enable_measurement_prefilter=enable_measurement_prefilter,
    )

    # 输出路径校验前移至计算前，非法输出路径立即拒绝零浪费
    validated_out_e: Optional[Path] = (
        _validate_mcp_path(
            output_e_file,
            label="状态估计输出文件",
            resolve_project=False,
            for_write=True,
            allowed_suffixes=(".e",),
        )
        if output_e_file
        else None
    )

    with (
        _materialize_input_file(model_file, model_text, suffix=".e", label="状态估计模型文件") as m_path,
        _materialize_input_file(meas_file, meas_text, suffix=".meas", label="状态估计量测文件") as z_path,
    ):
        estimator = HybridStateEstimator(
            e_file=m_path,
            meas_file=z_path,
            parameters=se_params,
            tol=se_params.tol,
            max_iter=se_params.max_iter,
            flat_start=se_params.flat_start,
            max_remove=se_params.max_remove,
            max_remove_per_round=se_params.max_remove_per_round,
            auto_prepare=False,
        )
        estimator.prepare()
        se_result = estimator.run(
            result_mode=eff_mode,
            remove_bad_data=bool(remove_bad_data),
            bad_threshold=float(se_params.bad_threshold),
            max_remove=se_params.max_remove,
            max_remove_per_round=se_params.max_remove_per_round,
            verbose=False,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        exported_path: Optional[str] = None
        if validated_out_e is not None and se_result is not None:
            validated_out_e.parent.mkdir(parents=True, exist_ok=True)
            se_result.write_e_file(validated_out_e)
            exported_path = str(validated_out_e.resolve())

        est_res = estimator.estimate_result
        me_res = getattr(estimator, "multi_energy_result", None)
        obs = estimator.observability_result
        removed_items = list(getattr(estimator, "removed_bad_data", None) or ())
        remaining_bad = list(getattr(estimator, "bad_items", None) or ())
        if not removed_items and not remaining_bad:
            seen_bd_keys = set()
            fallback_fluid_bad = []
            for fest_b in (getattr(estimator, "fluid_estimators", None) or {}).values():
                for it_b in (getattr(fest_b, "bad_data", None) or ()):
                    m_b = getattr(it_b, "measurement", None)
                    bk = (getattr(m_b, "idx", None), getattr(m_b, "name", ""), getattr(m_b, "meas_type", ""))
                    if bk not in seen_bd_keys:
                        seen_bd_keys.add(bk)
                        fallback_fluid_bad.append(it_b)
            if fallback_fluid_bad:
                if remove_bad_data:
                    removed_items = fallback_fluid_bad
                else:
                    remaining_bad = fallback_fluid_bad

        fluid_info: Dict[str, Any] = {}
        for fname, fest in (getattr(estimator, "fluid_estimators", None) or {}).items():
            fres = getattr(fest, "result", None)
            if fres is None:
                continue
            fobs = getattr(fres, "observability", None)
            fluid_info[str(fname)] = {
                "converged": bool(fres.converged),
                "observable": bool(fobs.observable) if fobs is not None else None,
                "rank": int(fobs.rank) if fobs is not None else None,
                "state_count": int(fobs.state_count) if fobs is not None else None,
                "iterations": int(fres.iterations),
                "residual_inf": float(fres.residual_inf),
                "bad_data_count": len(getattr(fest, "bad_data", None) or ()),
            }

        def _fmt_bad_item(item: Any) -> Dict[str, Any]:
            meas = getattr(item, "measurement", None)
            return {
                "idx": getattr(meas, "idx", None),
                "name": getattr(meas, "name", ""),
                "device_type": getattr(meas, "device_type", ""),
                "device_name": getattr(meas, "device_name", ""),
                "meas_type": getattr(meas, "meas_type", ""),
                "measured_value": getattr(item, "measured_value", getattr(meas, "value", None)),
                "estimated_value": getattr(item, "estimated_value", None),
                "residual": getattr(item, "residual", None),
                "normalized_residual": getattr(item, "normalized_residual", None),
            }

        stats_dict = asdict(se_result.statistics) if (se_result is not None and se_result.statistics is not None) else None
        payload: Dict[str, Any] = {
            "model_source": str(m_path) if model_file else "<inline>",
            "meas_source": str(z_path) if meas_file else "<inline>",
            "parameter_source": para_src,
            "elapsed_ms": round(elapsed_ms, 2),
            "converged": bool(me_res.converged) if me_res is not None else (bool(est_res.converged) if est_res is not None else False),
            "observable": bool(me_res.observable) if me_res is not None else (bool(obs.observable) if obs is not None else False),
            "statistics": stats_dict,
            "electric_estimate": (
                {
                    "converged": bool(est_res.converged),
                    "iterations": int(est_res.iterations),
                    "objective": float(est_res.objective),
                    "max_correction": float(est_res.max_correction),
                    "residual_inf": float(est_res.residual_inf),
                }
                if est_res is not None
                else None
            ),
            "observability": (
                {
                    "observable": bool(obs.observable),
                    "rank": int(obs.rank),
                    "state_count": int(obs.state_count),
                    "measurement_count": int(obs.measurement_count),
                    "deficiency": int(obs.deficiency),
                }
                if obs is not None
                else None
            ),
            "fluid_subsystems": fluid_info,
            "removed_bad_data_count": len(removed_items),
            "removed_bad_data": [_fmt_bad_item(it) for it in removed_items[:limit]],
            "removed_bad_data_truncated": len(removed_items) > limit,
            "remaining_bad_data_count": len(remaining_bad),
            "remaining_bad_data": [_fmt_bad_item(it) for it in remaining_bad[:limit]],
            "remaining_bad_data_truncated": len(remaining_bad) > limit,
            "exported_e_file": exported_path,
        }
        return _clean_json(payload)


def analyze_observability_and_prefilter(
    *,
    model_file: Optional[str] = None,
    model_text: Optional[str] = None,
    meas_file: Optional[str] = None,
    meas_text: Optional[str] = None,
    parameter_file: Optional[str] = None,
    max_rows: int = 100,
) -> Dict[str, Any]:
    """仅执行量测预过滤诊断与网络可观测性秩分析（不运行完整迭代估计与 BDR）。"""
    from secore.hybrid_se import HybridStateEstimator

    t0 = time.perf_counter()
    limit = _clamp_max_rows(max_rows, default=100, upper=2000)
    se_params, para_src = _resolve_se_parameters(parameter_file)

    with (
        _materialize_input_file(model_file, model_text, suffix=".e", label="模型文件") as m_path,
        _materialize_input_file(meas_file, meas_text, suffix=".meas", label="量测文件") as z_path,
    ):
        estimator = HybridStateEstimator(
            e_file=m_path,
            meas_file=z_path,
            parameters=se_params,
            auto_prepare=False,
        )
        estimator.prepare()
        obs = estimator.observability_analysis()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        prefiltered_items: List[Dict[str, Any]] = []
        reason_counter: Counter[str] = Counter()

        def _collect_prefilter_from_est(est_obj: Any, domain_tag: str) -> None:
            table = getattr(est_obj, "measurement_table", None)
            reasons_arr = getattr(est_obj, "_prefilter_reasons", None)
            if table is not None:
                n_rows = int(len(table.idx))
                if n_rows == 0:
                    return
                valid_arr = np.asarray(table.valid, dtype=bool)
                weight_arr = np.asarray(table.weight, dtype=np.float64)
                val_arr = np.asarray(table.value, dtype=np.float64)
                n_reasons = int(len(reasons_arr)) if reasons_arr is not None else 0
                for pos in range(n_rows):
                    r_text = str(reasons_arr[pos]) if pos < n_reasons else ""
                    if not r_text:
                        w_val = float(weight_arr[pos])
                        v_val = float(val_arr[pos]) if pos < val_arr.size else 0.0
                        if not bool(valid_arr[pos]):
                            r_text = "invalid"
                        elif (not np.isfinite(w_val)) or w_val <= 0.0:
                            r_text = "invalid weight" if not np.isfinite(w_val) else "zero weight"
                        elif not np.isfinite(v_val):
                            r_text = "non-finite value"
                    if not r_text:
                        continue
                    reason_counter[r_text] += 1
                    if len(prefiltered_items) < limit:
                        dt_str = (
                            str(table.device_type[pos])
                            if len(table.device_type) > pos
                            else str(int(table.device_type_code[pos]))
                        )
                        mt_str = (
                            str(table.meas_type[pos])
                            if len(table.meas_type) > pos
                            else str(int(table.meas_type_code[pos]))
                        )
                        prefiltered_items.append(
                            {
                                "domain": domain_tag,
                                "idx": int(table.idx[pos]),
                                "name": str(table.name[pos]) if len(table.name) > pos else "",
                                "device_type": dt_str,
                                "meas_type": mt_str,
                                "value": float(table.value[pos]),
                                "reason": r_text,
                            }
                        )
                return

            # 兼容 FluidStateEstimator：从 prefiltered_measurements 或快路径 _prefilter_reason_counts 采集流体预过滤结果
            pf_list = getattr(est_obj, "prefiltered_measurements", None)
            if pf_list:
                for meas_obj, r_text in pf_list:
                    r_str = str(r_text or "invalid")
                    reason_counter[r_str] += 1
                    if len(prefiltered_items) < limit:
                        prefiltered_items.append(
                            {
                                "domain": domain_tag,
                                "idx": int(getattr(meas_obj, "idx", -1)),
                                "name": str(getattr(meas_obj, "name", "")),
                                "device_type": str(getattr(meas_obj, "device_type", "")),
                                "meas_type": str(getattr(meas_obj, "meas_type", "")),
                                "value": float(getattr(meas_obj, "value", float("nan"))),
                                "reason": r_str,
                            }
                        )
                return
            pf_counts = getattr(est_obj, "_prefilter_reason_counts", None)
            if isinstance(pf_counts, dict) and pf_counts:
                for r_key, r_cnt in pf_counts.items():
                    reason_counter[str(r_key)] += int(r_cnt)

        target_est = estimator._delegate() if callable(getattr(estimator, "_delegate", None)) else None
        if target_est is not None:
            _collect_prefilter_from_est(target_est, "electric")
        else:
            _collect_prefilter_from_est(estimator, "electric")
        # 无论电侧是否走单侧直代，始终收集全部流体子估计器的预过滤结果
        for fname, fest in (getattr(estimator, "fluid_estimators", None) or {}).items():
            _collect_prefilter_from_est(fest, str(fname))

        total_prefiltered = sum(reason_counter.values())
        return _clean_json(
            {
                "model_source": str(m_path) if model_file else "<inline>",
                "meas_source": str(z_path) if meas_file else "<inline>",
                "parameter_source": para_src,
                "elapsed_ms": round(elapsed_ms, 2),
                "observability": (
                    {
                        "observable": bool(obs.observable),
                        "rank": int(obs.rank),
                        "state_count": int(obs.state_count),
                        "measurement_count": int(obs.measurement_count),
                        "deficiency": int(obs.deficiency),
                        "weak_states_preview": list(getattr(obs, "weak_states", ()) or ())[:limit],
                    }
                    if obs is not None
                    else {
                        "observable": False,
                        "rank": 0,
                        "state_count": 0,
                        "measurement_count": 0,
                        "deficiency": 0,
                        "weak_states_preview": [],
                    }
                ),
                "prefilter": {
                    "enabled": bool(se_params.enable_measurement_prefilter),
                    "total_prefiltered": int(total_prefiltered),
                    "reason_counts": dict(reason_counter),
                    "items_preview": prefiltered_items,
                    "truncated": total_prefiltered > len(prefiltered_items),
                },
            }
        )


def run_contingency_analysis(
    *,
    model_file: Optional[str] = None,
    model_text: Optional[str] = None,
    limit_file: Optional[str] = None,
    limit_text: Optional[str] = None,
    parameter_file: Optional[str] = None,
    scan_n1: bool = True,
    n0_output_file: Optional[str] = None,
    n1_output_file: Optional[str] = None,
    calc_info_file: Optional[str] = None,
    max_rows: int = 100,
) -> Dict[str, Any]:
    """执行交直流 N-0 基态越限校验与 N-1 预想故障开断静态安全分析。"""
    from cacore.hybrid_ca import _risk_level, run_hybrid_ca

    t0 = time.perf_counter()
    limit = _clamp_max_rows(max_rows, default=100, upper=2000)

    # 先校验所有显式输出路径与参数路径，避免非法输出路径浪费物化输入临时文件
    validated_out_n0 = (
        _validate_mcp_path(
            n0_output_file,
            label="N-0结果输出文件",
            resolve_project=False,
            for_write=True,
            allowed_suffixes=(".rslt", ".n0rslt", ".e", ".txt"),
        )
        if n0_output_file
        else None
    )
    validated_out_n1 = (
        _validate_mcp_path(
            n1_output_file,
            label="N-1结果输出文件",
            resolve_project=False,
            for_write=True,
            allowed_suffixes=(".rslt", ".n1rslt", ".e", ".txt"),
        )
        if n1_output_file
        else None
    )
    validated_out_info = (
        _validate_mcp_path(
            calc_info_file,
            label="计算信息输出文件",
            resolve_project=False,
            for_write=True,
            allowed_suffixes=(".e", ".txt", ".rslt"),
        )
        if calc_info_file
        else None
    )
    validated_para_file = (
        _validate_mcp_path(
            parameter_file,
            label="潮流参数文件",
            resolve_project=True,
            for_write=False,
            allowed_suffixes=(".para", ".e", ".txt"),
        )
        if parameter_file
        else None
    )
    if validated_para_file is not None and not validated_para_file.exists():
        raise FileNotFoundError(f"潮流参数文件不存在: {validated_para_file}")

    with (
        _materialize_input_file(model_file, model_text, suffix=".e", label="事故分析模型文件") as m_path,
        _materialize_input_file(limit_file, limit_text, suffix=".calmt", label="安全约束限值文件") as l_path,
        tempfile.TemporaryDirectory(prefix="ca_mcp_") as tmp_dir,
    ):
        tmp = Path(tmp_dir)
        out_n0 = validated_out_n0 if validated_out_n0 is not None else (tmp / "n0.rslt")
        out_n1 = validated_out_n1 if validated_out_n1 is not None else (tmp / "n1.rslt")
        out_info = validated_out_info if validated_out_info is not None else (tmp / "calc_info.e")

        lf_params_ca, _lf_para_src_ca = _resolve_lf_parameters(
            str(validated_para_file) if validated_para_file is not None else None
        )
        ca_kwargs: Dict[str, Any] = {
            "scan_n1": bool(scan_n1),
            "allow_info_backup": False,
            "parameters": lf_params_ca,
        }
        n0_risks, n1_risks = run_hybrid_ca(
            m_path,
            l_path,
            out_n0,
            out_n1,
            out_info,
            **ca_kwargs,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return _clean_json(
            {
                "model_source": str(m_path) if model_file else "<inline>",
                "limit_source": str(l_path) if limit_file else "<inline>",
                "scan_n1": bool(scan_n1),
                "elapsed_ms": round(elapsed_ms, 2),
                "risk_level": str(_risk_level(n0_risks, n1_risks)),
                "n0_risk_count": len(n0_risks),
                "n0_risks": [asdict(r) for r in n0_risks[:limit]],
                "n0_truncated": len(n0_risks) > limit,
                "n1_risk_count": len(n1_risks),
                "n1_risks": [asdict(r) for r in n1_risks[:limit]],
                "n1_truncated": len(n1_risks) > limit,
                "exported_files": {
                    "n0_result_file": str(out_n0.resolve()) if n0_output_file else None,
                    "n1_result_file": str(out_n1.resolve()) if n1_output_file else None,
                    "calc_info_file": str(out_info.resolve()) if calc_info_file else None,
                },
            }
        )


def simulate_frequency_response(
    *,
    system: Dict[str, Any],
    disturbance: Dict[str, Any],
    duration_s: float = 30.0,
    dt_s: float = 0.05,
    diesels: Optional[Sequence[Dict[str, Any]]] = None,
    storages: Optional[Sequence[Dict[str, Any]]] = None,
    max_points: int = 200,
) -> Dict[str, Any]:
    """执行功率缺额扰动下含多台柴发与构网型储能的系统一次调频时域仿真。"""
    from simu.primary_frequency_response import (
        DieselGovernor,
        Disturbance,
        GridFormingStorage,
        SystemFrequencyModel,
        simulate_primary_frequency_response,
    )

    def _strict_float(val: Any, name: str) -> float:
        if isinstance(val, bool):
            raise ValueError(f"参数 {name} 不允许传入布尔值: {val!r}")
        out_v = float(val)
        if not math.isfinite(out_v):
            raise ValueError(f"参数 {name} 必须为有限数值: {val!r}")
        return out_v

    if not isinstance(system, dict):
        raise ValueError("system 必须为字典对象")
    if not isinstance(disturbance, dict):
        raise ValueError("disturbance 必须为字典对象")
    if "deficit_mw" not in disturbance:
        raise ValueError("disturbance 缺少必填键 'deficit_mw'")
    diesels_seq = list(diesels or ())
    storages_seq = list(storages or ())
    if len(diesels_seq) > 256 or len(storages_seq) > 256:
        raise ValueError("单次仿真柴发与储能机组数量均不得超过 256 台")

    sys_model = SystemFrequencyModel(
        f_nom_hz=_strict_float(system.get("f_nom_hz", 50.0), "system.f_nom_hz"),
        s_base_mw=_strict_float(system.get("s_base_mw", 10.0), "system.s_base_mw"),
        inertia_s=_strict_float(system.get("inertia_s", 4.0), "system.inertia_s"),
        damping_mw_per_hz=_strict_float(system.get("damping_mw_per_hz", 0.0), "system.damping_mw_per_hz"),
    )
    dist = Disturbance(
        start_s=_strict_float(disturbance.get("start_s", 1.0), "disturbance.start_s"),
        deficit_mw=_strict_float(disturbance["deficit_mw"], "disturbance.deficit_mw"),
        end_s=None if disturbance.get("end_s") is None else _strict_float(disturbance["end_s"], "disturbance.end_s"),
    )
    diesel_objs = []
    for idx_d, d in enumerate(diesels_seq):
        if not isinstance(d, dict):
            raise ValueError(f"diesels[{idx_d}] 必须为字典对象")
        for req_k in ("reserve_mw", "droop_mw_per_hz", "time_constant_s", "ramp_mw_per_s"):
            if req_k not in d:
                raise ValueError(f"diesels[{idx_d}] 缺少必填键 {req_k!r}")
        diesel_objs.append(
            DieselGovernor(
                reserve_mw=_strict_float(d["reserve_mw"], f"diesels[{idx_d}].reserve_mw"),
                droop_mw_per_hz=_strict_float(d["droop_mw_per_hz"], f"diesels[{idx_d}].droop_mw_per_hz"),
                time_constant_s=_strict_float(d["time_constant_s"], f"diesels[{idx_d}].time_constant_s"),
                ramp_mw_per_s=_strict_float(d["ramp_mw_per_s"], f"diesels[{idx_d}].ramp_mw_per_s"),
                deadband_hz=_strict_float(d.get("deadband_hz", 0.03), f"diesels[{idx_d}].deadband_hz"),
                name=str(d.get("name", "")),
            )
        )
    storage_objs = []
    for idx_s, s in enumerate(storages_seq):
        if not isinstance(s, dict):
            raise ValueError(f"storages[{idx_s}] 必须为字典对象")
        for req_k in ("discharge_limit_mw", "charge_limit_mw", "droop_mw_per_hz"):
            if req_k not in s:
                raise ValueError(f"storages[{idx_s}] 缺少必填键 {req_k!r}")
        storage_objs.append(
            GridFormingStorage(
                discharge_limit_mw=_strict_float(s["discharge_limit_mw"], f"storages[{idx_s}].discharge_limit_mw"),
                charge_limit_mw=_strict_float(s["charge_limit_mw"], f"storages[{idx_s}].charge_limit_mw"),
                droop_mw_per_hz=_strict_float(s["droop_mw_per_hz"], f"storages[{idx_s}].droop_mw_per_hz"),
                inertia_mw_s_per_hz=_strict_float(s.get("inertia_mw_s_per_hz", 0.0), f"storages[{idx_s}].inertia_mw_s_per_hz"),
                response_time_s=_strict_float(s.get("response_time_s", 0.1), f"storages[{idx_s}].response_time_s"),
                energy_mwh=_strict_float(s.get("energy_mwh", 1.0), f"storages[{idx_s}].energy_mwh"),
                initial_soc=_strict_float(s.get("initial_soc", 0.5), f"storages[{idx_s}].initial_soc"),
                min_soc=_strict_float(s.get("min_soc", 0.1), f"storages[{idx_s}].min_soc"),
                max_soc=_strict_float(s.get("max_soc", 0.9), f"storages[{idx_s}].max_soc"),
                deadband_hz=_strict_float(s.get("deadband_hz", 0.01), f"storages[{idx_s}].deadband_hz"),
                name=str(s.get("name", "")),
            )
        )

    dur_f = _strict_float(duration_s, "duration_s")
    dt_f = _strict_float(dt_s, "dt_s")
    if not (math.isfinite(dur_f) and dur_f > 0.0 and math.isfinite(dt_f) and dt_f > 0.0):
        raise ValueError(f"仿真时长 duration_s ({duration_s!r}) 与步长 dt_s ({dt_s!r}) 必须为正有限数")
    max_sim_steps = 200_000
    if dur_f > max_sim_steps * dt_f:
        raise ValueError(f"仿真总步数 (duration_s={dur_f:g}, dt_s={dt_f:g}) 超过安全上限 {max_sim_steps}")

    res = simulate_primary_frequency_response(
        system=sys_model,
        disturbance=dist,
        duration_s=dur_f,
        dt_s=dt_f,
        diesels=diesel_objs if diesel_objs else None,
        storages=storage_objs if storage_objs else None,
        include_event_points=True,  # 降采样须能保留位于两个常规采样点之间的最低频率点。
    )

    total_pts = len(res.time_s)
    cap = _clamp_max_rows(max_points, default=200, upper=5000)
    if cap == 0:
        indices: List[int] = []
    elif total_pts <= cap:
        indices = list(range(total_pts))
    else:
        # 均匀降采样并强制保留首尾与最低频率点，同时保证返回点数严格不超过 cap（覆盖 cap == 1 边界）
        freq_arr = np.asarray(res.frequency_hz, dtype=np.float64)
        if freq_arr.size and np.any(np.isfinite(freq_arr)):
            nadir_idx = int(np.nanargmin(freq_arr))
        else:
            nadir_idx = 0
        if cap == 1:
            indices = [nadir_idx]
        elif cap == 2:
            # 仅允许返回 2 点时明确保留首尾边界点，防止 sorted[:2] 丢弃末态点
            indices = [0, total_pts - 1]
        else:
            lin = np.linspace(0, total_pts - 1, cap, dtype=int).tolist()
            idx_set = set(lin)
            if nadir_idx not in idx_set and len(idx_set) >= cap:
                # 替换距 nadir_idx 最近的非端点采样点，确保总数不超过 cap 且保留首尾与最低频点
                inner = [i for i in idx_set if i not in (0, total_pts - 1)]
                if inner:
                    drop_i = min(inner, key=lambda i: abs(i - nadir_idx))
                    idx_set.discard(drop_i)
            idx_set.add(nadir_idx)
            indices = sorted(idx_set)[:cap]

    return _clean_json(
        {
            "summary": {
                "nadir_hz": float(res.nadir_hz),
                "nadir_time_s": float(res.nadir_time_s),
                "final_frequency_hz": float(res.final_frequency_hz),
                "final_delta_frequency_hz": float(res.final_delta_frequency_hz),
                "max_diesel_power_mw": float(res.max_diesel_power_mw),
                "max_storage_power_mw": float(res.max_storage_power_mw),
                "total_points": total_pts,
                "returned_points": len(indices),
                "downsampled": len(indices) < total_pts,
            },
            "diesel_unit_names": list(res.diesel_unit_names),
            "storage_unit_names": list(res.storage_unit_names),
            "series": {
                "time_s": [res.time_s[i] for i in indices],
                "frequency_hz": [res.frequency_hz[i] for i in indices],
                "delta_frequency_hz": [res.delta_frequency_hz[i] for i in indices],
                "diesel_power_mw": [res.diesel_power_mw[i] for i in indices],
                "storage_power_mw": [res.storage_power_mw[i] for i in indices],
                "storage_soc": [res.storage_soc[i] for i in indices],
                "power_deficit_mw": [res.power_deficit_mw[i] for i in indices],
            },
        }
    )


def render_station_svg(
    *,
    model_file: Optional[str] = None,
    model_text: Optional[str] = None,
    output_svg_file: Optional[str] = None,
    title: str = "厂站接线图",
    include_svg_content: bool = True,
) -> Dict[str, Any]:
    """解析 E-file 厂站接线并渲染正交布线 SVG 拓扑图，支持保存文件及返回 SVG 文本。"""
    from drawcore.station_svg import (
        layout_station_graph,
        parse_station_graph,
        render_station_svg as _render_svg_text,
    )

    validated_out_svg: Optional[Path] = (
        _validate_mcp_path(
            output_svg_file,
            label="SVG输出文件",
            resolve_project=False,
            for_write=True,
            allowed_suffixes=(".svg",),
        )
        if output_svg_file
        else None
    )

    with _materialize_input_file(model_file, model_text, suffix=".e", label="厂站 E-file") as path:
        graph = parse_station_graph(path)
        if len(graph.nodes) > 4000 or len(graph.edges) > 6000:
            raise ValueError(
                f"厂站图规模超限（nodes={len(graph.nodes)}, edges={len(graph.edges)}），超出单站 SVG 渲染上限"
            )
        layout = layout_station_graph(graph)
        svg_text = _render_svg_text(graph, layout, title=title)

        saved_path: Optional[str] = None
        if validated_out_svg is not None:
            validated_out_svg.parent.mkdir(parents=True, exist_ok=True)
            validated_out_svg.write_text(svg_text, encoding="utf-8")
            saved_path = str(validated_out_svg.resolve())

        return _clean_json(
            {
                "source": str(path) if model_file else "<inline>",
                "title": str(title),
                "node_count": len(graph.nodes),
                "edge_count": len(graph.edges),
                "injection_count": len(graph.injections),
                "crossing_count": int(layout.crossing_count),
                "width": int(layout.width),
                "height": int(layout.height),
                "svg_length": len(svg_text),
                "output_svg_file": saved_path,
                "svg_content": svg_text if include_svg_content else None,
            }
        )


def screen_power_flow_solvability(
    *,
    model_file: Optional[str] = None,
    model_text: Optional[str] = None,
    parameter_file: Optional[str] = None,
    tol: float = 1e-8,
    enable_homotopy_verify: bool = True,
) -> Dict[str, Any]:
    """对交直流混联（含纯 AC/DC）或六域多能流模型执行两层零假阳性可解性判别与瓶颈能域归因。"""
    from lfcore.hybrid_lf import HybridPowerFlowCalc, _read_lf_network_from_file

    t0 = time.perf_counter()
    lf_params, para_src = _resolve_lf_parameters(parameter_file, tol=tol)
    with _materialize_input_file(model_file, model_text, suffix=".e", label="潮流模型文件") as path:
        network = _read_lf_network_from_file(path)
        calc = HybridPowerFlowCalc(
            network,
            parameters=lf_params,
            tol=float(tol),
            max_iter=lf_params.max_iter,
            min_voltage=lf_params.min_voltage,
            result_mode="summary",
            verbose=False,
            solver_mode="standard",
        )
        calc.prepare()
        has_fluid = bool(getattr(calc, "fluid_calcs", None))
        if has_fluid:
            from lfcore.multi_energy_ill_solver import screen_multi_energy_solvability

            sr = screen_multi_energy_solvability(
                calc,
                tol=float(tol),
                enable_homotopy_verify=bool(enable_homotopy_verify),
            )
            payload = {
                "source": str(path) if model_file else "<inline>",
                "parameter_source": para_src,
                "engine": "multi_energy",
                "verdict": sr.verdict,
                "tier_decided": sr.tier_decided,
                "confidence": sr.confidence,
                "bottleneck_domain": sr.bottleneck_domain,
                "domain_normal_shares": sr.domain_normal_shares,
                "elec_rho_fp": sr.elec_rho_fp,
                "min_fluid_pressure_margin": sr.min_fluid_pressure_margin,
                "stationarity_ratio": sr.stationarity_ratio,
                "residual_inf": sr.residual_inf,
                "eq_residual_inf": sr.eq_residual_inf,
                "homotopy_max_loading": sr.homotopy_max_loading,
                "local_regularity_ok": sr.local_regularity_ok,
                "kantorovich_h_est": sr.kantorovich_h_est,
                "message": sr.message,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        else:
            from lfcore.ill_conditioned_solver import screen_hybrid_solvability

            sr = screen_hybrid_solvability(
                calc,
                tol=float(tol),
                enable_homotopy_verify=bool(enable_homotopy_verify),
            )
            payload = {
                "source": str(path) if model_file else "<inline>",
                "parameter_source": para_src,
                "engine": "hybrid_electric",
                "verdict": sr.verdict,
                "tier_decided": sr.tier_decided,
                "eta_ac": sr.eta_ac,
                "eta_dc": sr.eta_dc,
                "fp_contraction_ratio": sr.fp_contraction_ratio,
                "min_v_est": sr.min_v_est,
                "stationary_orthogonality": sr.stationary_orthogonality,
                "boundary_residual_norm": sr.boundary_residual_norm,
                "estimated_snb_loading": sr.estimated_snb_loading,
                "factorizations": sr.factorizations,
                "local_regularity_ok": sr.local_regularity_ok,
                "est_kantorovich_h": sr.est_kantorovich_h,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        return _clean_json(payload)


def restore_power_flow_feasibility(
    *,
    model_file: Optional[str] = None,
    model_text: Optional[str] = None,
    parameter_file: Optional[str] = None,
    tol: float = 1e-8,
    safety_margin: float = 1.04,
    v_safe: float = 0.0,
    pot_safe_ratio: float = 0.0,
    max_rows: int = 100,
) -> Dict[str, Any]:
    """对不可解或病态交直流/多能流断面执行最小代价可行性恢复，返回控制动作与恢复后潮流验证结果。"""
    from lfcore.hybrid_lf import HybridPowerFlowCalc, _read_lf_network_from_file

    t0 = time.perf_counter()
    limit = _clamp_max_rows(max_rows, default=100, upper=2000)
    lf_params, para_src = _resolve_lf_parameters(parameter_file, tol=tol)
    with _materialize_input_file(model_file, model_text, suffix=".e", label="潮流模型文件") as path:
        network = _read_lf_network_from_file(path)
        calc = HybridPowerFlowCalc(
            network,
            parameters=lf_params,
            tol=float(tol),
            max_iter=lf_params.max_iter,
            min_voltage=lf_params.min_voltage,
            result_mode="summary",
            verbose=False,
            solver_mode="standard",
        )
        calc.prepare()
        has_fluid = bool(getattr(calc, "fluid_calcs", None))
        if has_fluid:
            from lfcore.multi_energy_ill_solver import restore_multi_energy_feasibility_min_cost

            rr = restore_multi_energy_feasibility_min_cost(
                calc,
                security_margin=float(safety_margin),
                tol=float(tol),
                v_safe=float(v_safe),
                pot_safe_ratio=float(pot_safe_ratio),
                apply_to_calc=False,
            )
            actions = list(rr.actions or [])
            payload = {
                "source": str(path) if model_file else "<inline>",
                "parameter_source": para_src,
                "engine": "multi_energy",
                "restored": rr.restored,
                "weighted_cost": rr.weighted_cost,
                "bottleneck_domain": rr.bottleneck_domain,
                "total_elec_shed_mw": rr.total_elec_shed_mw,
                "total_fluid_shed_by_domain": rr.total_fluid_shed_by_domain,
                "total_equivalent_shed_mw": rr.total_equivalent_shed_mw,
                "total_coupling_shift_mw": rr.total_coupling_shift_mw,
                "total_flex_adj_score": rr.total_flex_adj_score,
                "post_nr_converged": rr.post_nr_converged,
                "post_nr_iterations": rr.post_nr_iterations,
                "post_espr_converged": rr.post_espr_converged,
                "post_residual_inf": rr.post_residual_inf,
                "restored_min_v_ac": rr.restored_min_v_ac,
                "restored_min_fluid_pot_ratio": rr.restored_min_fluid_pot_ratio,
                "restored_temp_min": rr.restored_temp_min,
                "restored_temp_max": rr.restored_temp_max,
                "actions_total": len(actions),
                "actions_truncated": len(actions) > limit,
                "actions": actions[:limit],
                "message": rr.message,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        else:
            from lfcore.ill_conditioned_solver import restore_hybrid_feasibility_min_cost

            rr = restore_hybrid_feasibility_min_cost(
                calc,
                safety_margin=float(safety_margin),
                v_safe=float(v_safe),
                tol=float(tol),
                apply_in_place=False,
            )
            actions = list(rr.actions or [])
            payload = {
                "source": str(path) if model_file else "<inline>",
                "parameter_source": para_src,
                "engine": "hybrid_electric",
                "restored": rr.restored,
                "method": rr.method,
                "weighted_cost": rr.weighted_cost,
                "total_ac_load_shed_mw": rr.total_ac_load_shed_mw,
                "total_dc_load_shed_mw": rr.total_dc_load_shed_mw,
                "total_load_shed_mw": rr.total_load_shed_mw,
                "total_vsc_p_adj_mw": rr.total_vsc_p_adj_mw,
                "total_vsc_q_adj_mvar": rr.total_vsc_q_adj_mvar,
                "restored_residual_norm": rr.restored_residual_norm,
                "restored_min_v_ac": rr.restored_min_v_ac,
                "restored_min_v_dc": rr.restored_min_v_dc,
                "post_nr_converged": rr.post_nr_converged,
                "post_nr_iterations": rr.post_nr_iterations,
                "post_espr_converged": rr.post_espr_converged,
                "actions_total": len(actions),
                "actions_truncated": len(actions) > limit,
                "actions": actions[:limit],
                "failure_reason": rr.failure_reason,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        return _clean_json(payload)
