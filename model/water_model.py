"""供水管网（Water）E-file 模型门面。

等温不可压缩水力管网：采用一次压力/水头势（``potential_power=1``）、
无热力温度方程（``thermal=False``），控制器设备默认为 ``WaterPump``。
"""

from model.fluid_model import FluidNetwork, build_fluid_network_from_model, load_fluid_network_from_e_file


def build_water_network_from_model(model, source=None) -> FluidNetwork:
    """从已解析的 E-file 模型对象构建供水管网。"""
    return build_fluid_network_from_model(
        model,
        prefix="Water",
        potential_power=1,
        thermal=False,
        controller_suffix="Pump",
        source=source,
    )


def load_water_network_from_e_file(file_name) -> FluidNetwork:
    """从 E-file 路径直接加载供水管网。"""
    return load_fluid_network_from_e_file(
        file_name,
        prefix="Water",
        potential_power=1,
        thermal=False,
        controller_suffix="Pump",
    )
