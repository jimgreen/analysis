"""Power-system model loaders and array builders."""

# 先于 numpy 加载设置 OpenBLAS 线程默认值（见 secore.configure_blas_threads）
from secore import configure_blas_threads as _configure_blas_threads

_configure_blas_threads()
