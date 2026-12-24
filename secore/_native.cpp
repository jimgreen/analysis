// 跨平台（Windows MSVC / Linux GCC & Clang，Intel / AMD / ARM64 通用）状态估计原生微内核。
// 设计原则：
// 1. 仅依赖 Python C API（Buffer Protocol）与 C++17 标准库，零第三方头文件与链接依赖；
// 2. BLAS/LAPACK 函数指针运行时由 SciPy cython_blas / cython_lapack PyCapsule 注入，跨平台零 ABI 冲突；
// 3. 编译选项仅使用通用指令集（不硬编码 AVX512 / -march=native），确保 Intel / AMD / ARM64 全兼容。

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#if !defined(_WIN32) && !(defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L)
#include <locale.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

// 标准 Fortran 77 BLAS/LAPACK C 函数指针签名（与 SciPy cython_blas / cython_lapack 一致）
using dgemm_fn_t = void (*)(
    char*, char*, int*, int*, int*,
    double*, double*, int*, double*, int*,
    double*, double*, int*);
using dsyrk_fn_t = void (*)(
    char*, char*, int*, int*,
    double*, double*, int*,
    double*, double*, int*);
using dtrsm_fn_t = void (*)(
    char*, char*, char*, char*, int*, int*,
    double*, double*, int*, double*, int*);
using dtrtri_fn_t = void (*)(
    char*, char*, int*, double*, int*, int*);

struct BlasApi {
    dgemm_fn_t dgemm = nullptr;
    dsyrk_fn_t dsyrk = nullptr;
    dtrsm_fn_t dtrsm = nullptr;
    dtrtri_fn_t dtrtri = nullptr;
    bool ready() const {
        return dgemm != nullptr && dsyrk != nullptr && dtrsm != nullptr && dtrtri != nullptr;
    }
};

static BlasApi g_blas;
static std::mutex g_blas_mutex;

// 轻量 RAII Py_buffer 封装，强制附带 PyBUF_FORMAT 以便校验真实 dtype 与维度
struct PyBufGuard {
    Py_buffer view{};
    bool active = false;

    bool acquire(PyObject* obj, int flags) {
        if (PyObject_GetBuffer(obj, &view, flags | PyBUF_FORMAT) != 0) {
            return false;
        }
        active = true;
        return true;
    }

    ~PyBufGuard() {
        if (active) {
            PyBuffer_Release(&view);
        }
    }
};

static inline const char* strip_format_endian(const char* fmt) noexcept {
    if (fmt == nullptr) {
        return "";
    }
    const char c0 = fmt[0];
    if (c0 == '@' || c0 == '=') {
        return fmt + 1;
    }
#if defined(_WIN32) || (defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
    if (c0 == '<') {
        return fmt + 1;
    }
    if (c0 == '>' || c0 == '!') {
        return "";
    }
#elif defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    if (c0 == '>' || c0 == '!') {
        return fmt + 1;
    }
    if (c0 == '<') {
        return "";
    }
#else
    // 运行期探测本机字节序，拒绝非本机字节序缓冲区
    const uint16_t probe = 1;
    const bool is_le = (*reinterpret_cast<const uint8_t*>(&probe) == 1);
    if ((is_le && c0 == '<') || (!is_le && (c0 == '>' || c0 == '!'))) {
        return fmt + 1;
    }
    if (c0 == '<' || c0 == '>' || c0 == '!') {
        return "";
    }
#endif
    return fmt;
}

static inline bool buf_is_1d_float64(const Py_buffer& buf) noexcept {
    if (buf.ndim != 1 || buf.itemsize != 8) return false;
    const char* f = strip_format_endian(buf.format);
    return f[0] == 'd' && f[1] == '\0';
}

static inline bool buf_is_1d_complex128(const Py_buffer& buf) noexcept {
    if (buf.ndim != 1 || buf.itemsize != 16) return false;
    const char* f = strip_format_endian(buf.format);
    return f[0] == 'Z' && f[1] == 'd' && f[2] == '\0';
}

static inline bool buf_is_1d_bool_or_u8(const Py_buffer& buf) noexcept {
    if (buf.ndim != 1 || buf.itemsize != 1) return false;
    const char* f = strip_format_endian(buf.format);
    return (f[0] == '?' || f[0] == 'B' || f[0] == 'b') && f[1] == '\0';
}

static inline bool buf_is_1d_int16(const Py_buffer& buf) noexcept {
    if (buf.ndim != 1 || buf.itemsize != 2) return false;
    const char* f = strip_format_endian(buf.format);
    return f[0] == 'h' && f[1] == '\0';
}

static inline bool buf_is_1d_int32(const Py_buffer& buf) noexcept {
    if (buf.ndim != 1 || buf.itemsize != 4) return false;
    const char* f = strip_format_endian(buf.format);
    return (f[0] == 'i' || f[0] == 'l') && f[1] == '\0';
}

static inline bool buf_is_1d_int64(const Py_buffer& buf) noexcept {
    if (buf.ndim != 1 || buf.itemsize != 8) return false;
    const char* f = strip_format_endian(buf.format);
    return (f[0] == 'q' || f[0] == 'l') && f[1] == '\0';
}

static inline bool buf_is_1d_signed_int_32_or_64(const Py_buffer& buf) noexcept {
    return buf_is_1d_int32(buf) || buf_is_1d_int64(buf);
}

// 将 int32 或 int64 一维连续缓冲统一读取为 int32 向量（若本身是 int32 则零拷贝返回指针，64->32 严格校验溢出）
struct Int32View {
    const int32_t* ptr = nullptr;
    Py_ssize_t size = 0;
    std::vector<int32_t> owned;

    bool bind(const Py_buffer& buf, const char* name) {
        if (!buf_is_1d_signed_int_32_or_64(buf)) {
            PyErr_Format(PyExc_ValueError, "%s must be a 1D contiguous int32 or int64 array", name);
            return false;
        }
        size = buf.shape[0];
        if (buf.itemsize == 4) {
            ptr = static_cast<const int32_t*>(buf.buf);
            return true;
        }
        try {
            owned.resize(static_cast<size_t>(size));
        } catch (const std::bad_alloc&) {
            PyErr_NoMemory();
            return false;
        }
        const auto* src = static_cast<const int64_t*>(buf.buf);
        for (Py_ssize_t i = 0; i < size; ++i) {
            const int64_t v = src[i];
            if (v < static_cast<int64_t>(INT32_MIN) || v > static_cast<int64_t>(INT32_MAX)) {
                PyErr_Format(PyExc_OverflowError, "%s value out of int32 range", name);
                return false;
            }
            owned[static_cast<size_t>(i)] = static_cast<int32_t>(v);
        }
        ptr = owned.data();
        return true;
    }
};

// 将 int32 或 int64 一维连续缓冲统一读取为 int64 向量（适配 > 2^31 索引或 indptr）
struct Int64View {
    const int64_t* ptr = nullptr;
    Py_ssize_t size = 0;
    std::vector<int64_t> owned;

    bool bind(const Py_buffer& buf, const char* name) {
        if (!buf_is_1d_signed_int_32_or_64(buf)) {
            PyErr_Format(PyExc_ValueError, "%s must be a 1D contiguous int32 or int64 array", name);
            return false;
        }
        size = buf.shape[0];
        if (buf.itemsize == 8) {
            ptr = static_cast<const int64_t*>(buf.buf);
            return true;
        }
        try {
            owned.resize(static_cast<size_t>(size));
        } catch (const std::bad_alloc&) {
            PyErr_NoMemory();
            return false;
        }
        const auto* src = static_cast<const int32_t*>(buf.buf);
        for (Py_ssize_t i = 0; i < size; ++i) {
            owned[static_cast<size_t>(i)] = static_cast<int64_t>(src[i]);
        }
        ptr = owned.data();
        return true;
    }
};

static int resolve_openmp_threads() {
#ifdef _OPENMP
    int max_t = omp_get_max_threads();
    int target = std::max(2, std::min(8, max_t / 2));
    return std::min(max_t, target);
#else
    return 1;
#endif
}

// ============================================================================
// 1. 注册 SciPy BLAS/LAPACK 函数指针（PyCapsule）
// ============================================================================
static void* extract_capsule_ptr(
    PyObject* cap,
    const char* label,
    const char* required_substr,
    int expected_commas
) {
    if (!PyCapsule_CheckExact(cap)) {
        PyErr_Format(PyExc_TypeError, "%s must be a PyCapsule", label);
        return nullptr;
    }
    const char* name = PyCapsule_GetName(cap);
    if (!name || name[0] == '\0') {
        PyErr_Format(PyExc_ValueError, "%s capsule must carry a non-empty Cython BLAS/LAPACK signature", label);
        return nullptr;
    }
    if (std::strncmp(name, "void (", 6) != 0 || (required_substr && std::strstr(name, required_substr) == nullptr)) {
        PyErr_Format(PyExc_ValueError, "%s capsule signature mismatch: %s", label, name);
        return nullptr;
    }
    int commas = 0;
    for (const char* p = name; *p != '\0'; ++p) {
        if (*p == ',') {
            ++commas;
        }
    }
    if (commas != expected_commas) {
        PyErr_Format(PyExc_ValueError, "%s capsule arity mismatch (got %d commas, expected %d)", label, commas, expected_commas);
        return nullptr;
    }
    return PyCapsule_GetPointer(cap, name);
}

static PyObject* py_register_blas_capsules(PyObject*, PyObject* args) {
    PyObject *cap_dgemm = nullptr, *cap_dsyrk = nullptr, *cap_dtrsm = nullptr, *cap_dtrtri = nullptr;
    if (!PyArg_ParseTuple(args, "OOOO", &cap_dgemm, &cap_dsyrk, &cap_dtrsm, &cap_dtrtri)) {
        return nullptr;
    }
    void* p_dgemm = extract_capsule_ptr(cap_dgemm, "dgemm", "cython_blas_d", 12);
    if (!p_dgemm) return nullptr;
    void* p_dsyrk = extract_capsule_ptr(cap_dsyrk, "dsyrk", "cython_blas_d", 9);
    if (!p_dsyrk) return nullptr;
    void* p_dtrsm = extract_capsule_ptr(cap_dtrsm, "dtrsm", "cython_blas_d", 10);
    if (!p_dtrsm) return nullptr;
    void* p_dtrtri = extract_capsule_ptr(cap_dtrtri, "dtrtri", "cython_lapack_d", 5);
    if (!p_dtrtri) return nullptr;
    {
        std::lock_guard<std::mutex> lock(g_blas_mutex);
        g_blas.dgemm = reinterpret_cast<dgemm_fn_t>(p_dgemm);
        g_blas.dsyrk = reinterpret_cast<dsyrk_fn_t>(p_dsyrk);
        g_blas.dtrsm = reinterpret_cast<dtrsm_fn_t>(p_dtrsm);
        g_blas.dtrtri = reinterpret_cast<dtrtri_fn_t>(p_dtrtri);
    }
    Py_RETURN_TRUE;
}

// ============================================================================
// 2. 超节点 Takahashi 选元求逆（列主序直通 BLAS-3 + O(1) 行映射 + 按需释放）
// ============================================================================
static inline bool invert_lower_triangular_small(int w, double* L_col) {
    // 小规模列主序下三角矩阵原位求逆（w <= 16 免 LAPACK 调用开销；遇零或非有限主元立即返回 false）
    for (int j = 0; j < w; ++j) {
        const double diag_j = L_col[j * w + j];
        if (!(diag_j != 0.0 && std::isfinite(diag_j))) {
            return false;
        }
        double d_inv = 1.0 / diag_j;
        L_col[j * w + j] = d_inv;
        for (int i = j + 1; i < w; ++i) {
            const double diag_i = L_col[i * w + i];
            if (!(diag_i != 0.0 && std::isfinite(diag_i))) {
                return false;
            }
            double acc = 0.0;
            for (int k = j; k < i; ++k) {
                acc += L_col[k * w + i] * L_col[j * w + k];
            }
            L_col[j * w + i] = -acc / diag_i;
        }
    }
    return true;
}

static inline bool dtrsm_right_lower_small(int u, int w, const double* L11, double* B) {
    // 小块原位求解 X @ L11 = B（均为列主序，L11 为 w x w 下三角，B 为 u x w）
    for (int j = w - 1; j >= 0; --j) {
        const double diag_j = L11[j * w + j];
        if (!(diag_j != 0.0 && std::isfinite(diag_j))) {
            return false;
        }
        const double inv_d = 1.0 / diag_j;
        double* bj = B + static_cast<size_t>(j) * static_cast<size_t>(u);
        for (int i = 0; i < u; ++i) {
            bj[i] *= inv_d;
        }
        for (int k = 0; k < j; ++k) {
            const double l_jk = L11[k * w + j];
            if (l_jk != 0.0) {
                double* bk = B + static_cast<size_t>(k) * static_cast<size_t>(u);
                for (int i = 0; i < u; ++i) {
                    bk[i] -= l_jk * bj[i];
                }
            }
        }
    }
    return true;
}

static inline void dsyrk_lower_trans_small(int w, const double* A, double* C) {
    // 小块计算 C_lower = A^T @ A（列主序 w x w 下三角，避免调用多线程 BLAS 同步开销）
    for (int j = 0; j < w; ++j) {
        const double* aj = A + static_cast<size_t>(j) * static_cast<size_t>(w);
        double* cj = C + static_cast<size_t>(j) * static_cast<size_t>(w);
        for (int i = j; i < w; ++i) {
            const double* ai = A + static_cast<size_t>(i) * static_cast<size_t>(w);
            double acc = 0.0;
            for (int k = i; k < w; ++k) {
                acc += ai[k] * aj[k];
            }
            cj[i] = acc;
        }
    }
}

static inline void dgemm_nn_update(
    int m, int n, int k,
    double alpha,
    const double* A, int lda,
    const double* B, int ldb,
    double beta,
    double* C, int ldc,
    const BlasApi& blas
) {
    // 小矩阵乘（FLOPs < 16384）直接在 C++ 内联执行，避免 OpenBLAS 线程同步开销
    if (static_cast<int64_t>(m) * n * k < 16384) {
        for (int j = 0; j < n; ++j) {
            double* cj = C + static_cast<size_t>(j) * static_cast<size_t>(ldc);
            const double* bj = B + static_cast<size_t>(j) * static_cast<size_t>(ldb);
            if (beta == 0.0) {
                for (int i = 0; i < m; ++i) cj[i] = 0.0;
            } else if (beta != 1.0) {
                for (int i = 0; i < m; ++i) cj[i] *= beta;
            }
            for (int p = 0; p < k; ++p) {
                const double bpj = alpha * bj[p];
                if (bpj != 0.0) {
                    const double* ap = A + static_cast<size_t>(p) * static_cast<size_t>(lda);
                    for (int i = 0; i < m; ++i) {
                        cj[i] += ap[i] * bpj;
                    }
                }
            }
        }
        return;
    }
    char ch_N = 'N';
    blas.dgemm(
        &ch_N, &ch_N, &m, &n, &k,
        &alpha, const_cast<double*>(A), &lda,
        const_cast<double*>(B), &ldb,
        &beta, C, &ldc);
}

static inline void dgemm_tn_update(
    int m, int n, int k,
    double alpha,
    const double* A, int lda,
    const double* B, int ldb,
    double beta,
    double* C, int ldc,
    const BlasApi& blas
) {
    if (static_cast<int64_t>(m) * n * k < 16384) {
        for (int j = 0; j < n; ++j) {
            double* cj = C + static_cast<size_t>(j) * static_cast<size_t>(ldc);
            const double* bj = B + static_cast<size_t>(j) * static_cast<size_t>(ldb);
            for (int i = 0; i < m; ++i) {
                const double* ai = A + static_cast<size_t>(i) * static_cast<size_t>(lda);
                double acc = 0.0;
                for (int p = 0; p < k; ++p) {
                    acc += ai[p] * bj[p];
                }
                if (beta == 0.0) {
                    cj[i] = alpha * acc;
                } else {
                    cj[i] = beta * cj[i] + alpha * acc;
                }
            }
        }
        return;
    }
    char ch_T = 'T', ch_N = 'N';
    blas.dgemm(
        &ch_T, &ch_N, &m, &n, &k,
        &alpha, const_cast<double*>(A), &lda,
        const_cast<double*>(B), &ldb,
        &beta, C, &ldc);
}

static bool run_supernodal_selected_inverse(
    int32_t n,
    const int64_t* indptr,
    const int32_t* indices,
    const double* ldata,
    double* zdata,
    const BlasApi& blas
) {
    if (n <= 0) {
        return true;
    }
    const int64_t nnz = indptr[n];
    if (nnz < static_cast<int64_t>(n)) {
        return false;
    }
    // 0) O(n + nnz) 前置合法性校验：保证严格按列递增的下三角 CSC（首元为对角元 j，其余行号严格 > j 且递增）
    if (indptr[0] != 0) {
        return false;
    }
    for (int32_t j = 0; j < n; ++j) {
        const int64_t sj = indptr[j];
        const int64_t ej = indptr[j + 1];
        if (sj < 0 || ej < sj || ej > nnz) {
            return false;
        }
        if (ej == sj) {
            return false;
        }
        if (indices[sj] != j) {
            return false;
        }
        int32_t prev_r = j;
        for (int64_t p = sj + 1; p < ej; ++p) {
            const int32_t r = indices[p];
            if (r <= prev_r || r >= n) {
                return false;
            }
            prev_r = r;
        }
    }

    // 1) 识别连续超节点（利用 memcmp 零拷贝比对相邻列尾部索引）
    std::vector<int32_t> sn_starts;
    sn_starts.reserve(static_cast<size_t>(n) / 2 + 2);
    std::vector<int32_t> col_to_sn(static_cast<size_t>(n));
    std::vector<int32_t> col_to_off(static_cast<size_t>(n));

    sn_starts.push_back(0);
    col_to_sn[0] = 0;
    col_to_off[0] = 0;
    int32_t cur_sn = 0;

    for (int32_t j = 1; j < n; ++j) {
        int64_t s_prev = indptr[j - 1];
        int64_t e_prev = indptr[j];
        int64_t s_cur = e_prev;
        int64_t e_cur = indptr[j + 1];
        int64_t len_prev = e_prev - s_prev;
        int64_t len_cur = e_cur - s_cur;
        bool merge = false;
        if (len_cur > 0 && (len_prev - 1) == len_cur && indices[s_prev + 1] == j) {
            if (indices[e_prev - 1] == indices[e_cur - 1] &&
                std::memcmp(
                    indices + (s_prev + 1),
                    indices + s_cur,
                    static_cast<size_t>(len_cur) * sizeof(int32_t)) == 0) {
                merge = true;
            }
        }
        if (!merge) {
            ++cur_sn;
            sn_starts.push_back(j);
        }
        col_to_sn[j] = cur_sn;
        col_to_off[j] = j - sn_starts[cur_sn];
    }
    sn_starts.push_back(n);
    const int32_t n_sn = static_cast<int32_t>(sn_starts.size()) - 1;

    // 2) 统计每个超节点被上层超节点引用的次数（归零即释放其稠密块）
    std::vector<int32_t> ref_count(static_cast<size_t>(n_sn), 0);
    for (int32_t sid = 0; sid < n_sn; ++sid) {
        int32_t a = sn_starts[sid];
        int32_t w = sn_starts[sid + 1] - a;
        int64_t s0 = indptr[a];
        int64_t e0 = indptr[a + 1];
        int32_t u = static_cast<int32_t>(e0 - s0) - w;
        if (u <= 0) {
            continue;
        }
        if (w == 1 && u == 1) {
            continue;
        }
        int32_t prev_t = -1;
        for (int64_t p = s0 + w; p < e0; ++p) {
            int32_t t_sid = col_to_sn[indices[p]];
            if (t_sid != prev_t) {
                ref_count[t_sid] += 1;
                prev_t = t_sid;
            }
        }
    }

    // 3) 初始化工作区
    std::vector<double> z_diag(static_cast<size_t>(n), 0.0);
    std::vector<std::vector<double>> z_blocks(static_cast<size_t>(n_sn));
    // O(1) 行号映射表：仅当前处理超节点写入有效行偏移，结束时精确清零为 -1
    std::vector<int32_t> row_to_u(static_cast<size_t>(n), -1);

    // 复用临时稠密缓冲，避免高频小堆分配
    std::vector<double> L11_buf;
    std::vector<double> L11_inv_buf;
    std::vector<double> L21_buf;
    std::vector<double> Z21_buf;
    std::vector<double> Z11_buf;
    std::vector<double> sub_buf;
    std::vector<double> prod_buf;
    std::vector<double> prod_t_buf;
    std::vector<int32_t> hit_t_off;
    std::vector<int32_t> hit_u_pos;
    std::vector<int32_t> t_col_offs;

    char ch_L = 'L', ch_N = 'N', ch_R = 'R', ch_T = 'T';
    double one = 1.0, neg_one = -1.0, zero = 0.0;

    // 4) 自底向上超节点 Takahashi 递推
    for (int32_t sid = n_sn - 1; sid >= 0; --sid) {
        const int32_t a = sn_starts[sid];
        const int32_t b = sn_starts[sid + 1];
        const int32_t w = b - a;
        const int64_t s0 = indptr[a];
        const int64_t e0 = indptr[a + 1];
        const int32_t m = static_cast<int32_t>(e0 - s0);
        const int32_t u = m - w;
        const int32_t* rows = indices + s0;

        // 快路径 A：单列零子行（w == 1, u == 0）
        if (w == 1 && u == 0) {
            if (m <= 0 || ldata[s0] == 0.0 || !std::isfinite(ldata[s0])) {
                return false;
            }
            double inv_l0 = 1.0 / ldata[s0];
            double z11 = inv_l0 * inv_l0;
            zdata[s0] = z11;
            z_diag[a] = z11;
            if (ref_count[sid] > 0) {
                z_blocks[sid].assign(1, z11);
            }
            continue;
        }

        // 快路径 B：单列单子行（w == 1, u == 1）
        if (w == 1 && u == 1) {
            if (m < 2 || ldata[s0] == 0.0 || !std::isfinite(ldata[s0])) {
                return false;
            }
            int32_t r1 = rows[1];
            if (r1 < 0 || r1 >= n) {
                return false;
            }
            double inv_l0 = 1.0 / ldata[s0];
            double l1 = ldata[s0 + 1] * inv_l0;
            double z21 = -z_diag[r1] * l1;
            double z11 = inv_l0 * inv_l0 - l1 * z21;
            zdata[s0] = z11;
            zdata[s0 + 1] = z21;
            z_diag[a] = z11;
            if (ref_count[sid] > 0) {
                z_blocks[sid] = {z11, z21};
            }
            continue;
        }

        // 快路径 C：单列多子行（w == 1, u >= 2），零分配双指针/查块计算
        if (w == 1) {
            if (u < 0 || m <= 0 || ldata[s0] == 0.0 || !std::isfinite(ldata[s0])) {
                return false;
            }
            const double inv_l0 = 1.0 / ldata[s0];
            const double inv_l0_sq = inv_l0 * inv_l0;
            L21_buf.resize(static_cast<size_t>(u));
            Z21_buf.assign(static_cast<size_t>(u), 0.0);
            for (int32_t k = 0; k < u; ++k) {
                L21_buf[k] = ldata[s0 + 1 + k] * inv_l0;
                row_to_u[rows[1 + k]] = k;
            }

            int32_t rs = 0;
            while (rs < u) {
                int32_t r_start = rows[1 + rs];
                int32_t t_sid = col_to_sn[r_start];
                int32_t re = rs + 1;
                while (re < u && col_to_sn[rows[1 + re]] == t_sid) {
                    ++re;
                }
                const int32_t t_a = sn_starts[t_sid];
                const int64_t ts0 = indptr[t_a];
                const int64_t te0 = indptr[t_a + 1];
                const int32_t t_m = static_cast<int32_t>(te0 - ts0);
                const int32_t* t_rows = indices + ts0;
                const auto& t_blk = z_blocks[t_sid];
                if (t_sid <= sid || t_blk.empty()) {
                    return false;
                }
                const double* t_ptr = t_blk.data();

                for (int32_t p = rs; p < re; ++p) {
                    const int32_t r_col = rows[1 + p];
                    const int32_t c_off = col_to_off[r_col];
                    if (c_off < 0 || c_off >= t_m || t_rows[c_off] != r_col) {
                        return false;
                    }
                    const double lp = L21_buf[p];
                    const double* col_ptr = t_ptr + static_cast<size_t>(c_off) * static_cast<size_t>(t_m);
                    // 对角元
                    Z21_buf[p] -= col_ptr[c_off] * lp;
                    // 严格下三角元：校验 Cholesky 填充闭包性（u - 1 - p 个严格后继行须全量命中），与 Python 路径 100% 等价
                    double acc_p = 0.0;
                    int32_t hit_strict = 0;
                    if (t_m - c_off - 1 <= (u - p - 1) * 4) {
                        for (int32_t tr = c_off + 1; tr < t_m; ++tr) {
                            int32_t u_pos = row_to_u[t_rows[tr]];
                            if (u_pos > p) {
                                double zv = col_ptr[tr];
                                Z21_buf[u_pos] -= zv * lp;
                                acc_p += zv * L21_buf[u_pos];
                                ++hit_strict;
                            }
                        }
                    } else {
                        // 双指针扫描：当子超节点极高而本超节点很短时更优
                        int32_t tr = c_off + 1;
                        for (int32_t q = p + 1; q < u; ++q) {
                            int32_t target_r = rows[1 + q];
                            while (tr < t_m && t_rows[tr] < target_r) {
                                ++tr;
                            }
                            if (tr < t_m && t_rows[tr] == target_r) {
                                double zv = col_ptr[tr];
                                Z21_buf[q] -= zv * lp;
                                acc_p += zv * L21_buf[q];
                                ++hit_strict;
                                ++tr;
                            }
                        }
                    }
                    if (hit_strict != (u - 1 - p)) {
                        return false;
                    }
                    Z21_buf[p] -= acc_p;
                }

                if (--ref_count[t_sid] == 0) {
                    std::vector<double>().swap(z_blocks[t_sid]);
                }
                rs = re;
            }

            double z11 = inv_l0_sq;
            for (int32_t k = 0; k < u; ++k) {
                double zk = Z21_buf[k];
                zdata[s0 + 1 + k] = zk;
                z11 -= L21_buf[k] * zk;
                row_to_u[rows[1 + k]] = -1;
            }
            zdata[s0] = z11;
            z_diag[a] = z11;
            if (ref_count[sid] > 0) {
                auto& blk = z_blocks[sid];
                blk.resize(static_cast<size_t>(m));
                blk[0] = z11;
                std::memcpy(blk.data() + 1, Z21_buf.data(), static_cast<size_t>(u) * sizeof(double));
            }
            continue;
        }

        // 通用超节点路径（w >= 2，全部列主序直通 BLAS-3）
        const size_t ww = static_cast<size_t>(w) * static_cast<size_t>(w);
        L11_buf.assign(ww, 0.0);
        for (int32_t c = 0; c < w; ++c) {
            int64_t cs = indptr[a + c];
            const double* src = ldata + cs;
            double* dst = L11_buf.data() + static_cast<size_t>(c) * static_cast<size_t>(w) + c;
            std::memcpy(dst, src, static_cast<size_t>(w - c) * sizeof(double));
        }

        // 计算 L11^{-1}（下三角列主序）；统一预检对角元有限且非零，防 w>16 时 LAPACK dtrtri 遇 +Inf 返回 info=0 假逆矩阵
        for (int32_t c = 0; c < w; ++c) {
            const double diag_c = L11_buf[static_cast<size_t>(c) * static_cast<size_t>(w) + static_cast<size_t>(c)];
            if (!(diag_c != 0.0 && std::isfinite(diag_c))) {
                return false;
            }
        }
        L11_inv_buf = L11_buf;
        if (w <= 16) {
            if (!invert_lower_triangular_small(w, L11_inv_buf.data())) {
                return false;
            }
        } else {
            int w_i = w;
            int info = 0;
            blas.dtrtri(&ch_L, &ch_N, &w_i, L11_inv_buf.data(), &w_i, &info);
            if (info != 0) {
                return false;
            }
        }

        // 计算 Z11 = L11^{-T} L11^{-1}（先算下三角，小块直算免多线程 BLAS 同步）
        Z11_buf.assign(ww, 0.0);
        if (w <= 20) {
            dsyrk_lower_trans_small(w, L11_inv_buf.data(), Z11_buf.data());
        } else {
            int w_i = w;
            blas.dsyrk(&ch_L, &ch_T, &w_i, &w_i, &one, L11_inv_buf.data(), &w_i, &zero, Z11_buf.data(), &w_i);
        }

        if (u > 0) {
            const size_t uw = static_cast<size_t>(u) * static_cast<size_t>(w);
            L21_buf.resize(uw);
            for (int32_t c = 0; c < w; ++c) {
                int64_t cs = indptr[a + c];
                const double* src = ldata + cs + (w - c);
                double* dst = L21_buf.data() + static_cast<size_t>(c) * static_cast<size_t>(u);
                std::memcpy(dst, src, static_cast<size_t>(u) * sizeof(double));
            }
            // 原位计算 L21_eff = L21 @ L11^{-1}（求解 X L11 = L21）
            if (static_cast<int64_t>(u) * w * w < 32768) {
                if (!dtrsm_right_lower_small(u, w, L11_buf.data(), L21_buf.data())) {
                    return false;
                }
            } else {
                int u_i = u, w_i = w;
                blas.dtrsm(&ch_R, &ch_L, &ch_N, &ch_N, &u_i, &w_i, &one, L11_buf.data(), &w_i, L21_buf.data(), &u_i);
            }

            // 建立 O(1) 行映射到 [0, u)
            for (int32_t k = 0; k < u; ++k) {
                row_to_u[rows[w + k]] = k;
            }
            Z21_buf.assign(uw, 0.0);

            int32_t rs = 0;
            while (rs < u) {
                int32_t t_sid = col_to_sn[rows[w + rs]];
                int32_t re = rs + 1;
                while (re < u && col_to_sn[rows[w + re]] == t_sid) {
                    ++re;
                }
                const int32_t k_seg = re - rs;
                if (t_sid <= sid || z_blocks[t_sid].empty()) {
                    return false;
                }
                const int32_t t_a = sn_starts[t_sid];
                const int64_t ts0 = indptr[t_a];
                const int64_t te0 = indptr[t_a + 1];
                const int32_t t_m = static_cast<int32_t>(te0 - ts0);
                const int32_t* t_rows = indices + ts0;
                const double* t_ptr = z_blocks[t_sid].data();

                t_col_offs.resize(static_cast<size_t>(k_seg));
                for (int32_t p = 0; p < k_seg; ++p) {
                    const int32_t r_seg = rows[w + rs + p];
                    const int32_t c_off = col_to_off[r_seg];
                    if (c_off < 0 || c_off >= t_m || t_rows[c_off] != r_seg) {
                        return false;
                    }
                    t_col_offs[p] = c_off;
                }
                const int32_t first_col_off = t_col_offs[0];

                // 找出 t_rows[first_col_off : t_m] 中属于当前超节点 u 行的全部交集
                hit_t_off.clear();
                hit_u_pos.clear();
                if (t_m - first_col_off <= (u - rs) * 4) {
                    for (int32_t tr = first_col_off; tr < t_m; ++tr) {
                        int32_t u_pos = row_to_u[t_rows[tr]];
                        if (u_pos >= rs) {
                            hit_t_off.push_back(tr);
                            hit_u_pos.push_back(u_pos);
                        }
                    }
                } else {
                    int32_t tr = first_col_off;
                    for (int32_t q = rs; q < u; ++q) {
                        int32_t target_r = rows[w + q];
                        while (tr < t_m && t_rows[tr] < target_r) {
                            ++tr;
                        }
                        if (tr < t_m && t_rows[tr] == target_r) {
                            hit_t_off.push_back(tr);
                            hit_u_pos.push_back(q);
                            ++tr;
                        }
                    }
                }

                const int32_t m_sub = static_cast<int32_t>(hit_t_off.size());
                // Cholesky 填充闭包性断言：rows[w + rs : w + u] 必须全部落入子超节点行集，否则拒绝非闭包输入
                if (m_sub != (u - rs)) {
                    return false;
                }
                if (m_sub > 0) {
                    // 收集连续列主序子矩阵 sub (m_sub x k_seg)，前 k_seg 行对应对角块（自动对称补齐上三角）
                    sub_buf.resize(static_cast<size_t>(m_sub) * static_cast<size_t>(k_seg));
                    const bool is_contig_rows =
                        (m_sub == (hit_u_pos.back() - rs + 1)) && (hit_u_pos[0] == rs);
                    const bool is_contig_t =
                        (m_sub == (hit_t_off.back() - hit_t_off[0] + 1));

                    for (int32_t p = 0; p < k_seg; ++p) {
                        const double* src_col =
                            t_ptr + static_cast<size_t>(t_col_offs[p]) * static_cast<size_t>(t_m);
                        double* dst_col = sub_buf.data() + static_cast<size_t>(p) * static_cast<size_t>(m_sub);
                        if (is_contig_t) {
                            std::memcpy(dst_col, src_col + hit_t_off[0], static_cast<size_t>(m_sub) * sizeof(double));
                        } else {
                            for (int32_t i = 0; i < m_sub; ++i) {
                                dst_col[i] = src_col[hit_t_off[i]];
                            }
                        }
                    }
                    // 对角块 [0..k_seg) x [0..k_seg) 若在 t_blk 中已对称，可直接用；仍以对称下三角为准镜像保险
                    // （t_blk 的 [0..t_w, 0..t_w) 已对称，故此步已天然满足 sub[i, j] == sub[j, i]）

                    int m_sub_i = m_sub, w_i = w, k_seg_i = k_seg, u_i = u;
                    double* L21_seg = L21_buf.data() + rs;

                    if (is_contig_rows) {
                        // 热路径：行连续，直接原位更新 Z21[rs : rs+m_sub, :] -= sub @ L21_eff[rs:re, :]
                        dgemm_nn_update(
                            m_sub_i, w_i, k_seg_i,
                            neg_one, sub_buf.data(), m_sub_i,
                            L21_seg, u_i,
                            one, Z21_buf.data() + rs, u_i, blas);
                        // 严格下三角部分对称更新 Z21[rs:re, :] -= sub[k_seg:, :]^T @ L21_eff[re : rs+m_sub, :]
                        int m_strict = m_sub - k_seg;
                        if (m_strict > 0) {
                            dgemm_tn_update(
                                k_seg_i, w_i, m_strict,
                                neg_one, sub_buf.data() + k_seg, m_sub_i,
                                L21_buf.data() + re, u_i,
                                one, Z21_buf.data() + rs, u_i, blas);
                        }
                    } else {
                        // 通用散列行路径：先乘进 prod_buf，再回写到 Z21_buf[hit_u_pos]
                        prod_buf.resize(static_cast<size_t>(m_sub) * static_cast<size_t>(w));
                        dgemm_nn_update(
                            m_sub_i, w_i, k_seg_i,
                            neg_one, sub_buf.data(), m_sub_i,
                            L21_seg, u_i,
                            zero, prod_buf.data(), m_sub_i, blas);
                        for (int32_t c = 0; c < w; ++c) {
                            const double* p_col = prod_buf.data() + static_cast<size_t>(c) * static_cast<size_t>(m_sub);
                            double* z_col = Z21_buf.data() + static_cast<size_t>(c) * static_cast<size_t>(u);
                            for (int32_t i = 0; i < m_sub; ++i) {
                                z_col[hit_u_pos[i]] += p_col[i];
                            }
                        }
                        int m_strict = m_sub - k_seg;
                        if (m_strict > 0) {
                            // 将 L21_eff[hit_u_pos[k_seg:]] 紧凑打包后一次矩阵乘
                            prod_t_buf.resize(static_cast<size_t>(m_strict) * static_cast<size_t>(w));
                            for (int32_t c = 0; c < w; ++c) {
                                const double* l_col = L21_buf.data() + static_cast<size_t>(c) * static_cast<size_t>(u);
                                double* pt_col =
                                    prod_t_buf.data() + static_cast<size_t>(c) * static_cast<size_t>(m_strict);
                                for (int32_t i = 0; i < m_strict; ++i) {
                                    pt_col[i] = l_col[hit_u_pos[k_seg + i]];
                                }
                            }
                            dgemm_tn_update(
                                k_seg_i, w_i, m_strict,
                                neg_one, sub_buf.data() + k_seg, m_sub_i,
                                prod_t_buf.data(), m_strict,
                                one, Z21_buf.data() + rs, u_i, blas);
                        }
                    }
                }

                if (--ref_count[t_sid] == 0) {
                    std::vector<double>().swap(z_blocks[t_sid]);
                }
                rs = re;
            }

            // 清理 O(1) 行映射表
            for (int32_t k = 0; k < u; ++k) {
                row_to_u[rows[w + k]] = -1;
            }

            // Z11 -= L21_eff^T @ Z21
            dgemm_tn_update(
                w, w, u,
                neg_one, L21_buf.data(), u,
                Z21_buf.data(), u,
                one, Z11_buf.data(), w, blas);
        }

        // 将 Z11 的下三角对称镜像到上三角（保证供子超节点直读对称对角块）
        for (int32_t c = 0; c < w; ++c) {
            double* col_c = Z11_buf.data() + static_cast<size_t>(c) * static_cast<size_t>(w);
            z_diag[a + c] = col_c[c];
            for (int32_t r = c + 1; r < w; ++r) {
                Z11_buf[static_cast<size_t>(r) * static_cast<size_t>(w) + c] = col_c[r];
            }
        }

        // 写回稀疏输出 zdata（CSC 列主序连续 memcpy）
        for (int32_t c = 0; c < w; ++c) {
            int64_t cs = indptr[a + c];
            const double* z11_col = Z11_buf.data() + static_cast<size_t>(c) * static_cast<size_t>(w) + c;
            std::memcpy(zdata + cs, z11_col, static_cast<size_t>(w - c) * sizeof(double));
            if (u > 0) {
                const double* z21_col = Z21_buf.data() + static_cast<size_t>(c) * static_cast<size_t>(u);
                std::memcpy(zdata + cs + (w - c), z21_col, static_cast<size_t>(u) * sizeof(double));
            }
        }

        // 若仍有上层引用，保存列主序 Z_blk (m x w)
        if (ref_count[sid] > 0) {
            auto& blk = z_blocks[sid];
            blk.resize(static_cast<size_t>(m) * static_cast<size_t>(w));
            for (int32_t c = 0; c < w; ++c) {
                double* dst = blk.data() + static_cast<size_t>(c) * static_cast<size_t>(m);
                const double* z11_col = Z11_buf.data() + static_cast<size_t>(c) * static_cast<size_t>(w);
                std::memcpy(dst, z11_col, static_cast<size_t>(w) * sizeof(double));
                if (u > 0) {
                    const double* z21_col = Z21_buf.data() + static_cast<size_t>(c) * static_cast<size_t>(u);
                    std::memcpy(dst + w, z21_col, static_cast<size_t>(u) * sizeof(double));
                }
            }
        }
    }
    const int64_t total_nnz = indptr[n];
    for (int64_t k = 0; k < total_nnz; ++k) {
        if (!std::isfinite(zdata[k])) {
            return false;
        }
    }
    return true;
}

static PyObject* py_supernodal_selected_inverse(PyObject*, PyObject* args) {
    BlasApi local_blas;
    {
        std::lock_guard<std::mutex> lock(g_blas_mutex);
        local_blas = g_blas;
    }
    if (!local_blas.ready()) {
        PyErr_SetString(PyExc_RuntimeError, "BLAS/LAPACK capsules not registered");
        return nullptr;
    }
    int n_int = 0;
    PyObject *obj_indptr = nullptr, *obj_indices = nullptr, *obj_ldata = nullptr, *obj_zdata = nullptr;
    if (!PyArg_ParseTuple(args, "iOOOO", &n_int, &obj_indptr, &obj_indices, &obj_ldata, &obj_zdata)) {
        return nullptr;
    }
    PyBufGuard g_indptr, g_indices, g_ldata, g_zdata;
    if (!g_indptr.acquire(obj_indptr, PyBUF_C_CONTIGUOUS) ||
        !g_indices.acquire(obj_indices, PyBUF_C_CONTIGUOUS) ||
        !g_ldata.acquire(obj_ldata, PyBUF_C_CONTIGUOUS) ||
        !g_zdata.acquire(obj_zdata, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS)) {
        return nullptr;
    }
    Int64View indptr;
    Int32View indices;
    if (!indptr.bind(g_indptr.view, "indptr") || !indices.bind(g_indices.view, "indices")) {
        return nullptr;
    }
    if (!buf_is_1d_float64(g_ldata.view) || !buf_is_1d_float64(g_zdata.view)) {
        PyErr_SetString(PyExc_ValueError, "ldata and zdata must be 1D float64");
        return nullptr;
    }
    if (n_int < 0 || indptr.size != static_cast<int64_t>(n_int) + 1) {
        PyErr_SetString(PyExc_ValueError, "invalid n or indptr size in supernodal_selected_inverse");
        return nullptr;
    }
    const int64_t nnz = indptr.ptr[n_int];
    const int64_t l_len = static_cast<int64_t>(g_ldata.view.len / 8);
    const int64_t z_len = static_cast<int64_t>(g_zdata.view.len / 8);
    if (nnz < 0 || indices.size < nnz || l_len < nnz || z_len < nnz) {
        PyErr_SetString(PyExc_ValueError, "buffer length smaller than nnz in supernodal_selected_inverse");
        return nullptr;
    }
    const double* ldata = static_cast<const double*>(g_ldata.view.buf);
    double* zdata = static_cast<double*>(g_zdata.view.buf);
    bool ok = false;
    bool alloc_failed = false;
    Py_BEGIN_ALLOW_THREADS
    try {
        ok = run_supernodal_selected_inverse(
            static_cast<int32_t>(n_int), indptr.ptr, indices.ptr, ldata, zdata, local_blas);
    } catch (const std::bad_alloc&) {
        alloc_failed = true;
    }
    Py_END_ALLOW_THREADS
    if (alloc_failed) {
        return PyErr_NoMemory();
    }
    if (!ok) {
        Py_RETURN_FALSE;
    }
    Py_RETURN_TRUE;
}

// ============================================================================
// 3. OpenMP 并行量测杠杆点积 h_i^T Z_low h_i（免构建 H_p 与 SpMM 临时大矩阵）
// ============================================================================
static PyObject* py_leverage_from_selected_inv(PyObject*, PyObject* args) {
    PyObject *obj_hp = nullptr, *obj_hi = nullptr, *obj_hd = nullptr;
    PyObject *obj_invp = nullptr, *obj_zp = nullptr, *obj_zi = nullptr, *obj_zd = nullptr;
    PyObject *obj_lev = nullptr;
    if (!PyArg_ParseTuple(
            args, "OOOOOOOO",
            &obj_hp, &obj_hi, &obj_hd,
            &obj_invp,
            &obj_zp, &obj_zi, &obj_zd,
            &obj_lev)) {
        return nullptr;
    }
    PyBufGuard g_hp, g_hi, g_hd, g_invp, g_zp, g_zi, g_zd, g_lev;
    if (!g_hp.acquire(obj_hp, PyBUF_C_CONTIGUOUS) ||
        !g_hi.acquire(obj_hi, PyBUF_C_CONTIGUOUS) ||
        !g_hd.acquire(obj_hd, PyBUF_C_CONTIGUOUS) ||
        !g_invp.acquire(obj_invp, PyBUF_C_CONTIGUOUS) ||
        !g_zp.acquire(obj_zp, PyBUF_C_CONTIGUOUS) ||
        !g_zi.acquire(obj_zi, PyBUF_C_CONTIGUOUS) ||
        !g_zd.acquire(obj_zd, PyBUF_C_CONTIGUOUS) ||
        !g_lev.acquire(obj_lev, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS)) {
        return nullptr;
    }
    Int64View hp, zp;
    Int32View hi, invp, zi;
    if (!hp.bind(g_hp.view, "H_indptr") ||
        !hi.bind(g_hi.view, "H_indices") ||
        !invp.bind(g_invp.view, "inv_P") ||
        !zp.bind(g_zp.view, "Z_indptr") ||
        !zi.bind(g_zi.view, "Z_indices")) {
        return nullptr;
    }
    if (!buf_is_1d_float64(g_hd.view) || !buf_is_1d_float64(g_zd.view) || !buf_is_1d_float64(g_lev.view)) {
        PyErr_SetString(PyExc_ValueError, "invalid float64 dtype in leverage_from_selected_inv");
        return nullptr;
    }
    if (hp.size < 1 || zp.size < 1) {
        PyErr_SetString(PyExc_ValueError, "empty indptr in leverage_from_selected_inv");
        return nullptr;
    }
    const double* hd = static_cast<const double*>(g_hd.view.buf);
    const double* zd = static_cast<const double*>(g_zd.view.buf);
    double* lev = static_cast<double*>(g_lev.view.buf);
    const int64_t n_meas = hp.size - 1;
    const int64_t n_z = zp.size - 1;
    const int64_t hd_len = static_cast<int64_t>(g_hd.view.len / 8);
    const int64_t zd_len = static_cast<int64_t>(g_zd.view.len / 8);
    const int64_t h_cap = std::min(hi.size, hd_len);
    const int64_t z_cap = std::min(zi.size, zd_len);
    const int64_t lev_len = static_cast<int64_t>(g_lev.view.len / 8);
    if (lev_len < n_meas) {
        PyErr_SetString(PyExc_ValueError, "leverage output buffer too small");
        return nullptr;
    }
    for (int64_t r = 0; r < n_meas; ++r) {
        const int64_t s = hp.ptr[r];
        const int64_t e = hp.ptr[r + 1];
        if (s < 0 || e < s || e > h_cap) {
            PyErr_SetString(PyExc_IndexError, "H_indptr out of bounds in leverage_from_selected_inv");
            return nullptr;
        }
    }
    for (int64_t c = 0; c < n_z; ++c) {
        const int64_t s = zp.ptr[c];
        const int64_t e = zp.ptr[c + 1];
        if (s < 0 || e < s || e > z_cap) {
            PyErr_SetString(PyExc_IndexError, "Z_indptr out of bounds in leverage_from_selected_inv");
            return nullptr;
        }
        int32_t prev_r = -1;
        for (int64_t p = s; p < e; ++p) {
            const int32_t r_cur = zi.ptr[p];
            if (r_cur < 0 || static_cast<int64_t>(r_cur) >= n_z) {
                PyErr_SetString(PyExc_IndexError, "Z_indices out of bounds in leverage_from_selected_inv");
                return nullptr;
            }
            if (r_cur <= prev_r) {
                PyErr_SetString(PyExc_ValueError, "Z_indices must be strictly ascending per column in leverage_from_selected_inv");
                return nullptr;
            }
            prev_r = r_cur;
        }
    }
    long long missing_count = 0;
    std::atomic<bool> alloc_failed{false};

    Py_BEGIN_ALLOW_THREADS
    const int n_threads = (n_meas >= 2048) ? resolve_openmp_threads() : 1;
    #pragma omp parallel num_threads(n_threads) reduction(+:missing_count)
    {
        std::vector<int32_t> cols_buf;
        std::vector<double> vals_buf;
        bool thread_ok = true;
        try {
            cols_buf.reserve(32);
            vals_buf.reserve(32);
        } catch (const std::bad_alloc&) {
            alloc_failed.store(true, std::memory_order_relaxed);
            thread_ok = false;
        }

        #pragma omp for schedule(static, 256)
        for (int64_t r = 0; r < n_meas; ++r) {
            if (!thread_ok || alloc_failed.load(std::memory_order_relaxed)) {
                continue;
            }
            try {
                int64_t s = hp.ptr[r];
                int64_t e = hp.ptr[r + 1];
                int64_t deg = e - s;
                if (deg <= 0) {
                    lev[r] = 0.0;
                    continue;
                }
                if (deg == 1) {
                    double v0 = hd[s];
                    if (v0 == 0.0) {
                        lev[r] = 0.0;
                    } else {
                        const int32_t raw_c0 = hi.ptr[s];
                        if (raw_c0 < 0 || raw_c0 >= invp.size) {
                            lev[r] = std::numeric_limits<double>::quiet_NaN();
                            ++missing_count;
                            continue;
                        }
                        const int32_t c0 = invp.ptr[raw_c0];
                        if (c0 < 0 || c0 >= n_z) {
                            lev[r] = std::numeric_limits<double>::quiet_NaN();
                            ++missing_count;
                            continue;
                        }
                        const int64_t zs0 = zp.ptr[c0];
                        const int64_t ze0 = zp.ptr[c0 + 1];
                        if (zs0 < ze0 && zi.ptr[zs0] == c0) {
                            lev[r] = v0 * v0 * zd[zs0];
                        } else {
                            lev[r] = std::numeric_limits<double>::quiet_NaN();
                            ++missing_count;
                        }
                    }
                    continue;
                }

                cols_buf.clear();
                vals_buf.clear();
                bool row_missing = false;
                for (int64_t p = s; p < e; ++p) {
                    double v = hd[p];
                    if (v != 0.0) {
                        const int32_t raw_c = hi.ptr[p];
                        if (raw_c < 0 || raw_c >= invp.size) {
                            row_missing = true;
                            ++missing_count;
                            continue;
                        }
                        cols_buf.push_back(invp.ptr[raw_c]);
                        vals_buf.push_back(v);
                    }
                }
                const int32_t k = static_cast<int32_t>(cols_buf.size());
                if (k == 0) {
                    lev[r] = row_missing ? std::numeric_limits<double>::quiet_NaN() : 0.0;
                    continue;
                }
                if (k > 1) {
                    if (k <= 32) {
                        for (int32_t i = 1; i < k; ++i) {
                            int32_t kc = cols_buf[i];
                            double kv = vals_buf[i];
                            int32_t j = i - 1;
                            while (j >= 0 && cols_buf[j] > kc) {
                                cols_buf[j + 1] = cols_buf[j];
                                vals_buf[j + 1] = vals_buf[j];
                                --j;
                            }
                            cols_buf[j + 1] = kc;
                            vals_buf[j + 1] = kv;
                        }
                    } else {
                        std::vector<std::pair<int32_t, double>> pairs(static_cast<size_t>(k));
                        for (int32_t i = 0; i < k; ++i) {
                            pairs[static_cast<size_t>(i)] = {cols_buf[i], vals_buf[i]};
                        }
                        std::sort(
                            pairs.begin(),
                            pairs.end(),
                            [](const std::pair<int32_t, double>& a, const std::pair<int32_t, double>& b) {
                                return a.first < b.first;
                            }
                        );
                        for (int32_t i = 0; i < k; ++i) {
                            cols_buf[i] = pairs[static_cast<size_t>(i)].first;
                            vals_buf[i] = pairs[static_cast<size_t>(i)].second;
                        }
                    }
                }
                int32_t ku = 0;
                for (int32_t i = 0; i < k; ++i) {
                    if (ku > 0 && cols_buf[ku - 1] == cols_buf[i]) {
                        vals_buf[ku - 1] += vals_buf[i];
                    } else {
                        cols_buf[ku] = cols_buf[i];
                        vals_buf[ku] = vals_buf[i];
                        ++ku;
                    }
                }

                double acc = 0.0;
                for (int32_t a = 0; a < ku; ++a) {
                    const int32_t ca = cols_buf[a];
                    const double va = vals_buf[a];
                    if (va == 0.0) {
                        continue;
                    }
                    if (ca < 0 || ca >= n_z) {
                        row_missing = true;
                        ++missing_count;
                        continue;
                    }
                    const int64_t zs = zp.ptr[ca];
                    const int64_t ze = zp.ptr[ca + 1];
                    if (zs >= ze || zi.ptr[zs] != ca) {
                        row_missing = true;
                        ++missing_count;
                        continue;
                    }
                    acc += va * va * zd[zs];
                    if (a + 1 < ku) {
                        const int32_t* z_col_idx = zi.ptr + zs + 1;
                        const double* z_col_val = zd + zs + 1;
                        int64_t z_len = ze - zs - 1;
                        int64_t lo = 0;
                        double cross = 0.0;
                        for (int32_t b = a + 1; b < ku; ++b) {
                            const double vb = vals_buf[b];
                            if (vb == 0.0) {
                                continue;
                            }
                            const int32_t cb = cols_buf[b];
                            int64_t hi_b = z_len;
                            while (lo < hi_b) {
                                int64_t mid = lo + ((hi_b - lo) >> 1);
                                if (z_col_idx[mid] < cb) {
                                    lo = mid + 1;
                                } else {
                                    hi_b = mid;
                                }
                            }
                            if (lo < z_len && z_col_idx[lo] == cb) {
                                cross += vb * z_col_val[lo];
                                ++lo;
                            } else {
                                row_missing = true;
                                ++missing_count;
                            }
                        }
                        acc += 2.0 * va * cross;
                    }
                }
                lev[r] = row_missing ? std::numeric_limits<double>::quiet_NaN() : acc;
            } catch (const std::bad_alloc&) {
                alloc_failed.store(true, std::memory_order_relaxed);
                thread_ok = false;
            }
        }
    }
    Py_END_ALLOW_THREADS
    if (alloc_failed.load(std::memory_order_relaxed)) {
        PyErr_NoMemory();
        return nullptr;
    }

    return PyLong_FromLongLong(missing_count);
}

// ============================================================================
// 4. OpenMP 并行固定上三角超集模式 G = A A^T (+ beta I) 数值装配
//    直接接收 A_csc (n x m) -> 跳过零元转 CSR -> 按行并行双指针点积写入 a_out
// ============================================================================
static PyObject* py_assemble_aat_upper_csr(PyObject*, PyObject* args) {
    int n_int = 0;
    double damping = 0.0;
    PyObject *obj_ap = nullptr, *obj_ai = nullptr, *obj_ad = nullptr;
    PyObject *obj_ia = nullptr, *obj_ja = nullptr, *obj_aout = nullptr;
    if (!PyArg_ParseTuple(
            args, "iOOOOOOd",
            &n_int, &obj_ap, &obj_ai, &obj_ad,
            &obj_ia, &obj_ja, &obj_aout, &damping)) {
        return nullptr;
    }
    PyBufGuard g_ap, g_ai, g_ad, g_ia, g_ja, g_aout;
    if (!g_ap.acquire(obj_ap, PyBUF_C_CONTIGUOUS) ||
        !g_ai.acquire(obj_ai, PyBUF_C_CONTIGUOUS) ||
        !g_ad.acquire(obj_ad, PyBUF_C_CONTIGUOUS) ||
        !g_ia.acquire(obj_ia, PyBUF_C_CONTIGUOUS) ||
        !g_ja.acquire(obj_ja, PyBUF_C_CONTIGUOUS) ||
        !g_aout.acquire(obj_aout, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS)) {
        return nullptr;
    }
    Int64View ap;
    Int32View ai, ia, ja;
    if (!ap.bind(g_ap.view, "A_indptr") ||
        !ai.bind(g_ai.view, "A_indices") ||
        !ia.bind(g_ia.view, "ia") ||
        !ja.bind(g_ja.view, "ja")) {
        return nullptr;
    }
    if (!buf_is_1d_float64(g_ad.view) || !buf_is_1d_float64(g_aout.view)) {
        PyErr_SetString(PyExc_ValueError, "invalid float64 dtype in assemble_aat_upper_csr");
        return nullptr;
    }
    if (!std::isfinite(damping) || damping < 0.0) {
        PyErr_SetString(PyExc_ValueError, "damping must be finite and non-negative in assemble_aat_upper_csr");
        return nullptr;
    }
    if (n_int < 0 || ap.size < 1 || ap.ptr[0] != 0 || ia.size < static_cast<int64_t>(n_int) + 1) {
        PyErr_SetString(PyExc_ValueError, "invalid dimensions or A_indptr[0] != 0 in assemble_aat_upper_csr");
        return nullptr;
    }
    const double* ad = static_cast<const double*>(g_ad.view.buf);
    double* a_out = static_cast<double*>(g_aout.view.buf);
    const int32_t n = static_cast<int32_t>(n_int);
    const int64_t ad_len = static_cast<int64_t>(g_ad.view.len / 8);
    const int64_t a_cap = std::min(ai.size, ad_len);
    const int64_t out_cap = std::min(static_cast<int64_t>(g_aout.view.len / 8), ja.size);
    if ((n > 0 && ia.ptr[0] != 0) || ia.ptr[n] < 0 || ia.ptr[n] > out_cap) {
        PyErr_SetString(PyExc_ValueError, "invalid ia start or output buffer too small in assemble_aat_upper_csr");
        return nullptr;
    }
    if (ap.size - 1 > static_cast<int64_t>(INT32_MAX)) {
        PyErr_SetString(PyExc_OverflowError, "A_indptr column count exceeds int32 range");
        return nullptr;
    }
    const int32_t m_cols = static_cast<int32_t>(ap.size - 1);
    for (int32_t col = 0; col < m_cols; ++col) {
        const int64_t s = ap.ptr[col];
        const int64_t e = ap.ptr[col + 1];
        if (s < 0 || e < s || e > a_cap) {
            PyErr_SetString(PyExc_IndexError, "A_indptr out of bounds in assemble_aat_upper_csr");
            return nullptr;
        }
    }
    for (int32_t i = 0; i < n; ++i) {
        const int32_t gs = ia.ptr[i];
        const int32_t ge = ia.ptr[i + 1];
        if (gs < 0 || ge < gs || static_cast<int64_t>(ge) > out_cap) {
            PyErr_SetString(PyExc_IndexError, "ia out of bounds in assemble_aat_upper_csr");
            return nullptr;
        }
    }

    std::atomic<bool> bounds_ok{true};
    std::atomic<bool> pattern_miss{false};
    std::atomic<bool> alloc_failed{false};
    Py_BEGIN_ALLOW_THREADS
    try {
        // Step 1: 跳过 0.0 权重元素，将 A_csc (n x m) 转为压缩行主序 (r_ptr, r_col, r_val)
        // 并按列记录活跃非零行，用于检验是否存在落出 (ia, ja) 超集的耦合项
        std::vector<int64_t> r_ptr(static_cast<size_t>(n) + 1, 0);
        for (int32_t col = 0; col < m_cols && bounds_ok.load(std::memory_order_relaxed); ++col) {
            int64_t s = ap.ptr[col];
            int64_t e = ap.ptr[col + 1];
            for (int64_t p = s; p < e; ++p) {
                const int32_t row = ai.ptr[p];
                if (row < 0 || row >= n) {
                    bounds_ok.store(false, std::memory_order_relaxed);
                    break;
                }
                if (ad[p] != 0.0) {
                    r_ptr[static_cast<size_t>(row) + 1] += 1;
                }
            }
        }
        if (bounds_ok.load(std::memory_order_relaxed)) {
            for (int32_t i = 0; i < n; ++i) {
                r_ptr[static_cast<size_t>(i) + 1] += r_ptr[i];
            }
            const int64_t nz_total = r_ptr[n];
            std::vector<int32_t> r_col(static_cast<size_t>(nz_total));
            std::vector<double> r_val(static_cast<size_t>(nz_total));
            std::vector<int64_t> cur_pos = r_ptr;
            for (int32_t col = 0; col < m_cols; ++col) {
                int64_t s = ap.ptr[col];
                int64_t e = ap.ptr[col + 1];
                for (int64_t p = s; p < e; ++p) {
                    double v = ad[p];
                    if (v != 0.0) {
                        int32_t row = ai.ptr[p];
                        int64_t dst = cur_pos[row];
                        // 合并非规范 CSC 同列重复行索引，避免漏算对角交叉项 2*v1*v2 或非对角双指针跳项
                        if (dst > r_ptr[row] && r_col[dst - 1] == col) {
                            r_val[dst - 1] += v;
                        } else {
                            r_col[dst] = col;
                            r_val[dst] = v;
                            cur_pos[row] = dst + 1;
                        }
                    }
                }
            }

            // Step 2: OpenMP 按行并行装配上三角固定模式数值，使用线程局部 slot 检测并拒绝超集外非零耦合项
            const int n_threads = (n >= 2048) ? resolve_openmp_threads() : 1;
            #pragma omp parallel num_threads(n_threads)
            {
                std::vector<int32_t> slot;
                bool thread_ok = true;
                try {
                    slot.assign(static_cast<size_t>(n), -1);
                } catch (const std::bad_alloc&) {
                    thread_ok = false;
                    alloc_failed.store(true, std::memory_order_relaxed);
                }
                #pragma omp for schedule(dynamic, 128)
                for (int32_t i = 0; i < n; ++i) {
                    if (!thread_ok || alloc_failed.load(std::memory_order_relaxed) || !bounds_ok.load(std::memory_order_relaxed)) {
                        continue;
                    }
                    const int32_t gs = ia.ptr[i];
                    const int32_t ge = ia.ptr[i + 1];
                    bool row_bad = false;
                    bool saw_diag = false;
                    int32_t prev_j = i - 1;
                    for (int32_t gp = gs; gp < ge; ++gp) {
                        const int32_t j = ja.ptr[gp];
                        if (j <= prev_j || j >= n || slot[j] >= 0) {
                            row_bad = true;
                            break;
                        }
                        prev_j = j;
                        if (j == i) {
                            saw_diag = true;
                            a_out[gp] = damping;
                        } else {
                            a_out[gp] = 0.0;
                        }
                        slot[j] = gp;
                    }
                    if (row_bad) {
                        bounds_ok.store(false, std::memory_order_relaxed);
                        for (int32_t gp = gs; gp < ge; ++gp) {
                            const int32_t j = ja.ptr[gp];
                            if (j >= 0 && j < n) slot[j] = -1;
                        }
                        continue;
                    }
                    if (damping != 0.0 && !saw_diag) {
                        pattern_miss.store(true, std::memory_order_relaxed);
                    }
                    const int64_t is = r_ptr[i];
                    const int64_t ie = cur_pos[i];
                    for (int64_t rk = is; rk < ie; ++rk) {
                        const double vi = r_val[rk];
                        if (vi == 0.0) {
                            continue;
                        }
                        const int32_t col = r_col[rk];
                        const int64_t cs = ap.ptr[col];
                        const int64_t ce = ap.ptr[col + 1];
                        for (int64_t p = cs; p < ce; ++p) {
                            const int32_t j = ai.ptr[p];
                            if (j < i) {
                                continue;
                            }
                            const double vj = ad[p];
                            if (vj != 0.0) {
                                const int32_t gp = slot[j];
                                if (gp >= 0) {
                                    a_out[gp] += vi * vj;
                                } else {
                                    pattern_miss.store(true, std::memory_order_relaxed);
                                }
                            }
                        }
                    }
                    for (int32_t gp = gs; gp < ge; ++gp) {
                        slot[ja.ptr[gp]] = -1;
                    }
                }
            }
        }
    } catch (const std::bad_alloc&) {
        alloc_failed.store(true, std::memory_order_relaxed);
    }
    Py_END_ALLOW_THREADS
    if (alloc_failed.load(std::memory_order_relaxed)) {
        return PyErr_NoMemory();
    }
    if (!bounds_ok.load(std::memory_order_relaxed)) {
        PyErr_SetString(PyExc_IndexError, "index out of bounds or duplicate ja in assemble_aat_upper_csr");
        return nullptr;
    }
    if (pattern_miss.load(std::memory_order_relaxed)) {
        Py_RETURN_FALSE;
    }

    Py_RETURN_TRUE;
}

// ============================================================================
// 5. 静态 CSC->CSR 转置索引映射构建（仅首次固定模式时执行一次）
//    返回 (is_col_sorted) 并原地填充 r_ptr / r_col / r_src_pos
// ============================================================================
static PyObject* py_build_csc_transpose_map(PyObject*, PyObject* args) {
    int n_int = 0;
    PyObject *obj_ap = nullptr, *obj_ai = nullptr;
    PyObject *obj_rptr = nullptr, *obj_rcol = nullptr, *obj_rsrc = nullptr;
    if (!PyArg_ParseTuple(
            args, "iOOOOO",
            &n_int, &obj_ap, &obj_ai, &obj_rptr, &obj_rcol, &obj_rsrc)) {
        return nullptr;
    }
    PyBufGuard g_ap, g_ai, g_rptr, g_rcol, g_rsrc;
    if (!g_ap.acquire(obj_ap, PyBUF_C_CONTIGUOUS) ||
        !g_ai.acquire(obj_ai, PyBUF_C_CONTIGUOUS) ||
        !g_rptr.acquire(obj_rptr, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) ||
        !g_rcol.acquire(obj_rcol, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) ||
        !g_rsrc.acquire(obj_rsrc, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS)) {
        return nullptr;
    }
    Int64View ap;
    Int32View ai;
    if (!ap.bind(g_ap.view, "A_indptr") || !ai.bind(g_ai.view, "A_indices")) {
        return nullptr;
    }
    if (g_rptr.view.itemsize != 8 || g_rcol.view.itemsize != 4 || g_rsrc.view.itemsize != 8) {
        PyErr_SetString(PyExc_TypeError, "r_ptr/r_src must be int64 and r_col must be int32");
        return nullptr;
    }
    const int32_t n = static_cast<int32_t>(n_int);
    if (n < 0 || ap.size < 1) {
        PyErr_SetString(PyExc_ValueError, "invalid n or A_indptr size");
        return nullptr;
    }
    if (ap.size - 1 > static_cast<int64_t>(INT32_MAX)) {
        PyErr_SetString(PyExc_OverflowError, "A_indptr column count exceeds int32 range");
        return nullptr;
    }
    const int32_t m_cols = static_cast<int32_t>(ap.size - 1);
    const int64_t nnz_used = (m_cols >= 0) ? ap.ptr[m_cols] : 0;
    if (ap.ptr[0] != 0 || nnz_used < 0 || nnz_used > ai.size) {
        PyErr_SetString(PyExc_ValueError, "invalid CSC indptr start or nnz range");
        return nullptr;
    }
    const int64_t rptr_len = static_cast<int64_t>(g_rptr.view.len / g_rptr.view.itemsize);
    const int64_t rcol_len = static_cast<int64_t>(g_rcol.view.len / g_rcol.view.itemsize);
    const int64_t rsrc_len = static_cast<int64_t>(g_rsrc.view.len / g_rsrc.view.itemsize);
    if (!buf_is_1d_int64(g_rptr.view) || !buf_is_1d_int32(g_rcol.view) || !buf_is_1d_int64(g_rsrc.view)) {
        PyErr_SetString(PyExc_ValueError, "invalid output dtypes for transpose map");
        return nullptr;
    }
    if (rptr_len < static_cast<int64_t>(n) + 1 || rcol_len < nnz_used || rsrc_len < nnz_used) {
        PyErr_SetString(PyExc_ValueError, "output buffer length too small for transpose map");
        return nullptr;
    }
    int64_t* r_ptr = static_cast<int64_t*>(g_rptr.view.buf);
    int32_t* r_col = static_cast<int32_t*>(g_rcol.view.buf);
    int64_t* r_src = static_cast<int64_t*>(g_rsrc.view.buf);

    int is_sorted = 1;
    int bounds_ok = 1;
    bool alloc_failed = false;
    Py_BEGIN_ALLOW_THREADS
    try {
        std::fill(r_ptr, r_ptr + static_cast<size_t>(n) + 1, int64_t(0));
        for (int32_t col = 0; col < m_cols && bounds_ok; ++col) {
            const int64_t s = ap.ptr[col];
            const int64_t e = ap.ptr[col + 1];
            if (s < 0 || e < s || e > nnz_used) {
                bounds_ok = 0;
                break;
            }
            int32_t prev_row = -1;
            for (int64_t p = s; p < e; ++p) {
                const int32_t row = ai.ptr[p];
                if (row < 0 || row >= n) {
                    bounds_ok = 0;
                    break;
                }
                if (row <= prev_row) {
                    is_sorted = 0;
                }
                prev_row = row;
                r_ptr[static_cast<size_t>(row) + 1] += 1;
            }
        }
        if (bounds_ok) {
            for (int32_t i = 0; i < n; ++i) {
                r_ptr[static_cast<size_t>(i) + 1] += r_ptr[i];
            }
            if (r_ptr[n] > rcol_len || r_ptr[n] > rsrc_len) {
                bounds_ok = 0;
            } else {
                std::vector<int64_t> cur_pos(r_ptr, r_ptr + static_cast<size_t>(n) + 1);
                for (int32_t col = 0; col < m_cols; ++col) {
                    const int64_t s = ap.ptr[col];
                    const int64_t e = ap.ptr[col + 1];
                    for (int64_t p = s; p < e; ++p) {
                        const int32_t row = ai.ptr[p];
                        const int64_t dst = cur_pos[static_cast<size_t>(row)]++;
                        r_col[dst] = col;
                        r_src[dst] = p;
                    }
                }
            }
        }
    } catch (const std::bad_alloc&) {
        alloc_failed = true;
    }
    Py_END_ALLOW_THREADS
    if (alloc_failed) {
        PyErr_NoMemory();
        return nullptr;
    }
    if (!bounds_ok) {
        PyErr_SetString(PyExc_IndexError, "CSC row index or indptr out of range");
        return nullptr;
    }

    return PyBool_FromLong(is_sorted);
}

// ============================================================================
// 6. 固定模式 Gustavson OpenMP 并行装配 G = A A^T (+ beta I)
//    复用预计算转置映射 (r_ptr, r_col, r_src)，零转置、零重分配、零双指针归并
// ============================================================================
static PyObject* py_assemble_aat_upper_csr_cached(PyObject*, PyObject* args) {
    int n_int = 0;
    int col_sorted = 0;
    double damping = 0.0;
    PyObject *obj_ap = nullptr, *obj_ai = nullptr, *obj_ad = nullptr;
    PyObject *obj_rptr = nullptr, *obj_rcol = nullptr, *obj_rsrc = nullptr;
    PyObject *obj_ia = nullptr, *obj_ja = nullptr, *obj_aout = nullptr;
    if (!PyArg_ParseTuple(
            args, "iOOOOOOOOOdi",
            &n_int, &obj_ap, &obj_ai, &obj_ad,
            &obj_rptr, &obj_rcol, &obj_rsrc,
            &obj_ia, &obj_ja, &obj_aout, &damping, &col_sorted)) {
        return nullptr;
    }
    PyBufGuard g_ap, g_ai, g_ad, g_rptr, g_rcol, g_rsrc, g_ia, g_ja, g_aout;
    if (!g_ap.acquire(obj_ap, PyBUF_C_CONTIGUOUS) ||
        !g_ai.acquire(obj_ai, PyBUF_C_CONTIGUOUS) ||
        !g_ad.acquire(obj_ad, PyBUF_C_CONTIGUOUS) ||
        !g_rptr.acquire(obj_rptr, PyBUF_C_CONTIGUOUS) ||
        !g_rcol.acquire(obj_rcol, PyBUF_C_CONTIGUOUS) ||
        !g_rsrc.acquire(obj_rsrc, PyBUF_C_CONTIGUOUS) ||
        !g_ia.acquire(obj_ia, PyBUF_C_CONTIGUOUS) ||
        !g_ja.acquire(obj_ja, PyBUF_C_CONTIGUOUS) ||
        !g_aout.acquire(obj_aout, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS)) {
        return nullptr;
    }
    Int64View ap, rptr, rsrc;
    Int32View ai, rcol, ia, ja;
    if (!ap.bind(g_ap.view, "A_indptr") ||
        !ai.bind(g_ai.view, "A_indices") ||
        !rptr.bind(g_rptr.view, "r_ptr") ||
        !rcol.bind(g_rcol.view, "r_col") ||
        !rsrc.bind(g_rsrc.view, "r_src") ||
        !ia.bind(g_ia.view, "ia") ||
        !ja.bind(g_ja.view, "ja")) {
        return nullptr;
    }
    if (!buf_is_1d_float64(g_ad.view) || !buf_is_1d_float64(g_aout.view)) {
        PyErr_SetString(PyExc_ValueError, "invalid float64 dtype in assemble_aat_upper_csr_cached");
        return nullptr;
    }
    if (!std::isfinite(damping) || damping < 0.0) {
        PyErr_SetString(PyExc_ValueError, "damping must be finite and non-negative in assemble_aat_upper_csr_cached");
        return nullptr;
    }
    if (n_int < 0 || ap.size < 1 || ap.ptr[0] != 0 || ia.size < static_cast<int64_t>(n_int) + 1 || rptr.size < static_cast<int64_t>(n_int) + 1) {
        PyErr_SetString(PyExc_ValueError, "invalid dimensions or A_indptr[0] != 0 in assemble_aat_upper_csr_cached");
        return nullptr;
    }
    const double* ad = static_cast<const double*>(g_ad.view.buf);
    const int64_t ad_len = static_cast<int64_t>(g_ad.view.len / 8);
    double* a_out = static_cast<double*>(g_aout.view.buf);
    const int64_t aout_len = static_cast<int64_t>(g_aout.view.len / 8);
    const int32_t n = static_cast<int32_t>(n_int);
    const int64_t m_cols = static_cast<int64_t>(ap.size - 1);
    const int64_t max_p = std::min(static_cast<int64_t>(ai.size), ad_len);
    if (rptr.ptr[0] != 0 || rptr.ptr[n] != ap.ptr[m_cols] || ap.ptr[m_cols] < 0 || ap.ptr[m_cols] > max_p) {
        PyErr_SetString(PyExc_ValueError, "inconsistent r_ptr / A_indptr bounds in assemble_aat_upper_csr_cached");
        return nullptr;
    }
    if ((n > 0 && ia.ptr[0] != 0) || ia.ptr[n] < 0 || ia.ptr[n] > aout_len || ia.ptr[n] > ja.size) {
        PyErr_SetString(PyExc_ValueError, "output buffer too small or invalid ia[0] in assemble_aat_upper_csr_cached");
        return nullptr;
    }
    for (int32_t i = 0; i < n; ++i) {
        const int32_t gs = ia.ptr[i];
        const int32_t ge = ia.ptr[i + 1];
        if (gs < 0 || ge < gs || ge > ja.size || ge > aout_len) {
            PyErr_SetString(PyExc_ValueError, "non-monotonic or out-of-bounds ia in assemble_aat_upper_csr_cached");
            return nullptr;
        }
        const int64_t rs = rptr.ptr[i];
        const int64_t re = rptr.ptr[i + 1];
        if (rs < 0 || re < rs || re > rcol.size || re > rsrc.size) {
            PyErr_SetString(PyExc_ValueError, "non-monotonic or out-of-bounds rptr in assemble_aat_upper_csr_cached");
            return nullptr;
        }
    }

    std::atomic<bool> pattern_miss{false};
    std::atomic<bool> bounds_failed{false};
    std::atomic<bool> alloc_failed{false};
    std::atomic<bool> nonfinite_found{false};
    std::atomic<bool> nonfinite_out{false};
    Py_BEGIN_ALLOW_THREADS
    const int n_threads = (n >= 2048) ? resolve_openmp_threads() : 1;
    #pragma omp parallel num_threads(n_threads)
    {
        // 线程局部复用 slot 缓冲，消除每轮调用 n_threads * n * 4B 反复 malloc / memset(-1) / free
        static thread_local std::vector<int32_t> slot;
        bool thread_ok = true;
        if (static_cast<int64_t>(slot.size()) < static_cast<int64_t>(n)) {
            try {
                slot.assign(static_cast<size_t>(n), -1);
            } catch (const std::bad_alloc&) {
                alloc_failed.store(true, std::memory_order_relaxed);
                thread_ok = false;
            }
        }
        #pragma omp for schedule(dynamic, 128)
        for (int32_t i = 0; i < n; ++i) {
            if (
                !thread_ok
                || bounds_failed.load(std::memory_order_relaxed)
                || alloc_failed.load(std::memory_order_relaxed)
            ) {
                continue;
            }
            const int32_t gs = ia.ptr[i];
            const int32_t ge = ia.ptr[i + 1];
            if (gs < 0 || ge < gs || ge > ja.size || ge > aout_len) {
                bounds_failed.store(true, std::memory_order_relaxed);
                continue;
            }
            bool row_bad = false;
            bool has_diag = false;
            int32_t prev_j = i - 1;
            int32_t filled_end = gs;
            for (int32_t gp = gs; gp < ge; ++gp) {
                const int32_t j = ja.ptr[gp];
                if (j <= prev_j || j >= n || slot[j] >= 0) {
                    row_bad = true;
                    break;
                }
                prev_j = j;
                if (j == i) {
                    has_diag = true;
                    a_out[gp] = damping;
                } else {
                    a_out[gp] = 0.0;
                }
                slot[j] = gp;
                filled_end = gp + 1;
            }
            if (!row_bad && damping != 0.0 && !has_diag) {
                pattern_miss.store(true, std::memory_order_relaxed);
            }
            const int64_t rs = rptr.ptr[i];
            const int64_t re = rptr.ptr[i + 1];
            if (row_bad || rs < 0 || re < rs || re > rcol.size || re > rsrc.size) {
                bounds_failed.store(true, std::memory_order_relaxed);
                for (int32_t gp = gs; gp < filled_end; ++gp) {
                    const int32_t j = ja.ptr[gp];
                    if (j >= 0 && j < n) slot[j] = -1;
                }
                continue;
            }
            if (col_sorted) {
                for (int64_t rk = rs; rk < re; ++rk) {
                    const int64_t p0 = rsrc.ptr[rk];
                    const int32_t col = rcol.ptr[rk];
                    if (p0 < 0 || p0 >= max_p || col < 0 || col >= m_cols) {
                        bounds_failed.store(true, std::memory_order_relaxed);
                        break;
                    }
                    const double vi = ad[p0];
                    if (!std::isfinite(vi)) {
                        nonfinite_found.store(true, std::memory_order_relaxed);
                        continue;
                    }
                    if (vi == 0.0) {
                        continue;
                    }
                    const int64_t cs = ap.ptr[col];
                    const int64_t ce = ap.ptr[col + 1];
                    if (cs < 0 || p0 < cs || ce <= p0 || ce > max_p || ai.ptr[p0] != i) {
                        bounds_failed.store(true, std::memory_order_relaxed);
                        break;
                    }
                    int32_t prev_j_cs = i - 1;
                    for (int64_t p = p0; p < ce; ++p) {
                        const int32_t j = ai.ptr[p];
                        if (j < i || j >= n || j <= prev_j_cs) {
                            bounds_failed.store(true, std::memory_order_relaxed);
                            break;
                        }
                        prev_j_cs = j;
                        const double vj = ad[p];
                        if (vj != 0.0) {
                            const int32_t gp = slot[j];
                            if (gp >= 0) {
                                a_out[gp] += vi * vj;
                            } else {
                                pattern_miss.store(true, std::memory_order_relaxed);
                            }
                        }
                    }
                }
            } else {
                for (int64_t rk = rs; rk < re; ++rk) {
                    const int64_t p0 = rsrc.ptr[rk];
                    const int32_t col = rcol.ptr[rk];
                    if (p0 < 0 || p0 >= max_p || col < 0 || col >= m_cols) {
                        bounds_failed.store(true, std::memory_order_relaxed);
                        break;
                    }
                    const double vi = ad[p0];
                    if (!std::isfinite(vi)) {
                        nonfinite_found.store(true, std::memory_order_relaxed);
                        continue;
                    }
                    if (vi == 0.0) {
                        continue;
                    }
                    const int64_t cs = ap.ptr[col];
                    const int64_t ce = ap.ptr[col + 1];
                    if (cs < 0 || p0 < cs || ce <= p0 || ce > max_p || ai.ptr[p0] != i) {
                        bounds_failed.store(true, std::memory_order_relaxed);
                        break;
                    }
                    for (int64_t p = cs; p < ce; ++p) {
                        const int32_t j = ai.ptr[p];
                        if (j < 0 || j >= n) {
                            bounds_failed.store(true, std::memory_order_relaxed);
                            break;
                        }
                        if (j >= i) {
                            const double vj = ad[p];
                            if (vj != 0.0) {
                                const int32_t gp = slot[j];
                                if (gp >= 0) {
                                    a_out[gp] += vi * vj;
                                } else {
                                    pattern_miss.store(true, std::memory_order_relaxed);
                                }
                            }
                        }
                    }
                }
            }
            for (int32_t gp = gs; gp < ge; ++gp) {
                slot[ja.ptr[gp]] = -1;
                if (!std::isfinite(a_out[gp])) {
                    nonfinite_out.store(true, std::memory_order_relaxed);
                }
            }
        }
    }
    Py_END_ALLOW_THREADS
    if (alloc_failed.load(std::memory_order_relaxed)) {
        PyErr_NoMemory();
        return nullptr;
    }
    if (nonfinite_found.load(std::memory_order_relaxed)) {
        PyErr_SetString(PyExc_ValueError, "non-finite entries in A_csc.data in assemble_aat_upper_csr_cached");
        return nullptr;
    }
    if (bounds_failed.load(std::memory_order_relaxed)) {
        PyErr_SetString(PyExc_IndexError, "index out of bounds in assemble_aat_upper_csr_cached");
        return nullptr;
    }

    if (pattern_miss.load(std::memory_order_relaxed) || nonfinite_out.load(std::memory_order_relaxed)) {
        Py_RETURN_FALSE;
    }
    Py_RETURN_TRUE;
}

// ============================================================================
// 7. OpenMP 并行复电压计算 voltage * exp(1j * theta)
// ============================================================================
static PyObject* py_complex_voltage(PyObject*, PyObject* args) {
    PyObject *obj_theta = nullptr, *obj_voltage = nullptr, *obj_out = nullptr;
    if (!PyArg_ParseTuple(args, "OOO", &obj_theta, &obj_voltage, &obj_out)) {
        return nullptr;
    }
    PyBufGuard g_theta, g_voltage, g_out;
    if (!g_theta.acquire(obj_theta, PyBUF_C_CONTIGUOUS) ||
        !g_voltage.acquire(obj_voltage, PyBUF_C_CONTIGUOUS) ||
        !g_out.acquire(obj_out, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS)) {
        return nullptr;
    }
    if (!buf_is_1d_float64(g_theta.view) || !buf_is_1d_float64(g_voltage.view) || !buf_is_1d_complex128(g_out.view)) {
        PyErr_SetString(PyExc_ValueError, "theta/voltage must be 1D float64 and out must be 1D complex128");
        return nullptr;
    }
    const int64_t n = static_cast<int64_t>(g_theta.view.len / 8);
    if (static_cast<int64_t>(g_voltage.view.len / 8) != n || static_cast<int64_t>(g_out.view.len / 16) != n) {
        PyErr_SetString(PyExc_ValueError, "array length mismatch in complex_voltage");
        return nullptr;
    }
    const double* theta = static_cast<const double*>(g_theta.view.buf);
    const double* voltage = static_cast<const double*>(g_voltage.view.buf);
    double* out = static_cast<double*>(g_out.view.buf);

    Py_BEGIN_ALLOW_THREADS
    // 轻量内存带宽受限核保持单线程执行，避免唤醒 MSVC vcomp140 线程池与 MKL libiomp5md 自旋争抢 CPU
    for (int64_t i = 0; i < n; ++i) {
        const double v = voltage[i];
        const double th = theta[i];
        out[2 * i] = v * std::cos(th);
        out[2 * i + 1] = v * std::sin(th);
    }
    Py_END_ALLOW_THREADS

    Py_RETURN_TRUE;
}

// 通用输出通道：支持按槽位直接散射写入目标稀疏 CSR 缓冲或连续写入独立数组
struct ScatterChannel {
    double* dst = nullptr;
    const int64_t* slots = nullptr;
    int64_t dst_len = 0;

    inline void write(int64_t k, double val) const noexcept {
        if (dst == nullptr || k < 0) {
            return;
        }
        if (slots != nullptr) {
            const int64_t s = slots[k];
            if (s >= 0 && s < dst_len) {
                dst[s] = val;
            }
        } else if (k < dst_len) {
            dst[k] = val;
        }
    }
};

static bool bind_scatter_channel(
    PyObject* obj_dst,
    PyObject* obj_slots,
    int64_t expected_k,
    PyBufGuard& g_dst,
    PyBufGuard& g_slots,
    ScatterChannel& ch) {
    ch.dst = nullptr;
    ch.slots = nullptr;
    ch.dst_len = 0;
    if (obj_dst == nullptr || obj_dst == Py_None) {
        return true;
    }
    if (!g_dst.acquire(obj_dst, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS)) {
        return false;
    }
    if (!buf_is_1d_float64(g_dst.view)) {
        PyErr_SetString(PyExc_ValueError, "scatter destination must be 1D float64");
        return false;
    }
    ch.dst = static_cast<double*>(g_dst.view.buf);
    ch.dst_len = static_cast<int64_t>(g_dst.view.len / 8);
    if (obj_slots != nullptr && obj_slots != Py_None) {
        if (!g_slots.acquire(obj_slots, PyBUF_C_CONTIGUOUS)) {
            return false;
        }
        if (!buf_is_1d_int64(g_slots.view)) {
            PyErr_SetString(PyExc_ValueError, "scatter slots must be 1D int64");
            return false;
        }
        const int64_t slen = static_cast<int64_t>(g_slots.view.len / 8);
        if (slen == 0) {
            ch.dst = nullptr;
            return true;
        }
        if (slen != expected_k) {
            PyErr_SetString(PyExc_ValueError, "scatter slots length mismatch");
            return false;
        }
        ch.slots = static_cast<const int64_t*>(g_slots.view.buf);
        for (int64_t k = 0; k < slen; ++k) {
            if (ch.slots[k] >= ch.dst_len) {
                PyErr_SetString(PyExc_IndexError, "scatter slot index out of destination bounds");
                return false;
            }
        }
    } else if (ch.dst_len < expected_k) {
        PyErr_SetString(PyExc_ValueError, "output buffer too short");
        return false;
    }
    return true;
}

// ============================================================================
// 8. OpenMP 并行 AC 支路/变压器功率量测求值
// ============================================================================
static PyObject* py_eval_ac_branch_power_values(PyObject*, PyObject* args) {
    PyObject *obj_values = nullptr, *obj_rows = nullptr;
    PyObject *obj_own = nullptr, *obj_other = nullptr, *obj_third = nullptr;
    PyObject *obj_is_p = nullptr;
    PyObject *obj_ys = nullptr, *obj_ym = nullptr, *obj_yt = nullptr;
    PyObject *obj_vc = nullptr;
    int has_third = 0;
    if (!PyArg_ParseTuple(
            args, "OOOOOOOOOOi",
            &obj_values, &obj_rows, &obj_own, &obj_other, &obj_third,
            &obj_is_p, &obj_ys, &obj_ym, &obj_yt, &obj_vc, &has_third)) {
        return nullptr;
    }
    PyBufGuard g_val, g_rows, g_own, g_other, g_third, g_isp, g_ys, g_ym, g_yt, g_vc;
    if (!g_val.acquire(obj_values, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) ||
        !g_rows.acquire(obj_rows, PyBUF_C_CONTIGUOUS) ||
        !g_own.acquire(obj_own, PyBUF_C_CONTIGUOUS) ||
        !g_other.acquire(obj_other, PyBUF_C_CONTIGUOUS) ||
        !g_isp.acquire(obj_is_p, PyBUF_C_CONTIGUOUS) ||
        !g_ys.acquire(obj_ys, PyBUF_C_CONTIGUOUS) ||
        !g_ym.acquire(obj_ym, PyBUF_C_CONTIGUOUS) ||
        !g_vc.acquire(obj_vc, PyBUF_C_CONTIGUOUS)) {
        return nullptr;
    }
    if (has_third) {
        if (!g_third.acquire(obj_third, PyBUF_C_CONTIGUOUS) ||
            !g_yt.acquire(obj_yt, PyBUF_C_CONTIGUOUS)) {
            return nullptr;
        }
    }
    Int64View rows, own, other, third;
    if (!rows.bind(g_rows.view, "rows") ||
        !own.bind(g_own.view, "own") ||
        !other.bind(g_other.view, "other")) {
        return nullptr;
    }
    if (has_third && !third.bind(g_third.view, "third")) {
        return nullptr;
    }
    if (!buf_is_1d_float64(g_val.view) || !buf_is_1d_bool_or_u8(g_isp.view) ||
        !buf_is_1d_complex128(g_ys.view) || !buf_is_1d_complex128(g_ym.view) || !buf_is_1d_complex128(g_vc.view) ||
        (has_third && !buf_is_1d_complex128(g_yt.view))) {
        PyErr_SetString(PyExc_ValueError, "invalid dtype in eval_ac_branch_power_values");
        return nullptr;
    }
    const int64_t m = rows.size;
    const int64_t n_values = static_cast<int64_t>(g_val.view.len / 8);
    const int64_t n_vc = static_cast<int64_t>(g_vc.view.len / 16);
    if (own.size != m || other.size != m ||
        static_cast<int64_t>(g_isp.view.len) != m ||
        static_cast<int64_t>(g_ys.view.len / 16) != m ||
        static_cast<int64_t>(g_ym.view.len / 16) != m ||
        (has_third && (third.size != m || static_cast<int64_t>(g_yt.view.len / 16) != m))) {
        PyErr_SetString(PyExc_ValueError, "array length mismatch in eval_ac_branch_power_values");
        return nullptr;
    }
    for (int64_t k = 0; k < m; ++k) {
        const int64_t r = rows.ptr[k];
        const int64_t io = own.ptr[k];
        const int64_t it = other.ptr[k];
        if (r < 0 || r >= n_values || io < 0 || io >= n_vc || it < 0 || it >= n_vc ||
            (has_third && (third.ptr[k] < 0 || third.ptr[k] >= n_vc))) {
            PyErr_SetString(PyExc_IndexError, "index out of bounds in eval_ac_branch_power_values");
            return nullptr;
        }
    }
    double* values = static_cast<double*>(g_val.view.buf);
    const uint8_t* is_p = static_cast<const uint8_t*>(g_isp.view.buf);
    const double* ys = static_cast<const double*>(g_ys.view.buf);
    const double* ym = static_cast<const double*>(g_ym.view.buf);
    const double* yt = has_third ? static_cast<const double*>(g_yt.view.buf) : nullptr;
    const double* vc = static_cast<const double*>(g_vc.view.buf);

    Py_BEGIN_ALLOW_THREADS
    // 轻量内存带宽核单线程执行，零线程唤醒且不干扰 MKL PARDISO 线程池
    for (int64_t k = 0; k < m; ++k) {
        const int64_t io = own.ptr[k];
        const int64_t it = other.ptr[k];
        const double vo_r = vc[2 * io];
        const double vo_i = vc[2 * io + 1];
        const double vt_r = vc[2 * it];
        const double vt_i = vc[2 * it + 1];

        const double ys_r = ys[2 * k];
        const double ys_i = ys[2 * k + 1];
        const double ym_r = ym[2 * k];
        const double ym_i = ym[2 * k + 1];

        double cur_r = (ys_r * vo_r - ys_i * vo_i) + (ym_r * vt_r - ym_i * vt_i);
        double cur_i = (ys_r * vo_i + ys_i * vo_r) + (ym_r * vt_i + ym_i * vt_r);
        if (has_third) {
            const int64_t i3 = third.ptr[k];
            const double v3_r = vc[2 * i3];
            const double v3_i = vc[2 * i3 + 1];
            const double yt_r = yt[2 * k];
            const double yt_i = yt[2 * k + 1];
            cur_r += yt_r * v3_r - yt_i * v3_i;
            cur_i += yt_r * v3_i + yt_i * v3_r;
        }
        // S = v_own * conj(I)
        if (is_p[k]) {
            values[rows.ptr[k]] = vo_r * cur_r + vo_i * cur_i;
        } else {
            values[rows.ptr[k]] = vo_i * cur_r - vo_r * cur_i;
        }
    }
    Py_END_ALLOW_THREADS

    Py_RETURN_TRUE;
}

// ============================================================================
// 9. OpenMP 并行 AC 支路/变压器功率雅可比计算（支持固定模式直写目标 CSR 缓冲）
// ============================================================================
static PyObject* py_fill_ac_branch_power_jacobian(PyObject*, PyObject* args) {
    PyObject *obj_own = nullptr, *obj_other = nullptr, *obj_third = nullptr;
    PyObject *obj_is_p = nullptr;
    PyObject *obj_ysc = nullptr, *obj_ymc = nullptr, *obj_ytc = nullptr;
    PyObject *obj_v = nullptr, *obj_vc = nullptr;
    int has_third = 0;
    PyObject *d0 = nullptr, *s0 = nullptr, *d1 = nullptr, *s1 = nullptr;
    PyObject *d2 = nullptr, *s2 = nullptr, *d3 = nullptr, *s3 = nullptr;
    PyObject *d4 = nullptr, *s4 = nullptr, *d5 = nullptr, *s5 = nullptr;
    if (!PyArg_ParseTuple(
            args, "OOOOOOOOOiOOOOOOOOOOOO",
            &obj_own, &obj_other, &obj_third, &obj_is_p,
            &obj_ysc, &obj_ymc, &obj_ytc, &obj_v, &obj_vc, &has_third,
            &d0, &s0, &d1, &s1, &d2, &s2, &d3, &s3, &d4, &s4, &d5, &s5)) {
        return nullptr;
    }
    PyBufGuard g_own, g_other, g_third, g_isp, g_ysc, g_ymc, g_ytc, g_v, g_vc;
    if (!g_own.acquire(obj_own, PyBUF_C_CONTIGUOUS) ||
        !g_other.acquire(obj_other, PyBUF_C_CONTIGUOUS) ||
        !g_isp.acquire(obj_is_p, PyBUF_C_CONTIGUOUS) ||
        !g_ysc.acquire(obj_ysc, PyBUF_C_CONTIGUOUS) ||
        !g_ymc.acquire(obj_ymc, PyBUF_C_CONTIGUOUS) ||
        !g_v.acquire(obj_v, PyBUF_C_CONTIGUOUS) ||
        !g_vc.acquire(obj_vc, PyBUF_C_CONTIGUOUS)) {
        return nullptr;
    }
    if (has_third) {
        if (!g_third.acquire(obj_third, PyBUF_C_CONTIGUOUS) ||
            !g_ytc.acquire(obj_ytc, PyBUF_C_CONTIGUOUS)) {
            return nullptr;
        }
    }
    Int64View own, other, third;
    if (!own.bind(g_own.view, "own") || !other.bind(g_other.view, "other")) {
        return nullptr;
    }
    if (has_third && !third.bind(g_third.view, "third")) {
        return nullptr;
    }
    if (!buf_is_1d_bool_or_u8(g_isp.view) || !buf_is_1d_complex128(g_ysc.view) || !buf_is_1d_complex128(g_ymc.view) ||
        !buf_is_1d_float64(g_v.view) || !buf_is_1d_complex128(g_vc.view) ||
        (has_third && !buf_is_1d_complex128(g_ytc.view))) {
        PyErr_SetString(PyExc_ValueError, "invalid dtype in fill_ac_branch_power_jacobian");
        return nullptr;
    }
    const int64_t m = own.size;
    const int64_t n_bus = std::min(static_cast<int64_t>(g_v.view.len / 8), static_cast<int64_t>(g_vc.view.len / 16));
    if (other.size != m ||
        static_cast<int64_t>(g_isp.view.len) != m ||
        static_cast<int64_t>(g_ysc.view.len / 16) != m ||
        static_cast<int64_t>(g_ymc.view.len / 16) != m ||
        (has_third && (third.size != m || static_cast<int64_t>(g_ytc.view.len / 16) != m))) {
        PyErr_SetString(PyExc_ValueError, "array length mismatch in fill_ac_branch_power_jacobian");
        return nullptr;
    }
    for (int64_t k = 0; k < m; ++k) {
        const int64_t io = own.ptr[k];
        const int64_t it = other.ptr[k];
        if (io < 0 || io >= n_bus || it < 0 || it >= n_bus ||
            (has_third && (third.ptr[k] < 0 || third.ptr[k] >= n_bus))) {
            PyErr_SetString(PyExc_IndexError, "index out of bounds in fill_ac_branch_power_jacobian");
            return nullptr;
        }
    }
    PyBufGuard gd0, gs0, gd1, gs1, gd2, gs2, gd3, gs3, gd4, gs4, gd5, gs5;
    ScatterChannel c0, c1, c2, c3, c4, c5;
    if (!bind_scatter_channel(d0, s0, m, gd0, gs0, c0) ||
        !bind_scatter_channel(d1, s1, m, gd1, gs1, c1) ||
        !bind_scatter_channel(d2, s2, m, gd2, gs2, c2) ||
        !bind_scatter_channel(d3, s3, m, gd3, gs3, c3) ||
        !bind_scatter_channel(d4, s4, m, gd4, gs4, c4) ||
        !bind_scatter_channel(d5, s5, m, gd5, gs5, c5)) {
        return nullptr;
    }

    const uint8_t* is_p = static_cast<const uint8_t*>(g_isp.view.buf);
    const double* ysc = static_cast<const double*>(g_ysc.view.buf);
    const double* ymc = static_cast<const double*>(g_ymc.view.buf);
    const double* ytc = has_third ? static_cast<const double*>(g_ytc.view.buf) : nullptr;
    const double* voltage = static_cast<const double*>(g_v.view.buf);
    const double* vc = static_cast<const double*>(g_vc.view.buf);

    Py_BEGIN_ALLOW_THREADS
    // 轻量内存带宽核单线程执行，零线程唤醒且不干扰 MKL PARDISO 线程池
    for (int64_t k = 0; k < m; ++k) {
        const int64_t io = own.ptr[k];
        const int64_t it = other.ptr[k];
        const double vo_r = vc[2 * io];
        const double vo_i = vc[2 * io + 1];
        const double vt_r = vc[2 * it];
        const double vt_i = vc[2 * it + 1];

        // u_other = v_own * conj(v_other)
        const double uo_r = vo_r * vt_r + vo_i * vt_i;
        const double uo_i = vo_i * vt_r - vo_r * vt_i;
        const double ymc_r = ymc[2 * k];
        const double ymc_i = ymc[2 * k + 1];
        const double oo_r = ymc_r * uo_r - ymc_i * uo_i;
        const double oo_i = ymc_r * uo_i + ymc_i * uo_r;

        double off_r = oo_r;
        double off_i = oo_i;
        double o3_r = 0.0;
        double o3_i = 0.0;
        if (has_third) {
            const int64_t i3 = third.ptr[k];
            const double v3_r = vc[2 * i3];
            const double v3_i = vc[2 * i3 + 1];
            const double u3_r = vo_r * v3_r + vo_i * v3_i;
            const double u3_i = vo_i * v3_r - vo_r * v3_i;
            const double ytc_r = ytc[2 * k];
            const double ytc_i = ytc[2 * k + 1];
            o3_r = ytc_r * u3_r - ytc_i * u3_i;
            o3_i = ytc_r * u3_i + ytc_i * u3_r;
            off_r += o3_r;
            off_i += o3_i;
        }

        const double v_own_mag = voltage[io];
        const double v_other_mag = voltage[it];
        const double inv_vo = std::isnan(v_own_mag) ? v_own_mag : (1.0 / (v_own_mag > 1e-12 ? v_own_mag : 1e-12));
        const double inv_vt = std::isnan(v_other_mag) ? v_other_mag : (1.0 / (v_other_mag > 1e-12 ? v_other_mag : 1e-12));

        const double dvo_r = 2.0 * ysc[2 * k] * v_own_mag + off_r * inv_vo;
        const double dvo_i = 2.0 * ysc[2 * k + 1] * v_own_mag + off_i * inv_vo;
        const double dvt_r = oo_r * inv_vt;
        const double dvt_i = oo_i * inv_vt;

        if (is_p[k]) {
            c0.write(k, -off_i);
            c1.write(k, oo_i);
            c3.write(k, dvo_r);
            c4.write(k, dvt_r);
            if (has_third) {
                const double v3_mag = voltage[third.ptr[k]];
                const double inv_v3 = std::isnan(v3_mag) ? v3_mag : (1.0 / (v3_mag > 1e-12 ? v3_mag : 1e-12));
                c2.write(k, o3_i);
                c5.write(k, o3_r * inv_v3);
            }
        } else {
            c0.write(k, off_r);
            c1.write(k, -oo_r);
            c3.write(k, dvo_i);
            c4.write(k, dvt_i);
            if (has_third) {
                const double v3_mag = voltage[third.ptr[k]];
                const double inv_v3 = std::isnan(v3_mag) ? v3_mag : (1.0 / (v3_mag > 1e-12 ? v3_mag : 1e-12));
                c2.write(k, -o3_r);
                c5.write(k, o3_i * inv_v3);
            }
        }
    }
    Py_END_ALLOW_THREADS

    Py_RETURN_TRUE;
}

// ============================================================================
// 10. OpenMP 并行 AC 节点功率平衡雅可比计算（单遍融合归约 + 固定模式原位直写）
// ============================================================================
static PyObject* py_fill_ac_balance_jacobian(PyObject*, PyObject* args) {
    PyObject *obj_bal_pos = nullptr, *obj_y_bal_ptr = nullptr;
    PyObject *obj_y_nodes = nullptr, *obj_y_pos = nullptr;
    PyObject *obj_y_conj = nullptr, *obj_y_off_idx = nullptr;
    PyObject *obj_y_diag_conj = nullptr;
    PyObject *obj_v = nullptr, *obj_vc = nullptr;
    long long n_off_ll = 0;
    PyObject *do0 = nullptr, *so0 = nullptr, *do1 = nullptr, *so1 = nullptr;
    PyObject *do2 = nullptr, *so2 = nullptr, *do3 = nullptr, *so3 = nullptr;
    PyObject *dw0 = nullptr, *sw0 = nullptr, *dw1 = nullptr, *sw1 = nullptr;
    PyObject *dw2 = nullptr, *sw2 = nullptr, *dw3 = nullptr, *sw3 = nullptr;
    if (!PyArg_ParseTuple(
            args, "OOOOOOOOOLOOOOOOOOOOOOOOOO",
            &obj_bal_pos, &obj_y_bal_ptr, &obj_y_nodes, &obj_y_pos,
            &obj_y_conj, &obj_y_off_idx, &obj_y_diag_conj, &obj_v, &obj_vc, &n_off_ll,
            &do0, &so0, &do1, &so1, &do2, &so2, &do3, &so3,
            &dw0, &sw0, &dw1, &sw1, &dw2, &sw2, &dw3, &sw3)) {
        return nullptr;
    }
    const int64_t n_off = static_cast<int64_t>(n_off_ll);
    PyBufGuard g_bp, g_ptr, g_yn, g_yp, g_yc, g_oidx, g_ydc, g_v, g_vc;
    if (!g_bp.acquire(obj_bal_pos, PyBUF_C_CONTIGUOUS) ||
        !g_ptr.acquire(obj_y_bal_ptr, PyBUF_C_CONTIGUOUS) ||
        !g_yn.acquire(obj_y_nodes, PyBUF_C_CONTIGUOUS) ||
        !g_yp.acquire(obj_y_pos, PyBUF_C_CONTIGUOUS) ||
        !g_yc.acquire(obj_y_conj, PyBUF_C_CONTIGUOUS) ||
        !g_oidx.acquire(obj_y_off_idx, PyBUF_C_CONTIGUOUS) ||
        !g_ydc.acquire(obj_y_diag_conj, PyBUF_C_CONTIGUOUS) ||
        !g_v.acquire(obj_v, PyBUF_C_CONTIGUOUS) ||
        !g_vc.acquire(obj_vc, PyBUF_C_CONTIGUOUS)) {
        return nullptr;
    }
    Int64View bal_pos, y_bal_ptr, y_nodes, y_pos;
    Int32View y_off_idx;
    if (!bal_pos.bind(g_bp.view, "balance_pos") ||
        !y_bal_ptr.bind(g_ptr.view, "y_bal_ptr") ||
        !y_nodes.bind(g_yn.view, "y_nodes") ||
        !y_pos.bind(g_yp.view, "y_pos") ||
        !y_off_idx.bind(g_oidx.view, "y_off_idx")) {
        return nullptr;
    }
    if (!buf_is_1d_complex128(g_yc.view) || !buf_is_1d_complex128(g_ydc.view) ||
        !buf_is_1d_float64(g_v.view) || !buf_is_1d_complex128(g_vc.view)) {
        PyErr_SetString(PyExc_ValueError, "invalid dtype in fill_ac_balance_jacobian");
        return nullptr;
    }
    const int64_t n_bal = bal_pos.size;
    const int64_t n_bus = std::min(
        std::min(static_cast<int64_t>(g_v.view.len / 8), static_cast<int64_t>(g_vc.view.len / 16)),
        static_cast<int64_t>(g_ydc.view.len / 16)
    );
    const int64_t n_entries = y_nodes.size;
    if (n_off < 0 || y_bal_ptr.size < n_bal + 1 ||
        y_pos.size != n_entries || y_off_idx.size != n_entries ||
        static_cast<int64_t>(g_yc.view.len / 16) != n_entries) {
        PyErr_SetString(PyExc_ValueError, "array length mismatch in fill_ac_balance_jacobian");
        return nullptr;
    }
    for (int64_t b = 0; b < n_bal; ++b) {
        const int64_t bp = bal_pos.ptr[b];
        const int64_t s = y_bal_ptr.ptr[b];
        const int64_t e = y_bal_ptr.ptr[b + 1];
        if (bp < 0 || bp >= n_bus || s < 0 || e < s || e > n_entries) {
            PyErr_SetString(PyExc_IndexError, "balance pointer or bus index out of bounds");
            return nullptr;
        }
        for (int64_t k = s; k < e; ++k) {
            const int64_t p = y_pos.ptr[k];
            const int64_t nd = y_nodes.ptr[k];
            const int32_t o = y_off_idx.ptr[k];
            if (p < 0 || p >= n_bus || nd < 0 || nd >= n_bus || o >= n_off) {
                PyErr_SetString(PyExc_IndexError, "admittance entry index out of bounds");
                return nullptr;
            }
        }
    }
    PyBufGuard gdo0, gso0, gdo1, gso1, gdo2, gso2, gdo3, gso3;
    PyBufGuard gdw0, gsw0, gdw1, gsw1, gdw2, gsw2, gdw3, gsw3;
    ScatterChannel co0, co1, co2, co3, cw0, cw1, cw2, cw3;
    if (!bind_scatter_channel(do0, so0, n_off, gdo0, gso0, co0) ||
        !bind_scatter_channel(do1, so1, n_off, gdo1, gso1, co1) ||
        !bind_scatter_channel(do2, so2, n_off, gdo2, gso2, co2) ||
        !bind_scatter_channel(do3, so3, n_off, gdo3, gso3, co3) ||
        !bind_scatter_channel(dw0, sw0, n_bal, gdw0, gsw0, cw0) ||
        !bind_scatter_channel(dw1, sw1, n_bal, gdw1, gsw1, cw1) ||
        !bind_scatter_channel(dw2, sw2, n_bal, gdw2, gsw2, cw2) ||
        !bind_scatter_channel(dw3, sw3, n_bal, gdw3, gsw3, cw3)) {
        return nullptr;
    }

    const double* y_conj = static_cast<const double*>(g_yc.view.buf);
    const double* y_diag_conj = static_cast<const double*>(g_ydc.view.buf);
    const double* voltage = static_cast<const double*>(g_v.view.buf);
    const double* vc = static_cast<const double*>(g_vc.view.buf);

    Py_BEGIN_ALLOW_THREADS
    // 单遍紧凑循环零临时数组，避免 vcomp140 线程池与 MKL libiomp5md 自旋争抢核
    for (int64_t b = 0; b < n_bal; ++b) {
        const int64_t s = y_bal_ptr.ptr[b];
        const int64_t e = y_bal_ptr.ptr[b + 1];
        double off_sum_r = 0.0;
        double off_sum_i = 0.0;
        double sum_all_r = 0.0;
        double sum_all_i = 0.0;

        for (int64_t k = s; k < e; ++k) {
            const int64_t p = y_pos.ptr[k];
            const int64_t nd = y_nodes.ptr[k];
            const double vp_mag = voltage[p];
            const double inv_vp = std::isnan(vp_mag) ? vp_mag : (1.0 / (vp_mag > 1e-12 ? vp_mag : 1e-12));
            const double vu_r = vc[2 * p] * inv_vp;
            const double vu_i = vc[2 * p + 1] * inv_vp;
            const double vn_r = vc[2 * nd];
            const double vn_i = vc[2 * nd + 1];

            // u = v_unit[p] * conj(V[nd])
            const double u_r = vu_r * vn_r + vu_i * vn_i;
            const double u_i = vu_i * vn_r - vu_r * vn_i;
            const double yc_r = y_conj[2 * k];
            const double yc_i = y_conj[2 * k + 1];
            const double yv_r = yc_r * u_r - yc_i * u_i;
            const double yv_i = yc_r * u_i + yc_i * u_r;

            sum_all_r += yv_r;
            sum_all_i += yv_i;

            const int32_t o = y_off_idx.ptr[k];
            if (o >= 0) {
                const double term_r = yv_r * vp_mag;
                const double term_i = yv_i * vp_mag;
                off_sum_r += term_r;
                off_sum_i += term_i;

                const double vn_mag = voltage[nd];
                const double inv_vn = std::isnan(vn_mag) ? vn_mag : (1.0 / (vn_mag > 1e-12 ? vn_mag : 1e-12));
                // theta_values = -1j * term = (term_i, -term_r)
                co0.write(o, term_i);
                co1.write(o, -term_r);
                co2.write(o, term_r * inv_vn);
                co3.write(o, term_i * inv_vn);
            }
        }

        const int64_t bp = bal_pos.ptr[b];
        const double vbp = voltage[bp];
        // own_theta = 1j * off_sum = (-off_sum_i, off_sum_r)
        cw0.write(b, -off_sum_i);
        cw1.write(b, off_sum_r);
        cw2.write(b, y_diag_conj[2 * bp] * vbp + sum_all_r);
        cw3.write(b, y_diag_conj[2 * bp + 1] * vbp + sum_all_i);
    }
    Py_END_ALLOW_THREADS

    Py_RETURN_TRUE;
}

// ============================================================================
// 11. C++17 单遍高速解析 <Measurement> 标准无引号字节块
// ============================================================================
static inline bool parse_int64_sv(std::string_view sv, int64_t& out) noexcept {
    if (sv.empty()) return false;
    const char* p = sv.data();
    const char* e = p + sv.size();
    if (*p == '+') {
        ++p;
        if (p == e || *p == '+' || *p == '-') return false;
    }
    auto res = std::from_chars(p, e, out);
    return res.ec == std::errc{} && res.ptr == e;
}

static inline bool parse_double_sv(std::string_view sv, double& out) noexcept {
    if (sv.empty()) return false;
    const char* p = sv.data();
    const char* e = p + sv.size();
    if (*p == '+') {
        ++p;
        if (p == e || *p == '+' || *p == '-') return false;
    }
#if defined(_MSC_VER) || (defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L)
    auto res = std::from_chars(p, e, out);
    return res.ec == std::errc{} && res.ptr == e;
#else
    if (static_cast<unsigned char>(*p) <= ' ') return false;
    const size_t n = static_cast<size_t>(e - p);
    if (n >= 2 && p[0] == '0' && (p[1] == 'x' || p[1] == 'X')) return false;
    if (n >= 3 && (p[0] == '-' || p[0] == '+') && p[1] == '0' && (p[2] == 'x' || p[2] == 'X')) return false;
    char buf[128];
    if (n >= sizeof(buf)) return false;
    std::memcpy(buf, p, n);
    buf[n] = '\0';
    errno = 0;
    char* endp = nullptr;
#if !defined(_WIN32)
    // POSIX 环境下显式使用 C locale，避免进程 LC_NUMERIC 将小数点改为逗号导致解析失败
    static locale_t c_loc = newlocale(LC_NUMERIC_MASK, "C", static_cast<locale_t>(0));
    if (c_loc != static_cast<locale_t>(0)) {
        out = strtod_l(buf, &endp, c_loc);
    } else {
        out = std::strtod(buf, &endp);
    }
#else
    out = std::strtod(buf, &endp);
#endif
    return errno != ERANGE && endp == buf + n;
#endif
}

static bool extract_bytes_code_map(PyObject* dict_obj, std::unordered_map<std::string, int16_t>& out_map) {
    if (!PyDict_Check(dict_obj)) {
        PyErr_SetString(PyExc_TypeError, "code map must be a dict");
        return false;
    }
    PyObject *key = nullptr, *val = nullptr;
    Py_ssize_t pos = 0;
    while (PyDict_Next(dict_obj, &pos, &key, &val)) {
        if (!PyBytes_Check(key)) {
            PyErr_SetString(PyExc_TypeError, "code map keys must be bytes");
            return false;
        }
        char* kbuf = nullptr;
        Py_ssize_t klen = 0;
        if (PyBytes_AsStringAndSize(key, &kbuf, &klen) != 0) {
            return false;
        }
        long v = PyLong_AsLong(val);
        if (v == -1 && PyErr_Occurred()) {
            return false;
        }
        if (v < INT16_MIN || v > INT16_MAX) {
            PyErr_SetString(PyExc_OverflowError, "code map value out of int16 range");
            return false;
        }
        out_map.emplace(std::string(kbuf, static_cast<size_t>(klen)), static_cast<int16_t>(v));
    }
    return true;
}

static PyObject* py_parse_meas_bulk_bytes(PyObject*, PyObject* args) {
    PyObject *obj_data = nullptr;
    int ncols = 0, idx_pos = 0, dt_pos = 0, dn_pos = 0, mt_pos = 0;
    int w_pos = 0, valid_pos = 0, val_pos = 0, st_pos = -1;
    int status_normal = 0, status_invalid = 1, status_removed = 2;
    PyObject *obj_dt_map = nullptr, *obj_mt_map = nullptr, *obj_st_map = nullptr;
    PyObject *obj_idx = nullptr, *obj_w = nullptr, *obj_val = nullptr;
    PyObject *obj_valid = nullptr, *obj_st = nullptr;
    PyObject *obj_dt = nullptr, *obj_mt = nullptr, *obj_dn_id = nullptr;
    if (!PyArg_ParseTuple(
            args, "OiiiiiiiiiiiiOOOOOOOOOOO",
            &obj_data,
            &ncols, &idx_pos, &dt_pos, &dn_pos, &mt_pos,
            &w_pos, &valid_pos, &val_pos, &st_pos,
            &status_normal, &status_invalid, &status_removed,
            &obj_dt_map, &obj_mt_map, &obj_st_map,
            &obj_idx, &obj_w, &obj_val, &obj_valid, &obj_st,
            &obj_dt, &obj_mt, &obj_dn_id)) {
        return nullptr;
    }

    std::unordered_map<std::string, int16_t> dt_map, mt_map, st_map;
    try {
        if (!extract_bytes_code_map(obj_dt_map, dt_map) ||
            !extract_bytes_code_map(obj_mt_map, mt_map) ||
            !extract_bytes_code_map(obj_st_map, st_map)) {
            return nullptr;
        }
    } catch (const std::bad_alloc&) {
        PyErr_NoMemory();
        return nullptr;
    }

    PyBufGuard g_data, g_idx, g_w, g_val, g_valid, g_st, g_dt, g_mt, g_dnid;
    if (!g_data.acquire(obj_data, PyBUF_C_CONTIGUOUS) ||
        !g_idx.acquire(obj_idx, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) ||
        !g_w.acquire(obj_w, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) ||
        !g_val.acquire(obj_val, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) ||
        !g_valid.acquire(obj_valid, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) ||
        !g_st.acquire(obj_st, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) ||
        !g_dt.acquire(obj_dt, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) ||
        !g_mt.acquire(obj_mt, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) ||
        !g_dnid.acquire(obj_dn_id, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS)) {
        return nullptr;
    }
    if (g_data.view.ndim != 1 || g_data.view.itemsize != 1) {
        PyErr_SetString(PyExc_ValueError, "data buffer must be 1D bytes in parse_meas_bulk_bytes");
        return nullptr;
    }
    if (!buf_is_1d_int64(g_idx.view) || !buf_is_1d_float64(g_w.view) || !buf_is_1d_float64(g_val.view) ||
        !buf_is_1d_bool_or_u8(g_valid.view) || !buf_is_1d_int16(g_st.view) ||
        !buf_is_1d_int16(g_dt.view) || !buf_is_1d_int16(g_mt.view) || !buf_is_1d_int32(g_dnid.view)) {
        PyErr_SetString(PyExc_ValueError, "invalid output dtypes in parse_meas_bulk_bytes");
        return nullptr;
    }
    if (ncols < 1 || idx_pos < 0 || idx_pos >= ncols || dt_pos < 0 || dt_pos >= ncols ||
        dn_pos < 0 || dn_pos >= ncols || mt_pos < 0 || mt_pos >= ncols ||
        w_pos < 0 || w_pos >= ncols || valid_pos < 0 || valid_pos >= ncols ||
        val_pos < 0 || val_pos >= ncols || st_pos >= ncols) {
        PyErr_SetString(PyExc_ValueError, "invalid column positions in parse_meas_bulk_bytes");
        return nullptr;
    }
    if (status_normal < INT16_MIN || status_normal > INT16_MAX ||
        status_invalid < INT16_MIN || status_invalid > INT16_MAX ||
        status_removed < INT16_MIN || status_removed > INT16_MAX) {
        PyErr_SetString(PyExc_OverflowError, "status code out of int16 range in parse_meas_bulk_bytes");
        return nullptr;
    }

    const int64_t n_rows = static_cast<int64_t>(g_idx.view.len / 8);
    if (static_cast<int64_t>(g_w.view.len / 8) < n_rows ||
        static_cast<int64_t>(g_val.view.len / 8) < n_rows ||
        static_cast<int64_t>(g_valid.view.len) < n_rows ||
        static_cast<int64_t>(g_st.view.len / 2) < n_rows ||
        static_cast<int64_t>(g_dt.view.len / 2) < n_rows ||
        static_cast<int64_t>(g_mt.view.len / 2) < n_rows ||
        static_cast<int64_t>(g_dnid.view.len / 4) < n_rows) {
        PyErr_SetString(PyExc_ValueError, "output buffer length mismatch in parse_meas_bulk_bytes");
        return nullptr;
    }
    const char* raw = static_cast<const char*>(g_data.view.buf);
    const size_t raw_len = static_cast<size_t>(g_data.view.len);
    int64_t* idx_out = static_cast<int64_t*>(g_idx.view.buf);
    double* w_out = static_cast<double*>(g_w.view.buf);
    double* val_out = static_cast<double*>(g_val.view.buf);
    uint8_t* valid_out = static_cast<uint8_t*>(g_valid.view.buf);
    int16_t* st_out = static_cast<int16_t*>(g_st.view.buf);
    int16_t* dt_out = static_cast<int16_t*>(g_dt.view.buf);
    int16_t* mt_out = static_cast<int16_t*>(g_mt.view.buf);
    int32_t* dnid_out = static_cast<int32_t*>(g_dnid.view.buf);

    std::string unique_names_joined;
    int64_t parsed_rows = 0;
    bool ok = true;
    bool alloc_failed = false;

    Py_BEGIN_ALLOW_THREADS
    try {
    // 用 string_view 映射加速（底层 key 存储在 dt_map / mt_map / st_map 与 raw 中生命周期全程有效）
    // 同时构建 device_type 的 ASCII 小写键表与 meas_type / status 的 ASCII 大写键表，确保大小写兼容与 Python 路径 100% 一致
    std::unordered_map<std::string_view, int16_t> dt_sv, mt_sv, st_sv;
    std::unordered_map<std::string, int16_t> dt_lower_map, mt_upper_map, st_upper_map;
    dt_sv.reserve(dt_map.size() * 2 + 8);
    dt_lower_map.reserve(dt_map.size() * 2 + 8);
    mt_sv.reserve(mt_map.size() * 2 + 8);
    mt_upper_map.reserve(mt_map.size() * 2 + 8);
    st_sv.reserve(st_map.size() * 2 + 8);
    st_upper_map.reserve(st_map.size() * 2 + 8);
    for (const auto& kv : dt_map) {
        dt_sv.emplace(kv.first, kv.second);
        std::string low_k;
        low_k.resize(kv.first.size());
        for (size_t i = 0; i < kv.first.size(); ++i) {
            unsigned char ch = static_cast<unsigned char>(kv.first[i]);
            low_k[i] = static_cast<char>((ch >= 'A' && ch <= 'Z') ? (ch + 32) : ch);
        }
        dt_lower_map.emplace(std::move(low_k), kv.second);
    }
    std::unordered_map<std::string_view, int16_t> dt_lower_sv, mt_upper_sv, st_upper_sv;
    dt_lower_sv.reserve(dt_lower_map.size() * 2 + 8);
    for (const auto& kv : dt_lower_map) dt_lower_sv.emplace(kv.first, kv.second);
    for (const auto& kv : mt_map) {
        mt_sv.emplace(kv.first, kv.second);
        std::string up_k;
        up_k.resize(kv.first.size());
        for (size_t i = 0; i < kv.first.size(); ++i) {
            unsigned char ch = static_cast<unsigned char>(kv.first[i]);
            up_k[i] = static_cast<char>((ch >= 'a' && ch <= 'z') ? (ch - 32) : ch);
        }
        mt_upper_map.emplace(std::move(up_k), kv.second);
    }
    mt_upper_sv.reserve(mt_upper_map.size() * 2 + 8);
    for (const auto& kv : mt_upper_map) mt_upper_sv.emplace(kv.first, kv.second);
    for (const auto& kv : st_map) {
        st_sv.emplace(kv.first, kv.second);
        std::string up_k;
        up_k.resize(kv.first.size());
        for (size_t i = 0; i < kv.first.size(); ++i) {
            unsigned char ch = static_cast<unsigned char>(kv.first[i]);
            up_k[i] = static_cast<char>((ch >= 'a' && ch <= 'z') ? (ch - 32) : ch);
        }
        st_upper_map.emplace(std::move(up_k), kv.second);
    }
    st_upper_sv.reserve(st_upper_map.size() * 2 + 8);
    for (const auto& kv : st_upper_map) st_upper_sv.emplace(kv.first, kv.second);

    // 扁平开放寻址字符串去重表（FNV-1a 64-bit + 线性探测），消除 std::unordered_map 10 万次链表节点堆分配
    struct FlatSvSlot {
        uint64_t hash = 0;
        const char* ptr = nullptr;
        uint32_t len = 0;
        int32_t id = -1;
    };
    size_t ht_cap = 1024;
    const size_t min_cap = static_cast<size_t>(n_rows) + 256;
    while (ht_cap < min_cap) {
        ht_cap <<= 1;
    }
    std::vector<FlatSvSlot> ht(ht_cap);
    size_t ht_mask = ht_cap - 1;
    int32_t unique_count = 0;
    auto fnv1a_sv = [](std::string_view sv) noexcept -> uint64_t {
        uint64_t h = 14695981039346656037ULL;
        const unsigned char* p = reinterpret_cast<const unsigned char*>(sv.data());
        for (size_t i = 0; i < sv.size(); ++i) {
            h ^= static_cast<uint64_t>(p[i]);
            h *= 1099511628211ULL;
        }
        return h ? h : 1ULL;
    };
    auto ht_rehash = [&]() {
        const size_t new_cap = ht_cap << 1;
        const size_t new_mask = new_cap - 1;
        std::vector<FlatSvSlot> nh(new_cap);
        for (const auto& s : ht) {
            if (s.id >= 0) {
                size_t idx = static_cast<size_t>(s.hash) & new_mask;
                while (nh[idx].id >= 0) {
                    idx = (idx + 1) & new_mask;
                }
                nh[idx] = s;
            }
        }
        ht.swap(nh);
        ht_cap = new_cap;
        ht_mask = new_mask;
    };
    unique_names_joined.reserve(raw_len / 4 + 64);

    std::vector<std::string_view> row_toks;
    row_toks.reserve(static_cast<size_t>(ncols + 2));

    std::string_view last_dt_tok, last_mt_tok, last_st_tok, last_dn_tok;
    int16_t last_dt_code = 0, last_mt_code = 0, last_st_code = 0;
    int32_t last_dn_id = -1;
    bool has_last_dt = false, has_last_mt = false, has_last_st = false, has_last_dn = false;
    std::string upper_tmp;
    upper_tmp.reserve(32);
    std::string lower_tmp;
    lower_tmp.reserve(32);

    size_t pos = 0;
    while (pos < raw_len) {
        size_t line_end = pos;
        while (line_end < raw_len && raw[line_end] != '\n') {
            ++line_end;
        }
        size_t cur = pos;
        pos = (line_end < raw_len) ? (line_end + 1) : raw_len;

        // 切分当前行 token（仅按标准 ASCII 空白符：空格与 \t..\r，避免将控制字节静默吞为分隔符）
        auto is_ascii_ws = [](unsigned char c) noexcept -> bool {
            return c == ' ' || (c >= '\t' && c <= '\r');
        };
        row_toks.clear();
        while (cur < line_end) {
            while (cur < line_end && is_ascii_ws(static_cast<unsigned char>(raw[cur]))) {
                ++cur;
            }
            if (cur >= line_end) break;
            const size_t t0 = cur;
            while (cur < line_end && !is_ascii_ws(static_cast<unsigned char>(raw[cur]))) {
                ++cur;
            }
            row_toks.emplace_back(raw + t0, cur - t0);
        }
        if (static_cast<int>(row_toks.size()) != ncols ||
            row_toks[0].size() != 1 || row_toks[0][0] != '#' ||
            parsed_rows >= n_rows) {
            ok = false;
            break;
        }

        int64_t idx_v = 0;
        double w_v = 0.0, val_v = 0.0;
        if (!parse_int64_sv(row_toks[static_cast<size_t>(idx_pos)], idx_v) ||
            !parse_double_sv(row_toks[static_cast<size_t>(w_pos)], w_v) ||
            !parse_double_sv(row_toks[static_cast<size_t>(val_pos)], val_v)) {
            ok = false;
            break;
        }
        idx_out[parsed_rows] = idx_v;
        w_out[parsed_rows] = w_v;
        val_out[parsed_rows] = val_v;

        const std::string_view valid_tok = row_toks[static_cast<size_t>(valid_pos)];
        uint8_t is_valid = 0;
        if (
            (valid_tok.size() == 1 && valid_tok[0] == '1')
            || valid_tok == "1.0"
            || valid_tok == "true"
            || valid_tok == "True"
            || valid_tok == "TRUE"
        ) {
            is_valid = 1;
        } else if (
            (valid_tok.size() == 1 && valid_tok[0] == '0')
            || valid_tok == "0.0"
            || valid_tok == "false"
            || valid_tok == "False"
            || valid_tok == "FALSE"
        ) {
            is_valid = 0;
        } else {
            // 非常规 valid 标记回退 Python 解析器，严禁静默清空整表
            ok = false;
            break;
        }

        if (st_pos >= 0) {
            const std::string_view st_tok = row_toks[static_cast<size_t>(st_pos)];
            int16_t sc = 0;
            if (has_last_st && st_tok == last_st_tok) {
                sc = last_st_code;
            } else {
                auto it = st_sv.find(st_tok);
                if (it == st_sv.end()) {
                    upper_tmp.resize(st_tok.size());
                    for (size_t i = 0; i < st_tok.size(); ++i) {
                        unsigned char ch = static_cast<unsigned char>(st_tok[i]);
                        upper_tmp[i] = static_cast<char>((ch >= 'a' && ch <= 'z') ? (ch - 32) : ch);
                    }
                    it = st_upper_sv.find(upper_tmp);
                    if (it == st_upper_sv.end()) {
                        ok = false;
                        break;
                    }
                }
                sc = it->second;
                last_st_tok = st_tok;
                last_st_code = sc;
                has_last_st = true;
            }
            if (!is_valid && sc == status_normal) {
                sc = static_cast<int16_t>(status_invalid);
            }
            st_out[parsed_rows] = sc;
            if (sc != status_normal) {
                is_valid = 0;
            }
        } else {
            st_out[parsed_rows] = is_valid ? static_cast<int16_t>(status_normal) : static_cast<int16_t>(status_invalid);
        }
        valid_out[parsed_rows] = is_valid;

        const std::string_view dt_tok = row_toks[static_cast<size_t>(dt_pos)];
        if (has_last_dt && dt_tok == last_dt_tok) {
            dt_out[parsed_rows] = last_dt_code;
        } else {
            auto it = dt_sv.find(dt_tok);
            int16_t code = 0;
            if (it != dt_sv.end()) {
                code = it->second;
            } else {
                lower_tmp.resize(dt_tok.size());
                for (size_t i = 0; i < dt_tok.size(); ++i) {
                    unsigned char ch = static_cast<unsigned char>(dt_tok[i]);
                    lower_tmp[i] = static_cast<char>((ch >= 'A' && ch <= 'Z') ? (ch + 32) : ch);
                }
                auto it2 = dt_lower_sv.find(lower_tmp);
                code = (it2 != dt_lower_sv.end()) ? it2->second : 0;
            }
            dt_out[parsed_rows] = code;
            last_dt_tok = dt_tok;
            last_dt_code = code;
            has_last_dt = true;
        }

        const std::string_view mt_tok = row_toks[static_cast<size_t>(mt_pos)];
        if (has_last_mt && mt_tok == last_mt_tok) {
            mt_out[parsed_rows] = last_mt_code;
        } else {
            auto it = mt_sv.find(mt_tok);
            int16_t code = 0;
            if (it != mt_sv.end()) {
                code = it->second;
            } else {
                upper_tmp.resize(mt_tok.size());
                for (size_t i = 0; i < mt_tok.size(); ++i) {
                    unsigned char ch = static_cast<unsigned char>(mt_tok[i]);
                    upper_tmp[i] = static_cast<char>((ch >= 'a' && ch <= 'z') ? (ch - 32) : ch);
                }
                auto it2 = mt_upper_sv.find(upper_tmp);
                code = (it2 != mt_upper_sv.end()) ? it2->second : 0;
            }
            mt_out[parsed_rows] = code;
            last_mt_tok = mt_tok;
            last_mt_code = code;
            has_last_mt = true;
        }

        const std::string_view dn_tok = row_toks[static_cast<size_t>(dn_pos)];
        if (has_last_dn && dn_tok == last_dn_tok) {
            dnid_out[parsed_rows] = last_dn_id;
        } else {
            if (static_cast<size_t>(unique_count) * 10 >= ht_cap * 7) {
                ht_rehash();
            }
            const uint64_t h = fnv1a_sv(dn_tok);
            size_t slot_idx = static_cast<size_t>(h) & ht_mask;
            int32_t found_id = -1;
            const uint32_t dlen = static_cast<uint32_t>(dn_tok.size());
            while (true) {
                auto& sl = ht[slot_idx];
                if (sl.id < 0) {
                    found_id = unique_count++;
                    sl.hash = h;
                    sl.ptr = dn_tok.data();
                    sl.len = dlen;
                    sl.id = found_id;
                    if (!unique_names_joined.empty()) {
                        unique_names_joined.push_back('\n');
                    }
                    unique_names_joined.append(dn_tok.data(), dn_tok.size());
                    break;
                }
                if (sl.hash == h && sl.len == dlen && std::memcmp(sl.ptr, dn_tok.data(), dlen) == 0) {
                    found_id = sl.id;
                    break;
                }
                slot_idx = (slot_idx + 1) & ht_mask;
            }
            dnid_out[parsed_rows] = found_id;
            last_dn_tok = dn_tok;
            last_dn_id = found_id;
            has_last_dn = true;
        }

        ++parsed_rows;
    }
    if (ok && parsed_rows != n_rows) {
        ok = false;
    }
    } catch (const std::bad_alloc&) {
        alloc_failed = true;
    }
    Py_END_ALLOW_THREADS

    if (alloc_failed) {
        PyErr_NoMemory();
        return nullptr;
    }
    if (!ok) {
        Py_RETURN_NONE;
    }
    return PyBytes_FromStringAndSize(unique_names_joined.data(), static_cast<Py_ssize_t>(unique_names_joined.size()));
}

// ============================================================================
// 12. C++17 直流支路功率/电流单遍求值核 (mode: 0=P_FROM, 1=P_TO, 2=I_FROM, 3=I_TO)
// ============================================================================
static PyObject* py_eval_dc_branch_power_values(PyObject*, PyObject* args) {
    PyObject *obj_values = nullptr, *obj_rows = nullptr;
    PyObject *obj_bi = nullptr, *obj_bj = nullptr, *obj_inv_r = nullptr, *obj_v = nullptr;
    int mode = 0;
    if (!PyArg_ParseTuple(args, "OOOOOOi", &obj_values, &obj_rows, &obj_bi, &obj_bj, &obj_inv_r, &obj_v, &mode)) {
        return nullptr;
    }
    if (mode < 0 || mode > 3) {
        PyErr_SetString(PyExc_ValueError, "mode must be in [0, 3]");
        return nullptr;
    }
    PyBufGuard g_val, g_rows, g_bi, g_bj, g_invr, g_v;
    if (!g_val.acquire(obj_values, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) ||
        !g_rows.acquire(obj_rows, PyBUF_C_CONTIGUOUS) ||
        !g_bi.acquire(obj_bi, PyBUF_C_CONTIGUOUS) ||
        !g_bj.acquire(obj_bj, PyBUF_C_CONTIGUOUS) ||
        !g_invr.acquire(obj_inv_r, PyBUF_C_CONTIGUOUS) ||
        !g_v.acquire(obj_v, PyBUF_C_CONTIGUOUS)) {
        return nullptr;
    }
    Int64View rows, bi, bj;
    if (!rows.bind(g_rows.view, "rows") || !bi.bind(g_bi.view, "bi") || !bj.bind(g_bj.view, "bj")) {
        return nullptr;
    }
    if (!buf_is_1d_float64(g_val.view) || !buf_is_1d_float64(g_invr.view) || !buf_is_1d_float64(g_v.view)) {
        PyErr_SetString(PyExc_ValueError, "invalid float64 dtype in eval_dc_branch_power_values");
        return nullptr;
    }
    const int64_t m = rows.size;
    const int64_t val_len = static_cast<int64_t>(g_val.view.len / 8);
    const int64_t invr_len = static_cast<int64_t>(g_invr.view.len / 8);
    const int64_t v_len = static_cast<int64_t>(g_v.view.len / 8);
    if (bi.size != m || bj.size != m || invr_len != m) {
        PyErr_SetString(PyExc_ValueError, "mismatched array lengths in eval_dc_branch_power_values");
        return nullptr;
    }
    double* values = static_cast<double*>(g_val.view.buf);
    const double* inv_r = static_cast<const double*>(g_invr.view.buf);
    const double* v = static_cast<const double*>(g_v.view.buf);
    bool bounds_ok = true;
    bool rows_strictly_inc = true;
    Py_BEGIN_ALLOW_THREADS
    for (int64_t k = 0; k < m; ++k) {
        const int64_t rk = rows.ptr[k];
        const int64_t ik = bi.ptr[k];
        const int64_t jk = bj.ptr[k];
        if (rk < 0 || rk >= val_len || ik < 0 || ik >= v_len || jk < 0 || jk >= v_len) {
            bounds_ok = false;
            break;
        }
        if (k > 0 && rk <= rows.ptr[k - 1]) {
            rows_strictly_inc = false;
        }
    }
    if (bounds_ok) {
#ifdef _OPENMP
        const int n_threads = (m >= 65536 && rows_strictly_inc) ? resolve_openmp_threads() : 1;
#pragma omp parallel for num_threads(n_threads) schedule(static) if(m >= 65536 && rows_strictly_inc)
#endif
        for (int64_t k = 0; k < m; ++k) {
            const double vi = v[bi.ptr[k]];
            const double vj = v[bj.ptr[k]];
            const double cur = (vi - vj) * inv_r[k];
            double res = 0.0;
            if (mode == 0) {
                res = vi * cur;
            } else if (mode == 1) {
                res = -vj * cur;
            } else if (mode == 2) {
                res = cur;
            } else {
                res = -cur;
            }
            values[rows.ptr[k]] = res;
        }
    }
    Py_END_ALLOW_THREADS
    if (!bounds_ok) {
        PyErr_SetString(PyExc_IndexError, "index out of bounds in eval_dc_branch_power_values");
        return nullptr;
    }
    Py_RETURN_TRUE;
}

// ============================================================================
// 13. C++17 流体混合本构单遍求值核: (x_i - x_j - q*sqrt(q^2+q_s^2)/c^2) * s_e
// ============================================================================
static PyObject* py_eval_fluid_pipe_law(PyObject*, PyObject* args) {
    PyObject *obj_x = nullptr, *obj_ei = nullptr, *obj_ej = nullptr;
    PyObject *obj_c = nullptr, *obj_pidx = nullptr, *obj_se = nullptr, *obj_out = nullptr;
    long long base_pf_ll = 0;
    double q_s = 0.0;
    if (!PyArg_ParseTuple(
            args, "OOOOOOOLd",
            &obj_x, &obj_ei, &obj_ej, &obj_c, &obj_pidx, &obj_se, &obj_out, &base_pf_ll, &q_s)) {
        return nullptr;
    }
    const int64_t base_pf = static_cast<int64_t>(base_pf_ll);
    if (base_pf < 0 || !std::isfinite(q_s)) {
        PyErr_SetString(PyExc_ValueError, "invalid base_pf or q_s in eval_fluid_pipe_law");
        return nullptr;
    }
    PyBufGuard g_x, g_ei, g_ej, g_c, g_pidx, g_se, g_out;
    if (!g_x.acquire(obj_x, PyBUF_C_CONTIGUOUS) ||
        !g_ei.acquire(obj_ei, PyBUF_C_CONTIGUOUS) ||
        !g_ej.acquire(obj_ej, PyBUF_C_CONTIGUOUS) ||
        !g_c.acquire(obj_c, PyBUF_C_CONTIGUOUS) ||
        !g_pidx.acquire(obj_pidx, PyBUF_C_CONTIGUOUS) ||
        !g_se.acquire(obj_se, PyBUF_C_CONTIGUOUS) ||
        !g_out.acquire(obj_out, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS)) {
        return nullptr;
    }
    Int64View ei, ej, pidx;
    if (!ei.bind(g_ei.view, "ei") || !ej.bind(g_ej.view, "ej") || !pidx.bind(g_pidx.view, "pidx")) {
        return nullptr;
    }
    if (!buf_is_1d_float64(g_x.view) || !buf_is_1d_float64(g_c.view) || !buf_is_1d_float64(g_se.view) || !buf_is_1d_float64(g_out.view)) {
        PyErr_SetString(PyExc_ValueError, "invalid float64 dtype in eval_fluid_pipe_law");
        return nullptr;
    }
    const int64_t m = pidx.size;
    const int64_t x_len = static_cast<int64_t>(g_x.view.len / 8);
    const int64_t c_len = static_cast<int64_t>(g_c.view.len / 8);
    const int64_t se_len = static_cast<int64_t>(g_se.view.len / 8);
    const int64_t out_len = static_cast<int64_t>(g_out.view.len / 8);
    if (ei.size != m || ej.size != m || c_len != m || se_len != m || out_len != m) {
        PyErr_SetString(PyExc_ValueError, "mismatched array lengths in eval_fluid_pipe_law");
        return nullptr;
    }
    const double* x = static_cast<const double*>(g_x.view.buf);
    const double* c_arr = static_cast<const double*>(g_c.view.buf);
    const double* se = static_cast<const double*>(g_se.view.buf);
    double* out = static_cast<double*>(g_out.view.buf);
    bool bounds_ok = (base_pf <= x_len);
    Py_BEGIN_ALLOW_THREADS
    if (bounds_ok) {
        const int64_t max_pk = x_len - base_pf;
        for (int64_t k = 0; k < m; ++k) {
            const int64_t ik = ei.ptr[k];
            const int64_t jk = ej.ptr[k];
            const int64_t pk = pidx.ptr[k];
            if (ik < 0 || ik >= x_len || jk < 0 || jk >= x_len || pk < 0 || pk >= max_pk) {
                bounds_ok = false;
                break;
            }
        }
    }
    if (bounds_ok) {
#ifdef _OPENMP
        const int n_threads = (m >= 65536) ? resolve_openmp_threads() : 1;
#pragma omp parallel for num_threads(n_threads) schedule(static) if(m >= 65536)
#endif
        for (int64_t k = 0; k < m; ++k) {
            const double d = x[ei.ptr[k]] - x[ej.ptr[k]];
            const double q = x[base_pf + pidx.ptr[k]];
            const double c_raw = c_arr[k];
            const double c = std::isnan(c_raw) ? c_raw : (c_raw > 1.0e-12 ? c_raw : 1.0e-12);
            out[k] = (d - (q / c) * (std::hypot(q, q_s) / c)) * se[k];
        }
    }
    Py_END_ALLOW_THREADS
    if (!bounds_ok) {
        PyErr_SetString(PyExc_IndexError, "index out of bounds in eval_fluid_pipe_law");
        return nullptr;
    }
    Py_RETURN_TRUE;
}

// ============================================================================
// 14. C++17 单侧 C^1 保正迎风热混合/比焓守恒无相消单遍归约核
// ============================================================================
static PyObject* py_eval_fluid_upwind_mix(PyObject*, PyObject* args) {
    PyObject *obj_x = nullptr, *obj_flow = nullptr, *obj_he_k = nullptr, *obj_he_edge = nullptr;
    PyObject *obj_he_sign = nullptr, *obj_self_col = nullptr, *obj_other_col = nullptr;
    PyObject *obj_he_loss = nullptr, *obj_he_amb = nullptr, *obj_out = nullptr;
    double eps_q = 1.0e-3, eps_gate = 1.0e-6, m_reg = 1.0e-3;
    if (!PyArg_ParseTuple(
            args, "OOOOOOOOOOddd",
            &obj_x, &obj_flow, &obj_he_k, &obj_he_edge, &obj_he_sign,
            &obj_self_col, &obj_other_col, &obj_he_loss, &obj_he_amb, &obj_out,
            &eps_q, &eps_gate, &m_reg)) {
        return nullptr;
    }
    if (!(eps_q > 0.0) || !(m_reg > 0.0) || !(eps_gate >= 0.0) ||
        !std::isfinite(eps_q) || !std::isfinite(m_reg) || !std::isfinite(eps_gate)) {
        PyErr_SetString(PyExc_ValueError, "eps_q and m_reg must be positive finite values");
        return nullptr;
    }
    PyBufGuard g_x, g_fl, g_hk, g_he, g_hs, g_sc, g_oc, g_hl, g_ha, g_out;
    if (!g_x.acquire(obj_x, PyBUF_C_CONTIGUOUS) ||
        !g_fl.acquire(obj_flow, PyBUF_C_CONTIGUOUS) ||
        !g_hk.acquire(obj_he_k, PyBUF_C_CONTIGUOUS) ||
        !g_he.acquire(obj_he_edge, PyBUF_C_CONTIGUOUS) ||
        !g_hs.acquire(obj_he_sign, PyBUF_C_CONTIGUOUS) ||
        !g_sc.acquire(obj_self_col, PyBUF_C_CONTIGUOUS) ||
        !g_oc.acquire(obj_other_col, PyBUF_C_CONTIGUOUS) ||
        !g_hl.acquire(obj_he_loss, PyBUF_C_CONTIGUOUS) ||
        !g_ha.acquire(obj_he_amb, PyBUF_C_CONTIGUOUS) ||
        !g_out.acquire(obj_out, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS)) {
        return nullptr;
    }
    Int32View he_k, he_edge, self_col, other_col;
    if (!he_k.bind(g_hk.view, "he_k") ||
        !he_edge.bind(g_he.view, "he_edge") ||
        !self_col.bind(g_sc.view, "self_col") ||
        !other_col.bind(g_oc.view, "other_col")) {
        return nullptr;
    }
    if (!buf_is_1d_float64(g_x.view) || !buf_is_1d_float64(g_fl.view) || !buf_is_1d_float64(g_hs.view) ||
        !buf_is_1d_float64(g_hl.view) || !buf_is_1d_float64(g_ha.view) || !buf_is_1d_float64(g_out.view)) {
        PyErr_SetString(PyExc_ValueError, "invalid float64 dtype in eval_fluid_upwind_mix");
        return nullptr;
    }
    const int64_t K = self_col.size;
    const int64_t E = he_k.size;
    const int64_t x_len = static_cast<int64_t>(g_x.view.len / 8);
    const int64_t fl_len = static_cast<int64_t>(g_fl.view.len / 8);
    const int64_t hs_len = static_cast<int64_t>(g_hs.view.len / 8);
    const int64_t hl_len = static_cast<int64_t>(g_hl.view.len / 8);
    const int64_t ha_len = static_cast<int64_t>(g_ha.view.len / 8);
    const int64_t out_len = static_cast<int64_t>(g_out.view.len / 8);
    if (he_edge.size != E || hs_len != E || other_col.size != E || hl_len != E || ha_len != E || out_len != K) {
        PyErr_SetString(PyExc_ValueError, "mismatched array lengths in eval_fluid_upwind_mix");
        return nullptr;
    }
    const double* x = static_cast<const double*>(g_x.view.buf);
    const double* flow = static_cast<const double*>(g_fl.view.buf);
    const double* he_sign = static_cast<const double*>(g_hs.view.buf);
    const double* he_loss = static_cast<const double*>(g_hl.view.buf);
    const double* he_amb = static_cast<const double*>(g_ha.view.buf);
    double* out = static_cast<double*>(g_out.view.buf);

    bool bounds_ok = true;
    bool alloc_failed = false;
    // 无下溢、活跃区精确无偏 C^1 迎风权重与正则化热损流量：
    //   q >= eps_q 时 w_up(q) == q（多入流汇合节点在真值处严格零偏置）；
    //   0 < q < eps_q 时采用单调 C^1 三次 Hermite 过渡 w_up(q) = q * (3 t^2 - 2 t^3), t = q / eps_q；
    //   m_tilde 改用无下溢比值 r = q / m_reg 防止 m_reg < 1e-154 时 1/(m_reg^2) 溢出产生 NaN。
    auto calc_w_up = [eps_q](double q_in) -> double {
        if (q_in >= eps_q) {
            return q_in;
        }
        const double t = q_in / eps_q;
        return q_in * t * t * (3.0 - 2.0 * t);
    };
    auto calc_m_tilde = [m_reg](double q_in) -> double {
        if (q_in >= m_reg) {
            return q_in;
        }
        const double r = q_in / m_reg;
        return 0.5 * m_reg * (1.0 + r * r);
    };
    Py_BEGIN_ALLOW_THREADS
    try {
        std::vector<double> w_up_sum(static_cast<size_t>(K), 0.0);
        std::vector<double> num_sum(static_cast<size_t>(K), 0.0);
        for (int64_t k = 0; k < K; ++k) {
            if (self_col.ptr[k] < 0 || self_col.ptr[k] >= x_len) {
                bounds_ok = false;
                break;
            }
        }
        if (bounds_ok) {
            for (int64_t idx = 0; idx < E; ++idx) {
                const int64_t k = he_k.ptr[idx];
                const int64_t ed = he_edge.ptr[idx];
                const int64_t oc = other_col.ptr[idx];
                if (k < 0 || k >= K || ed < 0 || ed >= fl_len || oc < 0 || oc >= x_len) {
                    bounds_ok = false;
                    break;
                }
            }
        }
        if (bounds_ok) {
            if (E >= 65536) {
                std::vector<double> he_w_buf(static_cast<size_t>(E), 0.0);
                std::vector<double> he_num_buf(static_cast<size_t>(E), 0.0);
#ifdef _OPENMP
                const int n_threads = resolve_openmp_threads();
#pragma omp parallel for num_threads(n_threads) schedule(static)
#endif
                for (int64_t idx = 0; idx < E; ++idx) {
                    const double q_in = flow[he_edge.ptr[idx]] * he_sign[idx];
                    if (std::isnan(q_in)) {
                        he_w_buf[static_cast<size_t>(idx)] = q_in;
                        he_num_buf[static_cast<size_t>(idx)] = q_in;
                        continue;
                    }
                    if (!(q_in > 0.0)) {
                        continue;
                    }
                    const double w_up = calc_w_up(q_in);
                    if (!(std::isnan(w_up) || w_up > 0.0)) {
                        continue;
                    }
                    const int64_t k = he_k.ptr[idx];
                    const double u_self = x[self_col.ptr[k]];
                    const double u_other = x[other_col.ptr[idx]];
                    const double m_tilde = calc_m_tilde(q_in);
                    const double em1 = std::expm1(-he_loss[idx] / m_tilde);
                    const double delta = (u_self - u_other) - em1 * (u_other - he_amb[idx]);
                    he_w_buf[static_cast<size_t>(idx)] = w_up;
                    he_num_buf[static_cast<size_t>(idx)] = w_up * delta;
                }
                for (int64_t idx = 0; idx < E; ++idx) {
                    const double w_up = he_w_buf[static_cast<size_t>(idx)];
                    if (std::isnan(w_up) || w_up > 0.0) {
                        const size_t k = static_cast<size_t>(he_k.ptr[idx]);
                        w_up_sum[k] += w_up;
                        num_sum[k] += he_num_buf[static_cast<size_t>(idx)];
                    }
                }
            } else {
                for (int64_t idx = 0; idx < E; ++idx) {
                    const double q_in = flow[he_edge.ptr[idx]] * he_sign[idx];
                    if (std::isnan(q_in)) {
                        const size_t k = static_cast<size_t>(he_k.ptr[idx]);
                        w_up_sum[k] = q_in;
                        num_sum[k] = q_in;
                        continue;
                    }
                    if (!(q_in > 0.0)) {
                        continue;
                    }
                    const double w_up = calc_w_up(q_in);
                    if (!(std::isnan(w_up) || w_up > 0.0)) {
                        continue;
                    }
                    const int64_t k = he_k.ptr[idx];
                    const double u_self = x[self_col.ptr[k]];
                    const double u_other = x[other_col.ptr[idx]];
                    const double m_tilde = calc_m_tilde(q_in);
                    const double em1 = std::expm1(-he_loss[idx] / m_tilde);
                    const double delta = (u_self - u_other) - em1 * (u_other - he_amb[idx]);
                    w_up_sum[static_cast<size_t>(k)] += w_up;
                    num_sum[static_cast<size_t>(k)] += w_up * delta;
                }
            }
            for (int64_t k = 0; k < K; ++k) {
                const double denom = w_up_sum[static_cast<size_t>(k)] + eps_gate;
                if (std::isnan(denom) || std::isnan(num_sum[static_cast<size_t>(k)])) {
                    out[k] = std::numeric_limits<double>::quiet_NaN();
                } else {
                    out[k] = denom > 0.0 ? (num_sum[static_cast<size_t>(k)] / denom) : 0.0;
                }
            }
        }
    } catch (const std::bad_alloc&) {
        alloc_failed = true;
    }
    Py_END_ALLOW_THREADS
    if (alloc_failed) {
        return PyErr_NoMemory();
    }
    if (!bounds_ok) {
        PyErr_SetString(PyExc_IndexError, "index out of bounds in eval_fluid_upwind_mix");
        return nullptr;
    }
    Py_RETURN_TRUE;
}

// ============================================================================
// 15. C++17 单侧 C^1 保正迎风热混合完整残差核（含非注入滞止闭合项）
// ============================================================================
static PyObject* py_eval_fluid_upwind_mix_full(PyObject*, PyObject* args) {
    PyObject *obj_x = nullptr, *obj_flow = nullptr, *obj_he_k = nullptr, *obj_he_edge = nullptr;
    PyObject *obj_he_sign = nullptr, *obj_self_col = nullptr, *obj_other_col = nullptr;
    PyObject *obj_he_loss = nullptr, *obj_he_amb = nullptr, *obj_non_inj = nullptr, *obj_out = nullptr;
    double eps_q = 1.0e-3, eps_gate = 1.0e-6, m_reg = 1.0e-3;
    if (!PyArg_ParseTuple(
            args, "OOOOOOOOOOOddd",
            &obj_x, &obj_flow, &obj_he_k, &obj_he_edge, &obj_he_sign,
            &obj_self_col, &obj_other_col, &obj_he_loss, &obj_he_amb, &obj_non_inj, &obj_out,
            &eps_q, &eps_gate, &m_reg)) {
        return nullptr;
    }
    if (!(eps_q > 0.0) || !(m_reg > 0.0) || !(eps_gate >= 0.0) ||
        !std::isfinite(eps_q) || !std::isfinite(m_reg) || !std::isfinite(eps_gate)) {
        PyErr_SetString(PyExc_ValueError, "eps_q and m_reg must be positive finite values");
        return nullptr;
    }
    PyBufGuard g_x, g_fl, g_hk, g_he, g_hs, g_sc, g_oc, g_hl, g_ha, g_ni, g_out;
    if (!g_x.acquire(obj_x, PyBUF_C_CONTIGUOUS) ||
        !g_fl.acquire(obj_flow, PyBUF_C_CONTIGUOUS) ||
        !g_hk.acquire(obj_he_k, PyBUF_C_CONTIGUOUS) ||
        !g_he.acquire(obj_he_edge, PyBUF_C_CONTIGUOUS) ||
        !g_hs.acquire(obj_he_sign, PyBUF_C_CONTIGUOUS) ||
        !g_sc.acquire(obj_self_col, PyBUF_C_CONTIGUOUS) ||
        !g_oc.acquire(obj_other_col, PyBUF_C_CONTIGUOUS) ||
        !g_hl.acquire(obj_he_loss, PyBUF_C_CONTIGUOUS) ||
        !g_ha.acquire(obj_he_amb, PyBUF_C_CONTIGUOUS) ||
        !g_out.acquire(obj_out, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS)) {
        return nullptr;
    }
    const bool has_non_inj = (obj_non_inj != Py_None);
    if (has_non_inj && !g_ni.acquire(obj_non_inj, PyBUF_C_CONTIGUOUS)) {
        return nullptr;
    }
    Int32View he_k, he_edge, self_col, other_col;
    if (!he_k.bind(g_hk.view, "he_k") ||
        !he_edge.bind(g_he.view, "he_edge") ||
        !self_col.bind(g_sc.view, "self_col") ||
        !other_col.bind(g_oc.view, "other_col")) {
        return nullptr;
    }
    if (!buf_is_1d_float64(g_x.view) || !buf_is_1d_float64(g_fl.view) || !buf_is_1d_float64(g_hs.view) ||
        !buf_is_1d_float64(g_hl.view) || !buf_is_1d_float64(g_ha.view) || !buf_is_1d_float64(g_out.view)) {
        PyErr_SetString(PyExc_ValueError, "invalid float64 dtype in eval_fluid_upwind_mix_full");
        return nullptr;
    }
    if (has_non_inj && !buf_is_1d_bool_or_u8(g_ni.view)) {
        PyErr_SetString(PyExc_ValueError, "row_non_injector must be 1D bool/uint8");
        return nullptr;
    }
    const int64_t K = self_col.size;
    const int64_t E = he_k.size;
    const int64_t x_len = static_cast<int64_t>(g_x.view.len / 8);
    const int64_t fl_len = static_cast<int64_t>(g_fl.view.len / 8);
    if (he_edge.size != E || static_cast<int64_t>(g_hs.view.len / 8) != E || other_col.size != E ||
        static_cast<int64_t>(g_hl.view.len / 8) != E || static_cast<int64_t>(g_ha.view.len / 8) != E ||
        static_cast<int64_t>(g_out.view.len / 8) != K ||
        (has_non_inj && static_cast<int64_t>(g_ni.view.len) != K)) {
        PyErr_SetString(PyExc_ValueError, "mismatched array lengths in eval_fluid_upwind_mix_full");
        return nullptr;
    }
    const double* x = static_cast<const double*>(g_x.view.buf);
    const double* flow = static_cast<const double*>(g_fl.view.buf);
    const double* he_sign = static_cast<const double*>(g_hs.view.buf);
    const double* he_loss = static_cast<const double*>(g_hl.view.buf);
    const double* he_amb = static_cast<const double*>(g_ha.view.buf);
    const uint8_t* non_inj = has_non_inj ? static_cast<const uint8_t*>(g_ni.view.buf) : nullptr;
    double* out = static_cast<double*>(g_out.view.buf);

    bool bounds_ok = true;
    bool alloc_failed = false;
    auto calc_w = [eps_q](double q) noexcept -> double {
        if (q >= eps_q) return q;
        const double t = q / eps_q;
        return q * (t * t) * (3.0 - 2.0 * t);
    };
    auto calc_m_tilde = [m_reg](double q) noexcept -> double {
        if (q >= m_reg) return q;
        const double r = q / m_reg;
        return 0.5 * m_reg * (1.0 + r * r);
    };

    Py_BEGIN_ALLOW_THREADS
    try {
        for (int64_t k = 0; k < K; ++k) {
            if (self_col.ptr[k] < 0 || self_col.ptr[k] >= x_len) {
                bounds_ok = false;
                break;
            }
        }
        if (bounds_ok) {
            for (int64_t idx = 0; idx < E; ++idx) {
                const int64_t k = he_k.ptr[idx];
                const int64_t ed = he_edge.ptr[idx];
                const int64_t oc = other_col.ptr[idx];
                if (k < 0 || k >= K || ed < 0 || ed >= fl_len || oc < 0 || oc >= x_len) {
                    bounds_ok = false;
                    break;
                }
            }
        }
        if (bounds_ok) {
            bool any_non_inj = false;
            if (has_non_inj) {
                for (int64_t k = 0; k < K; ++k) {
                    if (non_inj[k] != 0) {
                        any_non_inj = true;
                        break;
                    }
                }
            }
            std::vector<double> w_up_sum(static_cast<size_t>(K), 0.0);
            std::vector<double> num_up_sum(static_cast<size_t>(K), 0.0);
            std::vector<double> w_out_sum;
            std::vector<double> num_out_sum;
            if (any_non_inj) {
                w_out_sum.assign(static_cast<size_t>(K), 0.0);
                num_out_sum.assign(static_cast<size_t>(K), 0.0);
            }
            for (int64_t idx = 0; idx < E; ++idx) {
                const size_t k = static_cast<size_t>(he_k.ptr[idx]);
                const double q_in = flow[he_edge.ptr[idx]] * he_sign[idx];
                if (std::isnan(q_in)) {
                    w_up_sum[k] = q_in;
                    num_up_sum[k] = q_in;
                    if (any_non_inj) {
                        w_out_sum[k] = q_in;
                        num_out_sum[k] = q_in;
                    }
                    continue;
                }
                if (q_in > 0.0) {
                    const double w_up = calc_w(q_in);
                    if (std::isnan(w_up) || w_up > 0.0) {
                        const double u_self = x[self_col.ptr[k]];
                        const double u_other = x[other_col.ptr[idx]];
                        const double m_tilde = calc_m_tilde(q_in);
                        const double em1 = std::expm1(-he_loss[idx] / m_tilde);
                        const double delta = (u_self - u_other) - em1 * (u_other - he_amb[idx]);
                        w_up_sum[k] += w_up;
                        num_up_sum[k] += w_up * delta;
                    }
                } else if (any_non_inj && q_in < 0.0 && non_inj[k] != 0) {
                    const double q_out = -q_in;
                    const double w_out = calc_w(q_out);
                    if (std::isnan(w_out) || w_out > 0.0) {
                        const double u_self = x[self_col.ptr[k]];
                        const double u_other = x[other_col.ptr[idx]];
                        w_out_sum[k] += w_out;
                        num_out_sum[k] += w_out * (u_self - u_other);
                    }
                }
            }
            for (int64_t k = 0; k < K; ++k) {
                const size_t ks = static_cast<size_t>(k);
                const double w_node = w_up_sum[ks] + eps_gate;
                double base_r = 0.0;
                if (std::isnan(w_node) || std::isnan(num_up_sum[ks])) {
                    base_r = std::numeric_limits<double>::quiet_NaN();
                } else if (w_node > 0.0) {
                    base_r = num_up_sum[ks] / w_node;
                }
                if (any_non_inj && non_inj[k] != 0) {
                    const double d_out = w_out_sum[ks] + eps_gate;
                    double g_out = 0.0;
                    if (std::isnan(d_out) || std::isnan(num_out_sum[ks])) {
                        g_out = std::numeric_limits<double>::quiet_NaN();
                    } else if (d_out > 0.0) {
                        g_out = num_out_sum[ks] / d_out;
                    }
                    const double gamma = (w_node > 0.0) ? (eps_gate / w_node) : 0.0;
                    out[k] = base_r + gamma * g_out;
                } else {
                    out[k] = base_r;
                }
            }
        }
    } catch (const std::bad_alloc&) {
        alloc_failed = true;
    }
    Py_END_ALLOW_THREADS
    if (alloc_failed) {
        return PyErr_NoMemory();
    }
    if (!bounds_ok) {
        PyErr_SetString(PyExc_IndexError, "index out of bounds in eval_fluid_upwind_mix_full");
        return nullptr;
    }
    Py_RETURN_TRUE;
}

// ============================================================================
// 16. C++17 单侧 C^1 保正迎风热混合精确解析雅可比单遍核
//     输出: df_du_self[K], df_du_other[E], df_dq[E]
// ============================================================================
static PyObject* py_jac_fluid_upwind_mix(PyObject*, PyObject* args) {
    PyObject *obj_x = nullptr, *obj_flow = nullptr, *obj_he_k = nullptr, *obj_he_edge = nullptr;
    PyObject *obj_he_sign = nullptr, *obj_self_col = nullptr, *obj_other_col = nullptr;
    PyObject *obj_he_loss = nullptr, *obj_he_amb = nullptr, *obj_non_inj = nullptr;
    PyObject *obj_df_self = nullptr, *obj_df_other = nullptr, *obj_df_dq = nullptr;
    double eps_q = 1.0e-3, eps_gate = 1.0e-6, m_reg = 1.0e-3;
    if (!PyArg_ParseTuple(
            args, "OOOOOOOOOOOOOddd",
            &obj_x, &obj_flow, &obj_he_k, &obj_he_edge, &obj_he_sign,
            &obj_self_col, &obj_other_col, &obj_he_loss, &obj_he_amb, &obj_non_inj,
            &obj_df_self, &obj_df_other, &obj_df_dq,
            &eps_q, &eps_gate, &m_reg)) {
        return nullptr;
    }
    if (!(eps_q > 0.0) || !(m_reg > 0.0) || !(eps_gate >= 0.0) ||
        !std::isfinite(eps_q) || !std::isfinite(m_reg) || !std::isfinite(eps_gate)) {
        PyErr_SetString(PyExc_ValueError, "eps_q and m_reg must be positive finite values");
        return nullptr;
    }
    PyBufGuard g_x, g_fl, g_hk, g_he, g_hs, g_sc, g_oc, g_hl, g_ha, g_ni;
    PyBufGuard g_ds, g_do, g_dq;
    if (!g_x.acquire(obj_x, PyBUF_C_CONTIGUOUS) ||
        !g_fl.acquire(obj_flow, PyBUF_C_CONTIGUOUS) ||
        !g_hk.acquire(obj_he_k, PyBUF_C_CONTIGUOUS) ||
        !g_he.acquire(obj_he_edge, PyBUF_C_CONTIGUOUS) ||
        !g_hs.acquire(obj_he_sign, PyBUF_C_CONTIGUOUS) ||
        !g_sc.acquire(obj_self_col, PyBUF_C_CONTIGUOUS) ||
        !g_oc.acquire(obj_other_col, PyBUF_C_CONTIGUOUS) ||
        !g_hl.acquire(obj_he_loss, PyBUF_C_CONTIGUOUS) ||
        !g_ha.acquire(obj_he_amb, PyBUF_C_CONTIGUOUS) ||
        !g_ds.acquire(obj_df_self, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) ||
        !g_do.acquire(obj_df_other, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) ||
        !g_dq.acquire(obj_df_dq, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS)) {
        return nullptr;
    }
    const bool has_non_inj = (obj_non_inj != Py_None);
    if (has_non_inj && !g_ni.acquire(obj_non_inj, PyBUF_C_CONTIGUOUS)) {
        return nullptr;
    }
    Int32View he_k, he_edge, self_col, other_col;
    if (!he_k.bind(g_hk.view, "he_k") ||
        !he_edge.bind(g_he.view, "he_edge") ||
        !self_col.bind(g_sc.view, "self_col") ||
        !other_col.bind(g_oc.view, "other_col")) {
        return nullptr;
    }
    if (!buf_is_1d_float64(g_x.view) || !buf_is_1d_float64(g_fl.view) || !buf_is_1d_float64(g_hs.view) ||
        !buf_is_1d_float64(g_hl.view) || !buf_is_1d_float64(g_ha.view) ||
        !buf_is_1d_float64(g_ds.view) || !buf_is_1d_float64(g_do.view) || !buf_is_1d_float64(g_dq.view)) {
        PyErr_SetString(PyExc_ValueError, "invalid float64 dtype in jac_fluid_upwind_mix");
        return nullptr;
    }
    if (has_non_inj && !buf_is_1d_bool_or_u8(g_ni.view)) {
        PyErr_SetString(PyExc_ValueError, "row_non_injector must be 1D bool/uint8");
        return nullptr;
    }
    const int64_t K = self_col.size;
    const int64_t E = he_k.size;
    const int64_t x_len = static_cast<int64_t>(g_x.view.len / 8);
    const int64_t fl_len = static_cast<int64_t>(g_fl.view.len / 8);
    if (he_edge.size != E || static_cast<int64_t>(g_hs.view.len / 8) != E || other_col.size != E ||
        static_cast<int64_t>(g_hl.view.len / 8) != E || static_cast<int64_t>(g_ha.view.len / 8) != E ||
        static_cast<int64_t>(g_ds.view.len / 8) != K ||
        static_cast<int64_t>(g_do.view.len / 8) != E ||
        static_cast<int64_t>(g_dq.view.len / 8) != E ||
        (has_non_inj && static_cast<int64_t>(g_ni.view.len) != K)) {
        PyErr_SetString(PyExc_ValueError, "mismatched array lengths in jac_fluid_upwind_mix");
        return nullptr;
    }
    const double* x = static_cast<const double*>(g_x.view.buf);
    const double* flow = static_cast<const double*>(g_fl.view.buf);
    const double* he_sign = static_cast<const double*>(g_hs.view.buf);
    const double* he_loss = static_cast<const double*>(g_hl.view.buf);
    const double* he_amb = static_cast<const double*>(g_ha.view.buf);
    const uint8_t* non_inj = has_non_inj ? static_cast<const uint8_t*>(g_ni.view.buf) : nullptr;
    double* df_self = static_cast<double*>(g_ds.view.buf);
    double* df_other = static_cast<double*>(g_do.view.buf);
    double* df_dq = static_cast<double*>(g_dq.view.buf);

    bool bounds_ok = true;
    bool alloc_failed = false;

    Py_BEGIN_ALLOW_THREADS
    try {
        for (int64_t k = 0; k < K; ++k) {
            if (self_col.ptr[k] < 0 || self_col.ptr[k] >= x_len) {
                bounds_ok = false;
                break;
            }
        }
        if (bounds_ok) {
            for (int64_t idx = 0; idx < E; ++idx) {
                const int64_t k = he_k.ptr[idx];
                const int64_t ed = he_edge.ptr[idx];
                const int64_t oc = other_col.ptr[idx];
                if (k < 0 || k >= K || ed < 0 || ed >= fl_len || oc < 0 || oc >= x_len) {
                    bounds_ok = false;
                    break;
                }
            }
        }
        if (bounds_ok) {
            bool any_non_inj = false;
            if (has_non_inj) {
                for (int64_t k = 0; k < K; ++k) {
                    if (non_inj[k] != 0) {
                        any_non_inj = true;
                        break;
                    }
                }
            }
            const size_t Ku = static_cast<size_t>(K);
            const size_t Eu = static_cast<size_t>(E);
            std::vector<double> W_up(Ku, 0.0);
            std::vector<double> num_up(Ku, 0.0);
            std::vector<double> W_out, num_out, g_out, gamma;
            if (any_non_inj) {
                W_out.assign(Ku, 0.0);
                num_out.assign(Ku, 0.0);
                g_out.assign(Ku, 0.0);
                gamma.assign(Ku, 0.0);
            }
            // 缓存每条边的中间量（避免第二遍重算 expm1）
            std::vector<double> edge_w_up(Eu, 0.0);
            std::vector<double> edge_dw_up(Eu, 0.0);
            std::vector<double> edge_alpha(Eu, 0.0);
            std::vector<double> edge_delta(Eu, 0.0);
            std::vector<double> edge_w_du_dqin(Eu, 0.0);
            std::vector<double> edge_w_out;
            std::vector<double> edge_dw_out;
            if (any_non_inj) {
                edge_w_out.assign(Eu, 0.0);
                edge_dw_out.assign(Eu, 0.0);
            }

            // 第一遍：仅对活跃方向计算 expm1/权重，并按节点归约
            for (int64_t idx = 0; idx < E; ++idx) {
                const size_t ei = static_cast<size_t>(idx);
                const size_t k = static_cast<size_t>(he_k.ptr[idx]);
                const double q_in = flow[he_edge.ptr[idx]] * he_sign[idx];
                if (q_in > 0.0) {
                    double w_up = q_in;
                    double dw = 1.0;
                    if (q_in < eps_q) {
                        const double t = q_in / eps_q;
                        const double t2 = t * t;
                        w_up = q_in * t2 * (3.0 - 2.0 * t);
                        dw = t2 * (9.0 - 8.0 * t);
                    }
                    if (w_up > 0.0) {
                        double m_tilde = q_in;
                        double dm = 1.0;
                        if (q_in < m_reg) {
                            const double r = q_in / m_reg;
                            m_tilde = 0.5 * m_reg * (1.0 + r * r);
                            dm = r;
                        }
                        const double u_self = x[self_col.ptr[k]];
                        const double u_other = x[other_col.ptr[idx]];
                        const double loss = he_loss[idx];
                        const double em1 = std::expm1(-loss / m_tilde);
                        const double alpha = 1.0 + em1;
                        const double d_amb = u_other - he_amb[idx];
                        const double delta = (u_self - u_other) - em1 * d_amb;
                        edge_w_up[ei] = w_up;
                        edge_dw_up[ei] = dw;
                        edge_alpha[ei] = alpha;
                        edge_delta[ei] = delta;
                        edge_w_du_dqin[ei] = w_up * alpha * loss * (dm / (m_tilde * m_tilde)) * d_amb;
                        W_up[k] += w_up;
                        num_up[k] += w_up * delta;
                    }
                } else if (any_non_inj && q_in < 0.0) {
                    const double q_out = -q_in;
                    double w_o = q_out;
                    double dw_o = 1.0;
                    if (q_out < eps_q) {
                        const double t = q_out / eps_q;
                        const double t2 = t * t;
                        w_o = q_out * t2 * (3.0 - 2.0 * t);
                        dw_o = t2 * (9.0 - 8.0 * t);
                    }
                    if (w_o > 0.0) {
                        edge_w_out[ei] = w_o;
                        edge_dw_out[ei] = dw_o;
                        W_out[k] += w_o;
                        const double u_self = x[self_col.ptr[k]];
                        const double u_other = x[other_col.ptr[idx]];
                        num_out[k] += w_o * (u_self - u_other);
                    }
                }
            }

            std::vector<double> W_node(Ku, 0.0);
            std::vector<double> f_total(Ku, 0.0);
            for (int64_t k = 0; k < K; ++k) {
                const size_t ks = static_cast<size_t>(k);
                const double wn = W_up[ks] + eps_gate;
                W_node[ks] = wn;
                const double f_n = (wn > 0.0) ? (num_up[ks] / wn) : 0.0;
                double ds_val = (wn > 0.0) ? (W_up[ks] / wn) : 0.0;
                double ft = f_n;
                if (any_non_inj && non_inj[k] != 0) {
                    const double d_o = W_out[ks] + eps_gate;
                    const double go = (d_o > 0.0) ? (num_out[ks] / d_o) : 0.0;
                    const double gm = (wn > 0.0) ? (eps_gate / wn) : 0.0;
                    g_out[ks] = go;
                    gamma[ks] = gm;
                    ft = f_n + gm * go;
                    ds_val += gm * ((d_o > 0.0) ? (W_out[ks] / d_o) : 0.0);
                }
                f_total[ks] = ft;
                df_self[k] = ds_val;
            }

            // 第二遍：写出 df_du_other 与 df_dq
            for (int64_t idx = 0; idx < E; ++idx) {
                const size_t ei = static_cast<size_t>(idx);
                const size_t k = static_cast<size_t>(he_k.ptr[idx]);
                const double wn = W_node[k];
                const double w_up = edge_w_up[ei];
                double d_other = 0.0;
                double d_q = 0.0;
                if (w_up > 0.0 && wn > 0.0) {
                    d_other = -(w_up / wn) * edge_alpha[ei];
                    d_q = he_sign[idx] * (edge_dw_up[ei] * (edge_delta[ei] - f_total[k]) - edge_w_du_dqin[ei]) / wn;
                }
                if (any_non_inj && non_inj[k] != 0) {
                    const double gm = gamma[k];
                    const double w_o = edge_w_out[ei];
                    const double d_o = W_out[k] + eps_gate;
                    if (gm > 0.0 && w_o > 0.0 && d_o > 0.0) {
                        d_other -= gm * (w_o / d_o);
                        const double delta_o = x[self_col.ptr[k]] - x[other_col.ptr[idx]];
                        d_q -= he_sign[idx] * gm * edge_dw_out[ei] * (delta_o - g_out[k]) / d_o;
                    }
                }
                df_other[idx] = d_other;
                df_dq[idx] = d_q;
            }
        }
    } catch (const std::bad_alloc&) {
        alloc_failed = true;
    }
    Py_END_ALLOW_THREADS
    if (alloc_failed) {
        return PyErr_NoMemory();
    }
    if (!bounds_ok) {
        PyErr_SetString(PyExc_IndexError, "index out of bounds in jac_fluid_upwind_mix");
        return nullptr;
    }
    Py_RETURN_TRUE;
}

// ============================================================================
// 17. C++17 无源管段本构流量与解析导数单遍核
//     mode=1: 混合光滑本构 q*sqrt(q^2+q_s^2) = c^2*delta
//     mode=0: 经典势差光滑本构 cond*delta / sqrt(hypot(delta, delta_s))
// ============================================================================
static PyObject* py_eval_fluid_classic_passive_flow(PyObject*, PyObject* args) {
    PyObject *obj_pot = nullptr, *obj_ei = nullptr, *obj_ej = nullptr, *obj_cond = nullptr;
    PyObject *obj_q = nullptr, *obj_dq = nullptr;
    double param = 0.0;
    int mode = 1;
    if (!PyArg_ParseTuple(
            args, "OOOOOOdi",
            &obj_pot, &obj_ei, &obj_ej, &obj_cond, &obj_q, &obj_dq, &param, &mode)) {
        return nullptr;
    }
    PyBufGuard g_pot, g_ei, g_ej, g_c, g_q, g_dq;
    const bool need_deriv = (obj_dq != Py_None);
    if (!g_pot.acquire(obj_pot, PyBUF_C_CONTIGUOUS) ||
        !g_ei.acquire(obj_ei, PyBUF_C_CONTIGUOUS) ||
        !g_ej.acquire(obj_ej, PyBUF_C_CONTIGUOUS) ||
        !g_c.acquire(obj_cond, PyBUF_C_CONTIGUOUS) ||
        !g_q.acquire(obj_q, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) ||
        (need_deriv && !g_dq.acquire(obj_dq, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS))) {
        return nullptr;
    }
    Int32View ei, ej;
    if (!ei.bind(g_ei.view, "ei") || !ej.bind(g_ej.view, "ej")) {
        return nullptr;
    }
    if (!buf_is_1d_float64(g_pot.view) || !buf_is_1d_float64(g_c.view) ||
        !buf_is_1d_float64(g_q.view) || (need_deriv && !buf_is_1d_float64(g_dq.view))) {
        PyErr_SetString(PyExc_ValueError, "invalid float64 dtype in eval_fluid_classic_passive_flow");
        return nullptr;
    }
    const int64_t m = ei.size;
    const int64_t n_pot = static_cast<int64_t>(g_pot.view.len / 8);
    if (ej.size != m || static_cast<int64_t>(g_c.view.len / 8) != m ||
        static_cast<int64_t>(g_q.view.len / 8) != m ||
        (need_deriv && static_cast<int64_t>(g_dq.view.len / 8) != m)) {
        PyErr_SetString(PyExc_ValueError, "mismatched lengths in eval_fluid_classic_passive_flow");
        return nullptr;
    }
    const double* pot = static_cast<const double*>(g_pot.view.buf);
    const double* cond = static_cast<const double*>(g_c.view.buf);
    double* q_out = static_cast<double*>(g_q.view.buf);
    double* dq_out = need_deriv ? static_cast<double*>(g_dq.view.buf) : nullptr;
    bool bounds_ok = true;
    Py_BEGIN_ALLOW_THREADS
    for (int64_t k = 0; k < m; ++k) {
        if (ei.ptr[k] < 0 || ei.ptr[k] >= n_pot || ej.ptr[k] < 0 || ej.ptr[k] >= n_pot) {
            bounds_ok = false;
            break;
        }
    }
    if (bounds_ok) {
        if (mode == 1) {
            const double qs2 = param * param;
            if (need_deriv) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (m >= 65536)
#endif
                for (int64_t k = 0; k < m; ++k) {
                    const double delta = pot[ei.ptr[k]] - pot[ej.ptr[k]];
                    const double c_raw = cond[k];
                    const double c = (c_raw > 1.0e-12) ? c_raw : 1.0e-12;
                    const double c2 = c * c;
                    const double u = c2 * delta;
                    const double s_disc = std::hypot(qs2, 2.0 * u);
                    const double denom1 = (qs2 + s_disc > 1.0e-30) ? (qs2 + s_disc) : 1.0e-30;
                    const double q2 = (2.0 * u * u) / denom1;
                    const double sq = std::sqrt(q2);
                    q_out[k] = (u > 0.0) ? sq : ((u < 0.0) ? -sq : 0.0);
                    const double denom2 = (2.0 * q2 + qs2 > 1.0e-30) ? (2.0 * q2 + qs2) : 1.0e-30;
                    dq_out[k] = (c2 * std::sqrt(q2 + qs2)) / denom2;
                }
            } else {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (m >= 65536)
#endif
                for (int64_t k = 0; k < m; ++k) {
                    const double delta = pot[ei.ptr[k]] - pot[ej.ptr[k]];
                    const double c_raw = cond[k];
                    const double c = (c_raw > 1.0e-12) ? c_raw : 1.0e-12;
                    const double c2 = c * c;
                    const double u = c2 * delta;
                    const double s_disc = std::hypot(qs2, 2.0 * u);
                    const double denom1 = (qs2 + s_disc > 1.0e-30) ? (qs2 + s_disc) : 1.0e-30;
                    const double q2 = (2.0 * u * u) / denom1;
                    const double sq = std::sqrt(q2);
                    q_out[k] = (u > 0.0) ? sq : ((u < 0.0) ? -sq : 0.0);
                }
            }
        } else {
            const double delta_s = param;
            if (need_deriv) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (m >= 65536)
#endif
                for (int64_t k = 0; k < m; ++k) {
                    const double delta = pot[ei.ptr[k]] - pot[ej.ptr[k]];
                    const double r_h = std::hypot(delta, delta_s);
                    const double sqrt_r = std::sqrt(r_h);
                    const double vr = delta_s / r_h;
                    q_out[k] = cond[k] * (delta / sqrt_r);
                    dq_out[k] = cond[k] * (0.5 * (1.0 + vr * vr)) / sqrt_r;
                }
            } else {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (m >= 65536)
#endif
                for (int64_t k = 0; k < m; ++k) {
                    const double delta = pot[ei.ptr[k]] - pot[ej.ptr[k]];
                    const double r_h = std::hypot(delta, delta_s);
                    const double sqrt_r = std::sqrt(r_h);
                    q_out[k] = cond[k] * (delta / sqrt_r);
                }
            }
        }
    }
    Py_END_ALLOW_THREADS
    if (!bounds_ok) {
        PyErr_SetString(PyExc_IndexError, "index out of bounds in eval_fluid_classic_passive_flow");
        return nullptr;
    }
    Py_RETURN_TRUE;
}

// ============================================================================
// 18. C++17 原位稀疏曲率项叠加核: a_out += upper_tri((D*V)*(D*V)^T)
//     用于将动态二阶曲率列 V_curv 直接叠加到固定超集上三角 CSR (ia, ja, a_out)，
//     彻底免除每步槽位映射、百万级 hstack 拷贝与重复转置映射构建；
//     若遇到任一不在 (ia, ja) 超集内的非零耦合项立即返回 False 触发上层精确回退。
// ============================================================================
static PyObject* py_add_csc_vvt_to_upper_csr(PyObject*, PyObject* args) {
    int n_int = 0;
    PyObject *obj_vp = nullptr, *obj_vi = nullptr, *obj_vd = nullptr;
    PyObject *obj_ia = nullptr, *obj_ja = nullptr, *obj_aout = nullptr;
    PyObject *obj_rscale = nullptr;
    if (!PyArg_ParseTuple(
            args, "iOOOOOOO",
            &n_int, &obj_vp, &obj_vi, &obj_vd, &obj_ia, &obj_ja, &obj_aout, &obj_rscale)) {
        return nullptr;
    }
    PyBufGuard g_vp, g_vi, g_vd, g_ia, g_ja, g_ao, g_rs;
    if (!g_vp.acquire(obj_vp, PyBUF_C_CONTIGUOUS) ||
        !g_vi.acquire(obj_vi, PyBUF_C_CONTIGUOUS) ||
        !g_vd.acquire(obj_vd, PyBUF_C_CONTIGUOUS) ||
        !g_ia.acquire(obj_ia, PyBUF_C_CONTIGUOUS) ||
        !g_ja.acquire(obj_ja, PyBUF_C_CONTIGUOUS) ||
        !g_ao.acquire(obj_aout, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS)) {
        return nullptr;
    }
    const bool has_rscale = (obj_rscale != Py_None);
    if (has_rscale && !g_rs.acquire(obj_rscale, PyBUF_C_CONTIGUOUS)) {
        return nullptr;
    }
    Int64View vp;
    Int32View vi, ia, ja;
    if (!vp.bind(g_vp.view, "V_indptr") ||
        !vi.bind(g_vi.view, "V_indices") ||
        !ia.bind(g_ia.view, "ia") ||
        !ja.bind(g_ja.view, "ja")) {
        return nullptr;
    }
    if (!buf_is_1d_float64(g_vd.view) || !buf_is_1d_float64(g_ao.view) ||
        (has_rscale && !buf_is_1d_float64(g_rs.view))) {
        PyErr_SetString(PyExc_ValueError, "invalid float64 dtype in add_csc_vvt_to_upper_csr");
        return nullptr;
    }
    const int32_t n = static_cast<int32_t>(n_int);
    if (n < 0 || ia.size != static_cast<Py_ssize_t>(n) + 1 || vp.size < 1) {
        PyErr_SetString(PyExc_ValueError, "invalid dimensions in add_csc_vvt_to_upper_csr");
        return nullptr;
    }
    if (has_rscale && static_cast<int64_t>(g_rs.view.len / 8) != static_cast<int64_t>(n)) {
        PyErr_SetString(PyExc_ValueError, "row_scale length mismatch in add_csc_vvt_to_upper_csr");
        return nullptr;
    }
    const int64_t k_cols = vp.size - 1;
    const int64_t v_nnz = vp.ptr[k_cols];
    const int64_t g_nnz = ia.ptr[n];
    if (v_nnz < 0 || v_nnz > vi.size || v_nnz > static_cast<int64_t>(g_vd.view.len / 8) ||
        g_nnz < 0 || g_nnz > ja.size || g_nnz > static_cast<int64_t>(g_ao.view.len / 8)) {
        PyErr_SetString(PyExc_ValueError, "nnz bounds mismatch in add_csc_vvt_to_upper_csr");
        return nullptr;
    }
    const double* vd = static_cast<const double*>(g_vd.view.buf);
    const double* rscale = has_rscale ? static_cast<const double*>(g_rs.view.buf) : nullptr;
    double* a_out = static_cast<double*>(g_ao.view.buf);

    bool bounds_ok = true;
    bool pattern_miss = false;
    Py_BEGIN_ALLOW_THREADS
    for (int64_t col = 0; col < k_cols; ++col) {
        const int64_t cs = vp.ptr[col];
        const int64_t ce = vp.ptr[col + 1];
        if (cs < 0 || ce < cs || ce > v_nnz) {
            bounds_ok = false;
            break;
        }
        for (int64_t p = cs; p < ce; ++p) {
            const int32_t ri = vi.ptr[p];
            if (ri < 0 || ri >= n) {
                bounds_ok = false;
                break;
            }
            const double val_i_raw = vd[p];
            if (val_i_raw == 0.0) {
                continue;
            }
            const double val_i = has_rscale ? (val_i_raw * rscale[ri]) : val_i_raw;
            for (int64_t q = p; q < ce; ++q) {
                const int32_t rj = vi.ptr[q];
                if (rj < 0 || rj >= n) {
                    bounds_ok = false;
                    break;
                }
                const double val_j_raw = vd[q];
                if (val_j_raw == 0.0) {
                    continue;
                }
                const double val_j = has_rscale ? (val_j_raw * rscale[rj]) : val_j_raw;
                const int32_t r_lo = (ri <= rj) ? ri : rj;
                const int32_t r_hi = (ri <= rj) ? rj : ri;
                const int32_t gs = ia.ptr[r_lo];
                const int32_t ge = ia.ptr[r_lo + 1];
                // ja[gs..ge) 为严格递增上三角列号：短行线性扫描避开二分分支误预测，长行二分查找
                int32_t gp = -1;
                if (ge - gs <= 16) {
                    for (int32_t k_s = gs; k_s < ge; ++k_s) {
                        const int32_t jk = ja.ptr[k_s];
                        if (jk == r_hi) {
                            gp = k_s;
                            break;
                        }
                        if (jk > r_hi) {
                            break;
                        }
                    }
                } else {
                    const int32_t* it = std::lower_bound(ja.ptr + gs, ja.ptr + ge, r_hi);
                    if (it != ja.ptr + ge && *it == r_hi) {
                        gp = static_cast<int32_t>(it - ja.ptr);
                    }
                }
                if (gp < 0) {
                    pattern_miss = true;
                    break;
                }
                // 同列若出现 (p != q && ri == rj) 需加 2 倍交叉项；若规范 CSC 则仅对角 p==q 有 ri==rj
                const double contrib = (p != q && ri == rj) ? (2.0 * val_i * val_j) : (val_i * val_j);
                a_out[gp] += contrib;
            }
            if (!bounds_ok || pattern_miss) {
                break;
            }
        }
        if (!bounds_ok || pattern_miss) {
            break;
        }
    }
    Py_END_ALLOW_THREADS
    if (!bounds_ok) {
        PyErr_SetString(PyExc_IndexError, "index out of bounds in add_csc_vvt_to_upper_csr");
        return nullptr;
    }
    if (pattern_miss) {
        Py_RETURN_FALSE;
    }
    Py_RETURN_TRUE;
}

// ============================================================================
// 19. C++17 单遍 CSR 行权重缩放核: out[p] = (w_i > 0 && finite(w_i)) ? data[p]*w_i : 0.0
//     零 row_index 查表、零临时掩码数组、防 0*Inf=NaN，大矩阵启用 OpenMP 并行
// ============================================================================
static PyObject* py_row_scale_csr_data(PyObject*, PyObject* args) {
    PyObject *obj_indptr = nullptr, *obj_data = nullptr, *obj_w = nullptr, *obj_out = nullptr;
    if (!PyArg_ParseTuple(args, "OOOO", &obj_indptr, &obj_data, &obj_w, &obj_out)) {
        return nullptr;
    }
    PyBufGuard g_ip, g_d, g_w, g_o;
    if (!g_ip.acquire(obj_indptr, PyBUF_C_CONTIGUOUS) ||
        !g_d.acquire(obj_data, PyBUF_C_CONTIGUOUS) ||
        !g_w.acquire(obj_w, PyBUF_C_CONTIGUOUS) ||
        !g_o.acquire(obj_out, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS)) {
        return nullptr;
    }
    Int64View ip;
    if (!ip.bind(g_ip.view, "indptr")) {
        return nullptr;
    }
    if (!buf_is_1d_float64(g_d.view) || !buf_is_1d_float64(g_w.view) || !buf_is_1d_float64(g_o.view)) {
        PyErr_SetString(PyExc_ValueError, "data/weight/out must be 1D float64");
        return nullptr;
    }
    const int64_t n_rows = ip.size - 1;
    if (n_rows < 0 || static_cast<int64_t>(g_w.view.len / 8) != n_rows) {
        PyErr_SetString(PyExc_ValueError, "indptr/weight length mismatch");
        return nullptr;
    }
    const int64_t nnz = (n_rows > 0) ? ip.ptr[n_rows] : 0;
    if (nnz < 0 || nnz > static_cast<int64_t>(g_d.view.len / 8) || nnz > static_cast<int64_t>(g_o.view.len / 8)) {
        PyErr_SetString(PyExc_ValueError, "nnz out of bounds");
        return nullptr;
    }
    const double* data = static_cast<const double*>(g_d.view.buf);
    const double* w = static_cast<const double*>(g_w.view.buf);
    double* out = static_cast<double*>(g_o.view.buf);
    bool bounds_ok = true;
    Py_BEGIN_ALLOW_THREADS
    for (int64_t i = 0; i < n_rows; ++i) {
        if (ip.ptr[i] < 0 || ip.ptr[i + 1] < ip.ptr[i] || ip.ptr[i + 1] > nnz) {
            bounds_ok = false;
            break;
        }
    }
    if (bounds_ok) {
#ifdef _OPENMP
        const int n_threads = (nnz >= 65536) ? resolve_openmp_threads() : 1;
#pragma omp parallel for num_threads(n_threads) schedule(static) if(nnz >= 65536)
#endif
        for (int64_t i = 0; i < n_rows; ++i) {
            const int64_t s = ip.ptr[i];
            const int64_t e = ip.ptr[i + 1];
            const double wi = w[i];
            if (wi > 0.0 && std::isfinite(wi)) {
                for (int64_t p = s; p < e; ++p) {
                    out[p] = data[p] * wi;
                }
            } else {
                for (int64_t p = s; p < e; ++p) {
                    out[p] = 0.0;
                }
            }
        }
    }
    Py_END_ALLOW_THREADS
    if (!bounds_ok) {
        PyErr_SetString(PyExc_IndexError, "invalid CSR indptr in row_scale_csr_data");
        return nullptr;
    }
    Py_RETURN_TRUE;
}

// ============================================================================
// 20. C++17 高速 Spearman 秩相关系数核（支持平均秩、非有限过滤、常数防护与 O(N) 浮点基数排序）
// ============================================================================
namespace {

struct FloatKeyIdx {
    uint64_t key;
    int32_t idx;
};

static inline uint64_t double_to_ordered_u64(double v) noexcept {
    // 将 -0.0 统一归为 +0.0，确保 -0.0 与 +0.0 拥有完全一致的排序键与并列平均秩
    if (v == 0.0) {
        v = 0.0;
    }
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    const uint64_t mask = (bits >> 63) ? ~uint64_t(0) : (uint64_t(1) << 63);
    return bits ^ mask;
}

static void radix_sort_float_key_idx(std::vector<FloatKeyIdx>& arr, std::vector<FloatKeyIdx>& tmp) {
    const size_t n = arr.size();
    if (n < 256) {
        std::sort(arr.begin(), arr.end(), [](const FloatKeyIdx& a, const FloatKeyIdx& b) noexcept {
            return a.key < b.key;
        });
        return;
    }
    tmp.resize(n);
    FloatKeyIdx* src = arr.data();
    FloatKeyIdx* dst = tmp.data();
    uint32_t counts[256];
    for (int shift = 0; shift < 64; shift += 8) {
        std::memset(counts, 0, sizeof(counts));
        const uint8_t first_b = static_cast<uint8_t>((src[0].key >> shift) & 0xFFu);
        bool all_same = true;
        for (size_t i = 0; i < n; ++i) {
            const uint8_t b = static_cast<uint8_t>((src[i].key >> shift) & 0xFFu);
            ++counts[b];
            if (b != first_b) {
                all_same = false;
            }
        }
        if (all_same) {
            continue;
        }
        uint32_t sum = 0;
        for (int b = 0; b < 256; ++b) {
            const uint32_t c = counts[b];
            counts[b] = sum;
            sum += c;
        }
        for (size_t i = 0; i < n; ++i) {
            const uint8_t b = static_cast<uint8_t>((src[i].key >> shift) & 0xFFu);
            dst[counts[b]++] = src[i];
        }
        std::swap(src, dst);
    }
    if (src != arr.data()) {
        std::memcpy(arr.data(), src, n * sizeof(FloatKeyIdx));
    }
}

}  // namespace

static PyObject* py_spearman_corr_fast(PyObject*, PyObject* args) {
    PyObject *obj_x = nullptr, *obj_y = nullptr;
    if (!PyArg_ParseTuple(args, "OO", &obj_x, &obj_y)) {
        return nullptr;
    }
    PyBufGuard g_x, g_y;
    if (!g_x.acquire(obj_x, PyBUF_C_CONTIGUOUS) || !g_y.acquire(obj_y, PyBUF_C_CONTIGUOUS)) {
        return nullptr;
    }
    if (!buf_is_1d_float64(g_x.view) || !buf_is_1d_float64(g_y.view)) {
        PyErr_SetString(PyExc_ValueError, "x and y must be 1D float64 arrays");
        return nullptr;
    }
    const int64_t n_in = static_cast<int64_t>(g_x.view.len / 8);
    if (static_cast<int64_t>(g_y.view.len / 8) != n_in) {
        return PyFloat_FromDouble(0.0);
    }
    if (n_in < 8) {
        return PyFloat_FromDouble(0.0);
    }
    const double* x = static_cast<const double*>(g_x.view.buf);
    const double* y = static_cast<const double*>(g_y.view.buf);

    double rho_out = 0.0;
    bool alloc_failed = false;
    Py_BEGIN_ALLOW_THREADS
    try {
        std::vector<FloatKeyIdx> px;
        std::vector<FloatKeyIdx> py;
        px.reserve(static_cast<size_t>(n_in));
        py.reserve(static_cast<size_t>(n_in));
        int32_t m = 0;
        for (int64_t i = 0; i < n_in; ++i) {
            const double xi = x[i];
            const double yi = y[i];
            if (std::isfinite(xi) && std::isfinite(yi)) {
                px.push_back(FloatKeyIdx{double_to_ordered_u64(xi), m});
                py.push_back(FloatKeyIdx{double_to_ordered_u64(yi), m});
                ++m;
            }
        }
        if (m >= 8) {
            std::vector<FloatKeyIdx> tmp;
            radix_sort_float_key_idx(px, tmp);
            radix_sort_float_key_idx(py, tmp);

            std::vector<double> rx(static_cast<size_t>(m));
            std::vector<double> ry(static_cast<size_t>(m));
            auto fill_avg_ranks = [m](const std::vector<FloatKeyIdx>& pairs, std::vector<double>& r_out) {
                int32_t i = 0;
                while (i < m) {
                    int32_t j = i + 1;
                    const uint64_t k0 = pairs[static_cast<size_t>(i)].key;
                    while (j < m && pairs[static_cast<size_t>(j)].key == k0) {
                        ++j;
                    }
                    const double avg_r = 0.5 * static_cast<double>(i + j - 1);
                    for (int32_t k = i; k < j; ++k) {
                        r_out[static_cast<size_t>(pairs[static_cast<size_t>(k)].idx)] = avg_r;
                    }
                    i = j;
                }
            };
            fill_avg_ranks(px, rx);
            fill_avg_ranks(py, ry);

            const double mean_r = 0.5 * static_cast<double>(m - 1);
            double sxx = 0.0, syy = 0.0, sxy = 0.0;
            for (int32_t i = 0; i < m; ++i) {
                const double dx = rx[static_cast<size_t>(i)] - mean_r;
                const double dy = ry[static_cast<size_t>(i)] - mean_r;
                sxx += dx * dx;
                syy += dy * dy;
                sxy += dx * dy;
            }
            if (sxx > 1.0e-12 && syy > 1.0e-12) {
                const double denom = std::sqrt(sxx * syy);
                if (denom > 1.0e-12) {
                    double r = sxy / denom;
                    if (r > 1.0) r = 1.0;
                    if (r < -1.0) r = -1.0;
                    rho_out = r;
                }
            }
        }
    } catch (const std::bad_alloc&) {
        alloc_failed = true;
    }
    Py_END_ALLOW_THREADS
    if (alloc_failed) {
        return PyErr_NoMemory();
    }
    return PyFloat_FromDouble(rho_out);
}

// ============================================================================
// 20b. C++17 单遍缩界多目标百分位数核（与 np.percentile(..., method="linear") 逐位等价）
// ============================================================================
static PyObject* py_quantiles_1d_fast(PyObject*, PyObject* args) {
    PyObject *obj_a = nullptr, *obj_q = nullptr, *obj_out = nullptr;
    if (!PyArg_ParseTuple(args, "OOO", &obj_a, &obj_q, &obj_out)) {
        return nullptr;
    }
    PyBufGuard g_a, g_q, g_out;
    if (
        !g_a.acquire(obj_a, PyBUF_C_CONTIGUOUS)
        || !g_q.acquire(obj_q, PyBUF_C_CONTIGUOUS)
        || !g_out.acquire(obj_out, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS)
    ) {
        return nullptr;
    }
    if (!buf_is_1d_float64(g_a.view) || !buf_is_1d_float64(g_q.view) || !buf_is_1d_float64(g_out.view)) {
        PyErr_SetString(PyExc_ValueError, "arr, qs, and out must be 1D float64 arrays");
        return nullptr;
    }
    const int64_t n = static_cast<int64_t>(g_a.view.len / 8);
    const int64_t nq = static_cast<int64_t>(g_q.view.len / 8);
    if (static_cast<int64_t>(g_out.view.len / 8) < nq) {
        PyErr_SetString(PyExc_ValueError, "out buffer too small");
        return nullptr;
    }
    const double* a = static_cast<const double*>(g_a.view.buf);
    const double* qs = static_cast<const double*>(g_q.view.buf);
    double* out = static_cast<double*>(g_out.view.buf);
    if (nq == 0) {
        Py_RETURN_TRUE;
    }
    if (n <= 0) {
        for (int64_t i = 0; i < nq; ++i) {
            out[i] = std::numeric_limits<double>::quiet_NaN();
        }
        Py_RETURN_TRUE;
    }
    if (n == 1) {
        const double v0 = a[0];
        for (int64_t i = 0; i < nq; ++i) {
            out[i] = v0;
        }
        Py_RETURN_TRUE;
    }

    bool alloc_failed = false;
    bool has_nan = false;
    Py_BEGIN_ALLOW_THREADS
    try {
        std::unique_ptr<double[]> buf(new double[static_cast<size_t>(n)]);
        double* b = buf.get();
        for (int64_t i = 0; i < n; ++i) {
            const double v = a[i];
            if (v != v) {
                has_nan = true;
                break;
            }
            b[i] = v;
        }
        if (has_nan) {
            const double qnan = std::numeric_limits<double>::quiet_NaN();
            for (int64_t i = 0; i < nq; ++i) {
                out[i] = qnan;
            }
        } else {
            struct QSpec {
                int64_t lo;
                int64_t hi;
                double frac;
            };
            std::vector<QSpec> specs(static_cast<size_t>(nq));
            std::vector<int64_t> lo_kth;
            lo_kth.reserve(static_cast<size_t>(nq));
            const double nm1_d = static_cast<double>(n - 1);
            const int64_t nm1 = n - 1;
            for (int64_t i = 0; i < nq; ++i) {
                double p = qs[i] * 0.01;
                if (p < 0.0) p = 0.0;
                if (p > 1.0) p = 1.0;
                const double pos = p * nm1_d;
                int64_t lo = static_cast<int64_t>(pos);
                if (lo < 0) lo = 0;
                if (lo > nm1) lo = nm1;
                const int64_t hi = (lo < nm1) ? (lo + 1) : nm1;
                const double frac = pos - static_cast<double>(lo);
                specs[static_cast<size_t>(i)] = QSpec{lo, hi, frac};
                lo_kth.push_back(lo);
            }
            std::sort(lo_kth.begin(), lo_kth.end());
            lo_kth.erase(std::unique(lo_kth.begin(), lo_kth.end()), lo_kth.end());
            // 仅对去重升序的 lo 执行缩界 nth_element；对所需 hi = lo + 1 只需在互不相交区间 [lo+1, next_lo) 线性扫最小值，
            // 将 nth_element 调用次数砍半且完全规避零初始化拷贝。
            int64_t prev = 0;
            for (size_t j = 0; j < lo_kth.size(); ++j) {
                const int64_t k = lo_kth[j];
                if (k >= prev && k < n) {
                    std::nth_element(b + prev, b + k, b + n);
                    prev = k + 1;
                }
            }
            for (int64_t i = 0; i < nq; ++i) {
                const QSpec& sp = specs[static_cast<size_t>(i)];
                const double vlo = b[sp.lo];
                if (sp.frac == 0.0 || sp.lo == sp.hi) {
                    out[i] = vlo;
                } else {
                    auto it_next = std::upper_bound(lo_kth.begin(), lo_kth.end(), sp.lo);
                    const int64_t r_end = (it_next != lo_kth.end()) ? *it_next : n;
                    double vhi = b[sp.hi];
                    for (int64_t idx = sp.hi + 1; idx < r_end; ++idx) {
                        if (b[idx] < vhi) {
                            vhi = b[idx];
                        }
                    }
                    out[i] = vlo + sp.frac * (vhi - vlo);
                }
            }
        }
    } catch (const std::bad_alloc&) {
        alloc_failed = true;
    }
    Py_END_ALLOW_THREADS
    if (alloc_failed) {
        return PyErr_NoMemory();
    }
    Py_RETURN_TRUE;
}

// ============================================================================
// 21. C++17 AC 支路/变压器电流幅值雅可比计算（单遍融合 + 固定模式原位直写）
//     严格对齐 ac_se._fill_branch_transformer_jacobian_vectorized 电流分支
// ============================================================================
static PyObject* py_fill_ac_branch_current_jacobian(PyObject*, PyObject* args) {
    PyObject *obj_own = nullptr, *obj_other = nullptr, *obj_third = nullptr;
    PyObject *obj_ys = nullptr, *obj_ym = nullptr, *obj_yt = nullptr;
    PyObject *obj_th = nullptr, *obj_v = nullptr, *obj_vc = nullptr;
    int has_third = 0;
    PyObject *d0 = nullptr, *s0 = nullptr, *d1 = nullptr, *s1 = nullptr;
    PyObject *d2 = nullptr, *s2 = nullptr, *d3 = nullptr, *s3 = nullptr;
    PyObject *d4 = nullptr, *s4 = nullptr, *d5 = nullptr, *s5 = nullptr;
    if (!PyArg_ParseTuple(
            args, "OOOOOOOOOiOOOOOOOOOOOO",
            &obj_own, &obj_other, &obj_third,
            &obj_ys, &obj_ym, &obj_yt, &obj_th, &obj_v, &obj_vc, &has_third,
            &d0, &s0, &d1, &s1, &d2, &s2, &d3, &s3, &d4, &s4, &d5, &s5)) {
        return nullptr;
    }
    PyBufGuard g_own, g_other, g_third, g_ys, g_ym, g_yt, g_th, g_v, g_vc;
    if (!g_own.acquire(obj_own, PyBUF_C_CONTIGUOUS) ||
        !g_other.acquire(obj_other, PyBUF_C_CONTIGUOUS) ||
        !g_ys.acquire(obj_ys, PyBUF_C_CONTIGUOUS) ||
        !g_ym.acquire(obj_ym, PyBUF_C_CONTIGUOUS) ||
        !g_th.acquire(obj_th, PyBUF_C_CONTIGUOUS) ||
        !g_v.acquire(obj_v, PyBUF_C_CONTIGUOUS) ||
        !g_vc.acquire(obj_vc, PyBUF_C_CONTIGUOUS)) {
        return nullptr;
    }
    if (has_third) {
        if (!g_third.acquire(obj_third, PyBUF_C_CONTIGUOUS) ||
            !g_yt.acquire(obj_yt, PyBUF_C_CONTIGUOUS)) {
            return nullptr;
        }
    }
    Int64View own, other, third;
    if (!own.bind(g_own.view, "own") || !other.bind(g_other.view, "other")) {
        return nullptr;
    }
    if (has_third && !third.bind(g_third.view, "third")) {
        return nullptr;
    }
    if (!buf_is_1d_complex128(g_ys.view) || !buf_is_1d_complex128(g_ym.view) ||
        !buf_is_1d_float64(g_th.view) || !buf_is_1d_float64(g_v.view) || !buf_is_1d_complex128(g_vc.view) ||
        (has_third && !buf_is_1d_complex128(g_yt.view))) {
        PyErr_SetString(PyExc_ValueError, "invalid dtype in fill_ac_branch_current_jacobian");
        return nullptr;
    }
    const int64_t m = own.size;
    const int64_t n_bus = std::min(
        static_cast<int64_t>(g_th.view.len / 8),
        std::min(static_cast<int64_t>(g_v.view.len / 8), static_cast<int64_t>(g_vc.view.len / 16))
    );
    if (other.size != m ||
        static_cast<int64_t>(g_ys.view.len / 16) != m ||
        static_cast<int64_t>(g_ym.view.len / 16) != m ||
        (has_third && (third.size != m || static_cast<int64_t>(g_yt.view.len / 16) != m))) {
        PyErr_SetString(PyExc_ValueError, "array length mismatch in fill_ac_branch_current_jacobian");
        return nullptr;
    }
    for (int64_t k = 0; k < m; ++k) {
        const int64_t io = own.ptr[k];
        const int64_t it = other.ptr[k];
        if (io < 0 || io >= n_bus || it < 0 || it >= n_bus ||
            (has_third && (third.ptr[k] < 0 || third.ptr[k] >= n_bus))) {
            PyErr_SetString(PyExc_IndexError, "index out of bounds in fill_ac_branch_current_jacobian");
            return nullptr;
        }
    }
    PyBufGuard gd0, gs0, gd1, gs1, gd2, gs2, gd3, gs3, gd4, gs4, gd5, gs5;
    ScatterChannel c0, c1, c2, c3, c4, c5;
    if (!bind_scatter_channel(d0, s0, m, gd0, gs0, c0) ||
        !bind_scatter_channel(d1, s1, m, gd1, gs1, c1) ||
        !bind_scatter_channel(d2, s2, m, gd2, gs2, c2) ||
        !bind_scatter_channel(d3, s3, m, gd3, gs3, c3) ||
        !bind_scatter_channel(d4, s4, m, gd4, gs4, c4) ||
        !bind_scatter_channel(d5, s5, m, gd5, gs5, c5)) {
        return nullptr;
    }

    const double* ys = static_cast<const double*>(g_ys.view.buf);
    const double* ym = static_cast<const double*>(g_ym.view.buf);
    const double* yt = has_third ? static_cast<const double*>(g_yt.view.buf) : nullptr;
    const double* theta = static_cast<const double*>(g_th.view.buf);
    const double* voltage = static_cast<const double*>(g_v.view.buf);
    const double* vc = static_cast<const double*>(g_vc.view.buf);

    auto get_unit_phasor = [voltage, vc, theta](int64_t bus, double& er, double& ei) noexcept {
        const double vm = voltage[bus];
        if (vm > 1.0e-12) {
            const double inv = 1.0 / vm;
            er = vc[2 * bus] * inv;
            ei = vc[2 * bus + 1] * inv;
        } else {
            const double th = theta[bus];
            er = std::cos(th);
            ei = std::sin(th);
        }
    };

    Py_BEGIN_ALLOW_THREADS
    for (int64_t k = 0; k < m; ++k) {
        const int64_t io = own.ptr[k];
        const int64_t it = other.ptr[k];
        const double vo_r = vc[2 * io], vo_i = vc[2 * io + 1];
        const double vt_r = vc[2 * it], vt_i = vc[2 * it + 1];
        const double ys_r = ys[2 * k], ys_i = ys[2 * k + 1];
        const double ym_r = ym[2 * k], ym_i = ym[2 * k + 1];

        // term_own = y_self * v_own, term_other = y_mutual * v_other
        const double to_r = ys_r * vo_r - ys_i * vo_i;
        const double to_i = ys_r * vo_i + ys_i * vo_r;
        const double tt_r = ym_r * vt_r - ym_i * vt_i;
        const double tt_i = ym_r * vt_i + ym_i * vt_r;
        double cur_r = to_r + tt_r;
        double cur_i = to_i + tt_i;

        double t3_r = 0.0, t3_i = 0.0;
        double yt_r = 0.0, yt_i = 0.0;
        int64_t i3 = 0;
        if (has_third) {
            i3 = third.ptr[k];
            const double v3_r = vc[2 * i3], v3_i = vc[2 * i3 + 1];
            yt_r = yt[2 * k];
            yt_i = yt[2 * k + 1];
            t3_r = yt_r * v3_r - yt_i * v3_i;
            t3_i = yt_r * v3_i + yt_i * v3_r;
            cur_r += t3_r;
            cur_i += t3_i;
        }

        const double cur_abs = std::hypot(cur_r, cur_i);
        if (!(cur_abs > 1.0e-14)) {
            c0.write(k, 0.0);
            c1.write(k, 0.0);
            c3.write(k, 0.0);
            c4.write(k, 0.0);
            if (has_third) {
                c2.write(k, 0.0);
                c5.write(k, 0.0);
            }
            continue;
        }
        const double inv_denom = 1.0 / std::hypot(cur_abs, 1.0e-7);
        const double uc_r = cur_r * inv_denom;
        const double uc_i = -cur_i * inv_denom;

        // Re(u_conj * (1j * term)) = uc_r * (-term_i) - uc_i * term_r
        c0.write(k, -uc_r * to_i - uc_i * to_r);
        c1.write(k, -uc_r * tt_i - uc_i * tt_r);

        double eo_r = 0.0, eo_i = 0.0, et_r = 0.0, et_i = 0.0;
        get_unit_phasor(io, eo_r, eo_i);
        get_unit_phasor(it, et_r, et_i);
        const double dvo_r = ys_r * eo_r - ys_i * eo_i;
        const double dvo_i = ys_r * eo_i + ys_i * eo_r;
        const double dvt_r = ym_r * et_r - ym_i * et_i;
        const double dvt_i = ym_r * et_i + ym_i * et_r;
        c3.write(k, uc_r * dvo_r - uc_i * dvo_i);
        c4.write(k, uc_r * dvt_r - uc_i * dvt_i);

        if (has_third) {
            c2.write(k, -uc_r * t3_i - uc_i * t3_r);
            double e3_r = 0.0, e3_i = 0.0;
            get_unit_phasor(i3, e3_r, e3_i);
            const double dv3_r = yt_r * e3_r - yt_i * e3_i;
            const double dv3_i = yt_r * e3_i + yt_i * e3_r;
            c5.write(k, uc_r * dv3_r - uc_i * dv3_i);
        }
    }
    Py_END_ALLOW_THREADS
    Py_RETURN_TRUE;
}

// ============================================================================
// 22. C++17 ALM 有效支撑子空间二分图 BFS（零拷贝跳过 0 元素，免 eliminate_zeros 与 np.unique）
// ============================================================================
static PyObject* py_bfs_active_alm_subspace(PyObject*, PyObject* args) {
    int n_state_int = 0;
    PyObject *obj_ip = nullptr, *obj_idx = nullptr, *obj_data = nullptr;
    PyObject *obj_eq = nullptr, *obj_act = nullptr;
    PyObject *obj_direct = nullptr, *obj_visited = nullptr;
    if (!PyArg_ParseTuple(
            args, "iOOOOOOO",
            &n_state_int, &obj_ip, &obj_idx, &obj_data, &obj_eq, &obj_act, &obj_direct, &obj_visited)) {
        return nullptr;
    }
    PyBufGuard g_ip, g_idx, g_d, g_eq, g_act, g_dir, g_vis;
    if (!g_ip.acquire(obj_ip, PyBUF_C_CONTIGUOUS) ||
        !g_idx.acquire(obj_idx, PyBUF_C_CONTIGUOUS) ||
        !g_d.acquire(obj_data, PyBUF_C_CONTIGUOUS) ||
        !g_eq.acquire(obj_eq, PyBUF_C_CONTIGUOUS) ||
        !g_act.acquire(obj_act, PyBUF_C_CONTIGUOUS) ||
        !g_dir.acquire(obj_direct, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) ||
        !g_vis.acquire(obj_visited, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS)) {
        return nullptr;
    }
    Int64View ip, eq;
    Int32View idx;
    if (!ip.bind(g_ip.view, "indptr") || !idx.bind(g_idx.view, "indices") || !eq.bind(g_eq.view, "eq_idx")) {
        return nullptr;
    }
    if (!buf_is_1d_float64(g_d.view) || !buf_is_1d_bool_or_u8(g_act.view) ||
        !buf_is_1d_bool_or_u8(g_dir.view) || !buf_is_1d_bool_or_u8(g_vis.view)) {
        PyErr_SetString(PyExc_ValueError, "invalid dtype in bfs_active_alm_subspace");
        return nullptr;
    }
    const int32_t n_state = static_cast<int32_t>(n_state_int);
    const int64_t n_meas = ip.size - 1;
    if (n_state < 0 || n_meas < 0 ||
        static_cast<int64_t>(g_act.view.len) != n_meas ||
        static_cast<int64_t>(g_dir.view.len) != static_cast<int64_t>(n_state) ||
        static_cast<int64_t>(g_vis.view.len) != static_cast<int64_t>(n_state)) {
        PyErr_SetString(PyExc_ValueError, "shape mismatch in bfs_active_alm_subspace");
        return nullptr;
    }
    const int64_t nnz = (n_meas > 0) ? ip.ptr[n_meas] : 0;
    if (nnz < 0 || nnz > idx.size || nnz > static_cast<int64_t>(g_d.view.len / 8)) {
        PyErr_SetString(PyExc_ValueError, "nnz out of bounds in bfs_active_alm_subspace");
        return nullptr;
    }
    const double* data = static_cast<const double*>(g_d.view.buf);
    const uint8_t* act_row = static_cast<const uint8_t*>(g_act.view.buf);
    uint8_t* direct_col = static_cast<uint8_t*>(g_dir.view.buf);
    uint8_t* visited_col = static_cast<uint8_t*>(g_vis.view.buf);

    bool bounds_ok = true;
    bool alloc_failed = false;
    Py_BEGIN_ALLOW_THREADS
    try {
        std::fill(direct_col, direct_col + static_cast<size_t>(n_state), uint8_t(0));
        std::fill(visited_col, visited_col + static_cast<size_t>(n_state), uint8_t(0));

        // 1) 标记等式约束行直接耦合的列
        std::vector<int32_t> col_q;
        col_q.reserve(static_cast<size_t>(n_state) / 4 + 16);
        for (int64_t k = 0; k < eq.size; ++k) {
            const int64_t r = eq.ptr[k];
            if (r < 0 || r >= n_meas) {
                bounds_ok = false;
                break;
            }
            const int64_t s = ip.ptr[r];
            const int64_t e = ip.ptr[r + 1];
            for (int64_t p = s; p < e; ++p) {
                if (data[p] != 0.0) {
                    const int32_t c = idx.ptr[p];
                    if (c < 0 || c >= n_state) {
                        bounds_ok = false;
                        break;
                    }
                    if (!direct_col[c]) {
                        direct_col[c] = 1;
                        visited_col[c] = 1;
                        col_q.push_back(c);
                    }
                }
            }
            if (!bounds_ok) break;
        }

        if (bounds_ok && !col_q.empty()) {
            // 2) 仅对活跃行 (act_row[r] != 0) 的非零元构建紧凑列->行 CSC 邻接表
            std::vector<int64_t> col_ptr(static_cast<size_t>(n_state) + 1, 0);
            for (int64_t r = 0; r < n_meas && bounds_ok; ++r) {
                if (!act_row[r]) continue;
                const int64_t s = ip.ptr[r];
                const int64_t e = ip.ptr[r + 1];
                for (int64_t p = s; p < e; ++p) {
                    if (data[p] != 0.0) {
                        const int32_t c = idx.ptr[p];
                        if (c < 0 || c >= n_state) {
                            bounds_ok = false;
                            break;
                        }
                        col_ptr[static_cast<size_t>(c) + 1] += 1;
                    }
                }
            }
            if (bounds_ok) {
                for (int32_t c = 0; c < n_state; ++c) {
                    col_ptr[static_cast<size_t>(c) + 1] += col_ptr[static_cast<size_t>(c)];
                }
                const int64_t act_nnz = col_ptr[static_cast<size_t>(n_state)];
                std::vector<int32_t> col_rows(static_cast<size_t>(act_nnz));
                std::vector<int64_t> cur = col_ptr;
                for (int64_t r = 0; r < n_meas; ++r) {
                    if (!act_row[r]) continue;
                    const int64_t s = ip.ptr[r];
                    const int64_t e = ip.ptr[r + 1];
                    for (int64_t p = s; p < e; ++p) {
                        if (data[p] != 0.0) {
                            const int32_t c = idx.ptr[p];
                            col_rows[static_cast<size_t>(cur[static_cast<size_t>(c)]++)] = static_cast<int32_t>(r);
                        }
                    }
                }

                // 3) O(nnz) 二分图 BFS
                std::vector<uint8_t> visited_row(static_cast<size_t>(n_meas), 0);
                std::vector<int32_t> row_q;
                row_q.reserve(static_cast<size_t>(n_meas) / 4 + 16);
                size_t col_head = 0;
                size_t row_head = 0;
                while (col_head < col_q.size()) {
                    const size_t col_end = col_q.size();
                    for (; col_head < col_end; ++col_head) {
                        const int32_t c = col_q[col_head];
                        const int64_t cs = col_ptr[static_cast<size_t>(c)];
                        const int64_t ce = col_ptr[static_cast<size_t>(c) + 1];
                        for (int64_t p = cs; p < ce; ++p) {
                            const int32_t r = col_rows[static_cast<size_t>(p)];
                            if (!visited_row[static_cast<size_t>(r)]) {
                                visited_row[static_cast<size_t>(r)] = 1;
                                row_q.push_back(r);
                            }
                        }
                    }
                    const size_t row_end = row_q.size();
                    for (; row_head < row_end; ++row_head) {
                        const int32_t r = row_q[row_head];
                        const int64_t rs = ip.ptr[r];
                        const int64_t re = ip.ptr[r + 1];
                        for (int64_t p = rs; p < re; ++p) {
                            if (data[p] != 0.0) {
                                const int32_t c = idx.ptr[p];
                                if (!visited_col[c]) {
                                    visited_col[c] = 1;
                                    col_q.push_back(c);
                                }
                            }
                        }
                    }
                }
            }
        }
    } catch (const std::bad_alloc&) {
        alloc_failed = true;
    }
    Py_END_ALLOW_THREADS
    if (alloc_failed) {
        return PyErr_NoMemory();
    }
    if (!bounds_ok) {
        PyErr_SetString(PyExc_IndexError, "index out of bounds in bfs_active_alm_subspace");
        return nullptr;
    }
    Py_RETURN_TRUE;
}

// ============================================================================
// 21. C++17/OpenMP 融合非零权重安全缩放核: out[i] = (sw[i] > 0) ? data[i]*sw[i] : 0.0
// ============================================================================
static PyObject* py_scale_csr_data_masked(PyObject*, PyObject* args) {
    PyObject *obj_data = nullptr, *obj_sw = nullptr, *obj_out = nullptr;
    if (!PyArg_ParseTuple(args, "OOO", &obj_data, &obj_sw, &obj_out)) {
        return nullptr;
    }
    PyBufGuard g_data, g_sw, g_out;
    if (!g_data.acquire(obj_data, PyBUF_C_CONTIGUOUS) ||
        !g_sw.acquire(obj_sw, PyBUF_C_CONTIGUOUS) ||
        !g_out.acquire(obj_out, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS)) {
        return nullptr;
    }
    if (!buf_is_1d_float64(g_data.view) || !buf_is_1d_float64(g_sw.view) || !buf_is_1d_float64(g_out.view)) {
        PyErr_SetString(PyExc_ValueError, "scale_csr_data_masked expects 1D float64 arrays");
        return nullptr;
    }
    const int64_t n = static_cast<int64_t>(g_data.view.len / 8);
    if (static_cast<int64_t>(g_sw.view.len / 8) != n || static_cast<int64_t>(g_out.view.len / 8) != n) {
        PyErr_SetString(PyExc_ValueError, "mismatched array lengths in scale_csr_data_masked");
        return nullptr;
    }
    const double* data = static_cast<const double*>(g_data.view.buf);
    const double* sw = static_cast<const double*>(g_sw.view.buf);
    double* out = static_cast<double*>(g_out.view.buf);
    Py_BEGIN_ALLOW_THREADS
    if (n > 0) {
#ifdef _OPENMP
        const int n_threads = (n >= 65536) ? resolve_openmp_threads() : 1;
#pragma omp parallel for num_threads(n_threads) schedule(static) if(n >= 65536)
#endif
        for (int64_t i = 0; i < n; ++i) {
            const double w = sw[i];
            out[i] = (w > 0.0) ? (data[i] * w) : 0.0;
        }
    }
    Py_END_ALLOW_THREADS
    Py_RETURN_TRUE;
}

// ============================================================================
// 22. C++17/OpenMP 有限性校验 + 上三角对角抽取与弱对角检测单遍核
// 返回值: 0=存在非有限值, 1=全有限且无弱对角, 2=全有限且存在弱对角(|a[d]|<=weak_factor*|damping|)
// ============================================================================
static PyObject* py_check_finite_and_extract_diag(PyObject*, PyObject* args) {
    PyObject *obj_a = nullptr, *obj_didx = nullptr, *obj_out = nullptr;
    double damping = 0.0;
    double weak_factor = 1.0e4;
    if (!PyArg_ParseTuple(args, "OOOdd", &obj_a, &obj_didx, &obj_out, &damping, &weak_factor)) {
        return nullptr;
    }
    PyBufGuard g_a, g_didx, g_out;
    if (!g_a.acquire(obj_a, PyBUF_C_CONTIGUOUS)) {
        return nullptr;
    }
    if (!buf_is_1d_float64(g_a.view)) {
        PyErr_SetString(PyExc_ValueError, "a must be 1D float64 array");
        return nullptr;
    }
    const int64_t nnz = static_cast<int64_t>(g_a.view.len / 8);
    const double* a = static_cast<const double*>(g_a.view.buf);

    const bool has_diag = (obj_didx != Py_None && obj_out != Py_None);
    const int32_t* didx32 = nullptr;
    const int64_t* didx64 = nullptr;
    double* out = nullptr;
    int64_t n_diag = 0;
    if (has_diag) {
        if (!g_didx.acquire(obj_didx, PyBUF_C_CONTIGUOUS) ||
            !g_out.acquire(obj_out, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS)) {
            return nullptr;
        }
        if (buf_is_1d_int32(g_didx.view)) {
            didx32 = static_cast<const int32_t*>(g_didx.view.buf);
            n_diag = static_cast<int64_t>(g_didx.view.len / 4);
        } else if (buf_is_1d_int64(g_didx.view)) {
            didx64 = static_cast<const int64_t*>(g_didx.view.buf);
            n_diag = static_cast<int64_t>(g_didx.view.len / 8);
        } else {
            PyErr_SetString(PyExc_ValueError, "diag_idx must be 1D contiguous int32 or int64 array");
            return nullptr;
        }
        if (!buf_is_1d_float64(g_out.view)) {
            PyErr_SetString(PyExc_ValueError, "base_diag_out must be 1D float64 array");
            return nullptr;
        }
        if (static_cast<int64_t>(g_out.view.len / 8) != n_diag) {
            PyErr_SetString(PyExc_ValueError, "mismatched diag_idx and base_diag_out length");
            return nullptr;
        }
        out = static_cast<double*>(g_out.view.buf);
    }

    int all_finite = 1;
    int bounds_ok = 1;
    int has_weak = 0;
    const double weak_thr = (damping != 0.0) ? (weak_factor * std::abs(damping)) : -1.0;

    Py_BEGIN_ALLOW_THREADS
    if (nnz > 0) {
#ifdef _OPENMP
        const int n_threads = (nnz >= 65536) ? resolve_openmp_threads() : 1;
#pragma omp parallel for num_threads(n_threads) schedule(static) reduction(&:all_finite) if(nnz >= 65536)
#endif
        for (int64_t i = 0; i < nnz; ++i) {
            if (!std::isfinite(a[i])) {
                all_finite = 0;
            }
        }
    }
    if (all_finite && has_diag && n_diag > 0) {
        for (int64_t i = 0; i < n_diag; ++i) {
            const int64_t p = (didx32 != nullptr) ? static_cast<int64_t>(didx32[i]) : didx64[i];
            if (p < 0 || p >= nnz) {
                bounds_ok = 0;
                break;
            }
            const double val = a[p];
            if (damping != 0.0) {
                out[i] = val - damping;
                if (std::abs(val) <= weak_thr) {
                    has_weak = 1;
                }
            } else {
                out[i] = val;
            }
        }
    }
    Py_END_ALLOW_THREADS

    if (!bounds_ok) {
        PyErr_SetString(PyExc_IndexError, "diag_idx out of bounds in check_finite_and_extract_diag");
        return nullptr;
    }
    if (!all_finite) {
        return PyLong_FromLong(0);
    }
    return PyLong_FromLong(has_weak ? 2 : 1);
}

// ============================================================================
// 23. C++17 单遍正规方程全对角与非约束对角同步累加核（严格升序与 np.bincount 逐位一致）
// ============================================================================
static PyObject* py_aat_diag_and_non_constraint_diag(PyObject*, PyObject* args) {
    PyObject *obj_idx = nullptr, *obj_data = nullptr, *obj_cidx = nullptr;
    PyObject *obj_dg = nullptr, *obj_dm = nullptr;
    long long n_st_ll = 0;
    if (!PyArg_ParseTuple(args, "OOOLOO", &obj_idx, &obj_data, &obj_cidx, &n_st_ll, &obj_dg, &obj_dm)) {
        return nullptr;
    }
    const int64_t n_st = static_cast<int64_t>(n_st_ll);
    if (n_st < 0) {
        PyErr_SetString(PyExc_ValueError, "n_st must be non-negative");
        return nullptr;
    }
    PyBufGuard g_idx, g_data, g_cidx, g_dg, g_dm;
    if (!g_idx.acquire(obj_idx, PyBUF_C_CONTIGUOUS) ||
        !g_data.acquire(obj_data, PyBUF_C_CONTIGUOUS) ||
        !g_dg.acquire(obj_dg, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS)) {
        return nullptr;
    }
    const int32_t* idx32 = nullptr;
    const int64_t* idx64 = nullptr;
    int64_t nnz = 0;
    if (buf_is_1d_int32(g_idx.view)) {
        idx32 = static_cast<const int32_t*>(g_idx.view.buf);
        nnz = static_cast<int64_t>(g_idx.view.len / 4);
    } else if (buf_is_1d_int64(g_idx.view)) {
        idx64 = static_cast<const int64_t*>(g_idx.view.buf);
        nnz = static_cast<int64_t>(g_idx.view.len / 8);
    } else {
        PyErr_SetString(PyExc_ValueError, "a_indices must be 1D contiguous int32 or int64");
        return nullptr;
    }
    if (!buf_is_1d_float64(g_data.view) || !buf_is_1d_float64(g_dg.view)) {
        PyErr_SetString(PyExc_ValueError, "a_data and diag_g_out must be 1D float64");
        return nullptr;
    }
    if (static_cast<int64_t>(g_data.view.len / 8) != nnz || static_cast<int64_t>(g_dg.view.len / 8) != n_st) {
        PyErr_SetString(PyExc_ValueError, "mismatched array lengths in aat_diag_and_non_constraint_diag");
        return nullptr;
    }
    const double* a_data = static_cast<const double*>(g_data.view.buf);
    double* diag_g = static_cast<double*>(g_dg.view.buf);

    const bool want_dm = (obj_dm != Py_None);
    double* diag_m = nullptr;
    const int32_t* cidx32 = nullptr;
    const int64_t* cidx64 = nullptr;
    int64_t c_len = 0;
    if (want_dm) {
        if (!g_dm.acquire(obj_dm, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS)) {
            return nullptr;
        }
        if (!buf_is_1d_float64(g_dm.view) || static_cast<int64_t>(g_dm.view.len / 8) != n_st) {
            PyErr_SetString(PyExc_ValueError, "diag_m_out must be 1D float64 of length n_st");
            return nullptr;
        }
        diag_m = static_cast<double*>(g_dm.view.buf);
        if (obj_cidx != Py_None) {
            if (!g_cidx.acquire(obj_cidx, PyBUF_C_CONTIGUOUS)) {
                return nullptr;
            }
            if (buf_is_1d_int32(g_cidx.view)) {
                cidx32 = static_cast<const int32_t*>(g_cidx.view.buf);
                c_len = static_cast<int64_t>(g_cidx.view.len / 4);
            } else if (buf_is_1d_int64(g_cidx.view)) {
                cidx64 = static_cast<const int64_t*>(g_cidx.view.buf);
                c_len = static_cast<int64_t>(g_cidx.view.len / 8);
            } else {
                PyErr_SetString(PyExc_ValueError, "c_idx must be 1D contiguous int32 or int64");
                return nullptr;
            }
        }
    }

    bool bounds_ok = true;
    bool cidx_sorted = true;
    Py_BEGIN_ALLOW_THREADS
    std::memset(diag_g, 0, static_cast<size_t>(n_st) * sizeof(double));
    if (want_dm) {
        std::memset(diag_m, 0, static_cast<size_t>(n_st) * sizeof(double));
        int64_t prev_c = -1;
        for (int64_t j = 0; j < c_len; ++j) {
            const int64_t cj = (cidx32 != nullptr) ? static_cast<int64_t>(cidx32[j]) : cidx64[j];
            if (cj < 0 || cj >= nnz) {
                bounds_ok = false;
                break;
            }
            if (cj <= prev_c) {
                cidx_sorted = false;
                break;
            }
            prev_c = cj;
        }
    }
    if (bounds_ok) {
        if (!want_dm) {
            for (int64_t i = 0; i < nnz; ++i) {
                const int64_t r = (idx32 != nullptr) ? static_cast<int64_t>(idx32[i]) : idx64[i];
                if (r < 0 || r >= n_st) {
                    bounds_ok = false;
                    break;
                }
                const double v = a_data[i];
                diag_g[r] += v * v;
            }
        } else if (cidx_sorted) {
            int64_t cp = 0;
            int64_t c_next = (c_len > 0) ? ((cidx32 != nullptr) ? static_cast<int64_t>(cidx32[0]) : cidx64[0]) : -1;
            for (int64_t i = 0; i < nnz; ++i) {
                const int64_t r = (idx32 != nullptr) ? static_cast<int64_t>(idx32[i]) : idx64[i];
                if (r < 0 || r >= n_st) {
                    bounds_ok = false;
                    break;
                }
                const double v = a_data[i];
                const double sq = v * v;
                diag_g[r] += sq;
                if (cp < c_len && i == c_next) {
                    ++cp;
                    c_next = (cp < c_len) ? ((cidx32 != nullptr) ? static_cast<int64_t>(cidx32[cp]) : cidx64[cp]) : -1;
                } else {
                    diag_m[r] += sq;
                }
            }
        } else {
            std::vector<uint8_t> is_c(static_cast<size_t>(nnz), 0);
            for (int64_t j = 0; j < c_len; ++j) {
                const int64_t cj = (cidx32 != nullptr) ? static_cast<int64_t>(cidx32[j]) : cidx64[j];
                if (cj < 0 || cj >= nnz) {
                    bounds_ok = false;
                    break;
                }
                is_c[static_cast<size_t>(cj)] = 1;
            }
            if (bounds_ok) {
                for (int64_t i = 0; i < nnz; ++i) {
                    const int64_t r = (idx32 != nullptr) ? static_cast<int64_t>(idx32[i]) : idx64[i];
                    if (r < 0 || r >= n_st) {
                        bounds_ok = false;
                        break;
                    }
                    const double v = a_data[i];
                    const double sq = v * v;
                    diag_g[r] += sq;
                    if (!is_c[static_cast<size_t>(i)]) {
                        diag_m[r] += sq;
                    }
                }
            }
        }
    }
    Py_END_ALLOW_THREADS
    if (!bounds_ok) {
        PyErr_SetString(PyExc_IndexError, "index out of bounds in aat_diag_and_non_constraint_diag");
        return nullptr;
    }
    Py_RETURN_TRUE;
}

// ============================================================================
// 24. C++17 单遍零分配加权残差 Top-K 小顶堆核（供 _bdr_residual_plateau_stop 使用）
// ============================================================================
static PyObject* py_weighted_residual_topk(PyObject*, PyObject* args) {
    PyObject *obj_vidx = nullptr, *obj_sw = nullptr, *obj_res = nullptr;
    long long k_max_ll = 20;
    if (!PyArg_ParseTuple(args, "OOOL", &obj_vidx, &obj_sw, &obj_res, &k_max_ll)) {
        return nullptr;
    }
    if (k_max_ll <= 0) {
        PyErr_SetString(PyExc_ValueError, "k_max must be positive");
        return nullptr;
    }
    PyBufGuard g_vidx, g_sw, g_res;
    if (!g_vidx.acquire(obj_vidx, PyBUF_C_CONTIGUOUS) ||
        !g_sw.acquire(obj_sw, PyBUF_C_CONTIGUOUS) ||
        !g_res.acquire(obj_res, PyBUF_C_CONTIGUOUS)) {
        return nullptr;
    }
    const int32_t* vidx32 = nullptr;
    const int64_t* vidx64 = nullptr;
    int64_t n_v = 0;
    if (buf_is_1d_int32(g_vidx.view)) {
        vidx32 = static_cast<const int32_t*>(g_vidx.view.buf);
        n_v = static_cast<int64_t>(g_vidx.view.len / 4);
    } else if (buf_is_1d_int64(g_vidx.view)) {
        vidx64 = static_cast<const int64_t*>(g_vidx.view.buf);
        n_v = static_cast<int64_t>(g_vidx.view.len / 8);
    } else {
        PyErr_SetString(PyExc_ValueError, "valid_idx must be 1D contiguous int32 or int64");
        return nullptr;
    }
    if (!buf_is_1d_float64(g_sw.view) || !buf_is_1d_float64(g_res.view)) {
        PyErr_SetString(PyExc_ValueError, "sqrt_w_valid and residual must be 1D float64");
        return nullptr;
    }
    if (static_cast<int64_t>(g_sw.view.len / 8) != n_v) {
        PyErr_SetString(PyExc_ValueError, "sqrt_w_valid length mismatch");
        return nullptr;
    }
    const double* sw = static_cast<const double*>(g_sw.view.buf);
    const double* res = static_cast<const double*>(g_res.view.buf);
    const int64_t res_len = static_cast<int64_t>(g_res.view.len / 8);
    const size_t k_cap = static_cast<size_t>(k_max_ll);

    struct HeapItem {
        double val;
        int64_t row;
    };
    auto min_cmp = [](const HeapItem& a, const HeapItem& b) {
        return a.val > b.val;  // std::push_heap / pop_heap 最小堆（堆顶为最小 val）
    };

    std::vector<HeapItem> heap;
    heap.reserve(k_cap + 1);
    int64_t n_fin = 0;
    double max_u = 0.0;
    bool bounds_ok = true;

    Py_BEGIN_ALLOW_THREADS
    for (int64_t i = 0; i < n_v; ++i) {
        const int64_t row = (vidx32 != nullptr) ? static_cast<int64_t>(vidx32[i]) : vidx64[i];
        if (row < 0 || row >= res_len) {
            bounds_ok = false;
            break;
        }
        const double rv = res[row];
        if (!std::isfinite(rv)) {
            continue;
        }
        ++n_fin;
        const double u = sw[i] * std::abs(rv);
        if (u > max_u) {
            max_u = u;
        }
        if (heap.size() < k_cap) {
            heap.push_back(HeapItem{u, row});
            if (heap.size() == k_cap) {
                std::make_heap(heap.begin(), heap.end(), min_cmp);
            }
        } else if (u > heap.front().val) {
            std::pop_heap(heap.begin(), heap.end(), min_cmp);
            heap.back() = HeapItem{u, row};
            std::push_heap(heap.begin(), heap.end(), min_cmp);
        }
    }
    // 降序排列堆中元素，便于按 n_fin 动态截断为 k_eff = min(k_cap, max(2, n_fin // 4))
    std::sort(heap.begin(), heap.end(), [](const HeapItem& a, const HeapItem& b) {
        return (a.val != b.val) ? (a.val > b.val) : (a.row < b.row);
    });
    Py_END_ALLOW_THREADS

    if (!bounds_ok) {
        PyErr_SetString(PyExc_IndexError, "valid_idx out of bounds in weighted_residual_topk");
        return nullptr;
    }
    const int64_t k_eff = (n_fin < 12) ? 0 : std::min<int64_t>(static_cast<int64_t>(k_cap), std::max<int64_t>(2, n_fin / 4));
    const size_t out_n = std::min<size_t>(heap.size(), static_cast<size_t>(k_eff));
    PyObject* py_list = PyList_New(static_cast<Py_ssize_t>(out_n));
    if (py_list == nullptr) {
        return nullptr;
    }
    for (size_t j = 0; j < out_n; ++j) {
        PyObject* item = PyLong_FromLongLong(static_cast<long long>(heap[j].row));
        if (item == nullptr) {
            Py_DECREF(py_list);
            return nullptr;
        }
        PyList_SET_ITEM(py_list, static_cast<Py_ssize_t>(j), item);
    }
    PyObject* ret = PyTuple_New(3);
    if (ret == nullptr) {
        Py_DECREF(py_list);
        return nullptr;
    }
    PyTuple_SET_ITEM(ret, 0, py_list);
    PyTuple_SET_ITEM(ret, 1, PyFloat_FromDouble(max_u));
    PyTuple_SET_ITEM(ret, 2, PyLong_FromLongLong(static_cast<long long>(n_fin)));
    return ret;
}

// ============================================================================
// 26. C++17 单遍稀疏雅可比数值块散射写入/累加核（零切片分配，替代 np.add.at）
// 支持两种模式：
//   1) 全唯一槽直写：unique_pos=None, dup_pos=None, dup_slots=None，按 unique_slots 直写 target[unique_slots[i]] = values[i]
//   2) 混合唯一+重复槽：依次执行 target[unique_slots[i]] = values[unique_pos[i]] 与 target[dup_slots[j]] += values[dup_pos[j]]
//      重复槽严格按升序下标顺序累加，与 np.add.at 浮点舍入逐位一致。
// ============================================================================
static inline bool bind_1d_int_buf(
    PyObject* obj,
    PyBufGuard& guard,
    const int32_t*& p32,
    const int64_t*& p64,
    int64_t& n_out
) {
    p32 = nullptr;
    p64 = nullptr;
    n_out = 0;
    if (obj == nullptr || obj == Py_None) {
        return true;
    }
    if (!guard.acquire(obj, PyBUF_C_CONTIGUOUS)) {
        return false;
    }
    if (buf_is_1d_int32(guard.view)) {
        p32 = static_cast<const int32_t*>(guard.view.buf);
        n_out = static_cast<int64_t>(guard.view.len / 4);
        return true;
    }
    if (buf_is_1d_int64(guard.view)) {
        p64 = static_cast<const int64_t*>(guard.view.buf);
        n_out = static_cast<int64_t>(guard.view.len / 8);
        return true;
    }
    PyErr_SetString(PyExc_ValueError, "scatter_chunk_to_csr_data expects 1D contiguous int32/int64 index arrays");
    return false;
}

static PyObject* py_scatter_chunk_to_csr_data(PyObject*, PyObject* args) {
    PyObject *obj_target = nullptr, *obj_values = nullptr;
    PyObject *obj_upos = nullptr, *obj_uslots = nullptr;
    PyObject *obj_dpos = nullptr, *obj_dslots = nullptr;
    if (!PyArg_ParseTuple(
            args,
            "OOOOOO",
            &obj_target,
            &obj_values,
            &obj_upos,
            &obj_uslots,
            &obj_dpos,
            &obj_dslots)) {
        return nullptr;
    }
    PyBufGuard g_tgt, g_val, g_upos, g_uslots, g_dpos, g_dslots;
    if (!g_tgt.acquire(obj_target, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) ||
        !g_val.acquire(obj_values, PyBUF_C_CONTIGUOUS)) {
        return nullptr;
    }
    if (!buf_is_1d_float64(g_tgt.view) || !buf_is_1d_float64(g_val.view)) {
        PyErr_SetString(PyExc_ValueError, "target and values must be 1D float64 arrays");
        return nullptr;
    }
    const int32_t *upos32 = nullptr, *uslots32 = nullptr, *dpos32 = nullptr, *dslots32 = nullptr;
    const int64_t *upos64 = nullptr, *uslots64 = nullptr, *dpos64 = nullptr, *dslots64 = nullptr;
    int64_t n_upos = 0, n_uslots = 0, n_dpos = 0, n_dslots = 0;
    if (!bind_1d_int_buf(obj_upos, g_upos, upos32, upos64, n_upos) ||
        !bind_1d_int_buf(obj_uslots, g_uslots, uslots32, uslots64, n_uslots) ||
        !bind_1d_int_buf(obj_dpos, g_dpos, dpos32, dpos64, n_dpos) ||
        !bind_1d_int_buf(obj_dslots, g_dslots, dslots32, dslots64, n_dslots)) {
        return nullptr;
    }
    const bool has_upos = (obj_upos != Py_None);
    const bool has_uslots = (obj_uslots != Py_None);
    const bool has_dpos = (obj_dpos != Py_None);
    const bool has_dslots = (obj_dslots != Py_None);
    const int64_t tgt_len = static_cast<int64_t>(g_tgt.view.len / 8);
    const int64_t val_len = static_cast<int64_t>(g_val.view.len / 8);
    if (has_dpos) {
        if (!has_dslots || n_dpos != n_dslots) {
            PyErr_SetString(PyExc_ValueError, "dup_pos and dup_slots must match in length");
            return nullptr;
        }
    } else if (has_dslots) {
        if (n_dslots != val_len) {
            PyErr_SetString(PyExc_ValueError, "direct dup_slots length must match values length");
            return nullptr;
        }
    }
    if (has_upos) {
        if (!has_uslots || n_upos != n_uslots) {
            PyErr_SetString(PyExc_ValueError, "unique_pos and unique_slots must match in length");
            return nullptr;
        }
    } else if (has_uslots) {
        if (n_uslots != val_len) {
            PyErr_SetString(PyExc_ValueError, "direct unique_slots length must match values length");
            return nullptr;
        }
    }

    double* target = static_cast<double*>(g_tgt.view.buf);
    const double* values = static_cast<const double*>(g_val.view.buf);
    bool bounds_ok = true;

    Py_BEGIN_ALLOW_THREADS
    // 1) 直写模式：unique_pos 为空，直接 target[uslots[i]] = values[i]
    if (!has_upos && has_uslots && n_uslots > 0) {
        if (uslots32 != nullptr) {
            for (int64_t i = 0; i < n_uslots; ++i) {
                const int64_t sl = static_cast<int64_t>(uslots32[i]);
                if (sl < 0 || sl >= tgt_len) {
                    bounds_ok = false;
                    break;
                }
                target[sl] = values[i];
            }
        } else {
            for (int64_t i = 0; i < n_uslots; ++i) {
                const int64_t sl = uslots64[i];
                if (sl < 0 || sl >= tgt_len) {
                    bounds_ok = false;
                    break;
                }
                target[sl] = values[i];
            }
        }
    }
    // 2) 唯一槽索引模式：target[uslots[i]] = values[upos[i]]
    if (bounds_ok && has_upos && n_upos > 0) {
        if (upos32 != nullptr && uslots32 != nullptr) {
            for (int64_t i = 0; i < n_upos; ++i) {
                const int64_t pi = static_cast<int64_t>(upos32[i]);
                const int64_t sl = static_cast<int64_t>(uslots32[i]);
                if (pi < 0 || pi >= val_len || sl < 0 || sl >= tgt_len) {
                    bounds_ok = false;
                    break;
                }
                target[sl] = values[pi];
            }
        } else {
            for (int64_t i = 0; i < n_upos; ++i) {
                const int64_t pi = (upos32 != nullptr) ? static_cast<int64_t>(upos32[i]) : upos64[i];
                const int64_t sl = (uslots32 != nullptr) ? static_cast<int64_t>(uslots32[i]) : uslots64[i];
                if (pi < 0 || pi >= val_len || sl < 0 || sl >= tgt_len) {
                    bounds_ok = false;
                    break;
                }
                target[sl] = values[pi];
            }
        }
    }
    // 3a) 直接顺序累加模式：dup_pos 为空，直接 target[dslots[j]] += values[j]
    if (bounds_ok && !has_dpos && has_dslots && n_dslots > 0) {
        if (dslots32 != nullptr) {
            for (int64_t j = 0; j < n_dslots; ++j) {
                const int64_t sl = static_cast<int64_t>(dslots32[j]);
                if (sl < 0 || sl >= tgt_len) {
                    bounds_ok = false;
                    break;
                }
                target[sl] += values[j];
            }
        } else {
            for (int64_t j = 0; j < n_dslots; ++j) {
                const int64_t sl = dslots64[j];
                if (sl < 0 || sl >= tgt_len) {
                    bounds_ok = false;
                    break;
                }
                target[sl] += values[j];
            }
        }
    }
    // 3b) 重复槽索引顺序累加模式：target[dslots[j]] += values[dpos[j]]
    if (bounds_ok && has_dpos && n_dpos > 0) {
        if (dpos32 != nullptr && dslots32 != nullptr) {
            for (int64_t j = 0; j < n_dpos; ++j) {
                const int64_t pj = static_cast<int64_t>(dpos32[j]);
                const int64_t sl = static_cast<int64_t>(dslots32[j]);
                if (pj < 0 || pj >= val_len || sl < 0 || sl >= tgt_len) {
                    bounds_ok = false;
                    break;
                }
                target[sl] += values[pj];
            }
        } else {
            for (int64_t j = 0; j < n_dpos; ++j) {
                const int64_t pj = (dpos32 != nullptr) ? static_cast<int64_t>(dpos32[j]) : dpos64[j];
                const int64_t sl = (dslots32 != nullptr) ? static_cast<int64_t>(dslots32[j]) : dslots64[j];
                if (pj < 0 || pj >= val_len || sl < 0 || sl >= tgt_len) {
                    bounds_ok = false;
                    break;
                }
                target[sl] += values[pj];
            }
        }
    }
    Py_END_ALLOW_THREADS

    if (!bounds_ok) {
        PyErr_SetString(PyExc_IndexError, "index out of bounds in scatter_chunk_to_csr_data");
        return nullptr;
    }
    Py_RETURN_TRUE;
}

// ============================================================================
// 28. C++17 两遍零冗余 Schweppe-GM 预白化准备核（0-ULP 逐位等价于 np.add.reduceat）
// ============================================================================
static PyObject* py_schweppe_gm_psi(PyObject*, PyObject* args) {
    PyObject *obj_ip = nullptr, *obj_idx = nullptr, *obj_dat = nullptr;
    PyObject *obj_wlev = nullptr, *obj_real = nullptr;
    PyObject *obj_safe_rows = nullptr, *obj_starts = nullptr, *obj_vals = nullptr;
    long long n_cols_ll = 0;
    double min_ext_gate = 0.0;
    if (!PyArg_ParseTuple(
            args, "OOOOOOOOLd",
            &obj_ip, &obj_idx, &obj_dat, &obj_wlev, &obj_real,
            &obj_safe_rows, &obj_starts, &obj_vals, &n_cols_ll, &min_ext_gate)) {
        return nullptr;
    }
    if (n_cols_ll < 0) {
        PyErr_SetString(PyExc_ValueError, "n_cols must be non-negative in schweppe_gm_psi");
        return nullptr;
    }
    PyBufGuard g_ip, g_idx, g_dat, g_wlev, g_real, g_srows, g_starts, g_vals;
    if (!g_ip.acquire(obj_ip, PyBUF_C_CONTIGUOUS) ||
        !g_idx.acquire(obj_idx, PyBUF_C_CONTIGUOUS) ||
        !g_dat.acquire(obj_dat, PyBUF_C_CONTIGUOUS) ||
        !g_wlev.acquire(obj_wlev, PyBUF_C_CONTIGUOUS) ||
        !g_real.acquire(obj_real, PyBUF_C_CONTIGUOUS) ||
        !g_srows.acquire(obj_safe_rows, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) ||
        !g_starts.acquire(obj_starts, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) ||
        !g_vals.acquire(obj_vals, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS)) {
        return nullptr;
    }
    const int32_t* ip32 = nullptr;
    const int64_t* ip64 = nullptr;
    int64_t ip_len = 0;
    if (buf_is_1d_int32(g_ip.view)) {
        ip32 = static_cast<const int32_t*>(g_ip.view.buf);
        ip_len = static_cast<int64_t>(g_ip.view.len / 4);
    } else if (buf_is_1d_int64(g_ip.view)) {
        ip64 = static_cast<const int64_t*>(g_ip.view.buf);
        ip_len = static_cast<int64_t>(g_ip.view.len / 8);
    } else {
        PyErr_SetString(PyExc_ValueError, "h_indptr must be 1D int32/int64");
        return nullptr;
    }
    const int32_t* idx32 = nullptr;
    const int64_t* idx64 = nullptr;
    int64_t idx_len = 0;
    if (buf_is_1d_int32(g_idx.view)) {
        idx32 = static_cast<const int32_t*>(g_idx.view.buf);
        idx_len = static_cast<int64_t>(g_idx.view.len / 4);
    } else if (buf_is_1d_int64(g_idx.view)) {
        idx64 = static_cast<const int64_t*>(g_idx.view.buf);
        idx_len = static_cast<int64_t>(g_idx.view.len / 8);
    } else {
        PyErr_SetString(PyExc_ValueError, "h_indices must be 1D int32/int64");
        return nullptr;
    }
    if (!buf_is_1d_float64(g_dat.view) || !buf_is_1d_float64(g_wlev.view) ||
        !buf_is_1d_bool_or_u8(g_real.view) || !buf_is_1d_int64(g_srows.view) ||
        !buf_is_1d_int64(g_starts.view) || !buf_is_1d_float64(g_vals.view)) {
        PyErr_SetString(PyExc_ValueError, "invalid array dtypes in schweppe_gm_psi");
        return nullptr;
    }
    if (ip_len < 1) {
        PyErr_SetString(PyExc_ValueError, "h_indptr must have length >= 1");
        return nullptr;
    }
    const int64_t m = ip_len - 1;
    const int64_t n_cols = static_cast<int64_t>(n_cols_ll);
    const int64_t dat_len = static_cast<int64_t>(g_dat.view.len / 8);
    const int64_t srows_cap = static_cast<int64_t>(g_srows.view.len / 8);
    const int64_t starts_cap = static_cast<int64_t>(g_starts.view.len / 8);
    const int64_t vals_cap = static_cast<int64_t>(g_vals.view.len / 8);
    if (static_cast<int64_t>(g_wlev.view.len / 8) != m ||
        static_cast<int64_t>(g_real.view.len) != m ||
        srows_cap < m || starts_cap < m) {
        PyErr_SetString(PyExc_ValueError, "output buffer capacity too small in schweppe_gm_psi");
        return nullptr;
    }
    const double* h_dat = static_cast<const double*>(g_dat.view.buf);
    const double* w_lev = static_cast<const double*>(g_wlev.view.buf);
    const uint8_t* real_m = static_cast<const uint8_t*>(g_real.view.buf);
    int64_t* safe_rows_out = static_cast<int64_t*>(g_srows.view.buf);
    int64_t* starts_out = static_cast<int64_t*>(g_starts.view.buf);
    double* vals_out = static_cast<double*>(g_vals.view.buf);

    auto get_ip = [ip32, ip64](int64_t i) noexcept -> int64_t {
        return (ip32 != nullptr) ? static_cast<int64_t>(ip32[i]) : ip64[i];
    };
    auto get_idx = [idx32, idx64](int64_t k) noexcept -> int64_t {
        return (idx32 != nullptr) ? static_cast<int64_t>(idx32[k]) : idx64[k];
    };

    bool bounds_ok = true;
    bool alloc_failed = false;
    int64_t n_safe_rows = 0;
    int64_t n_safe_vals = 0;

    Py_BEGIN_ALLOW_THREADS
    try {
        std::vector<double> col_e(static_cast<size_t>(n_cols), 0.0);
        // Pass 1：按行-非零元顺序累加各列加权能量（与 np.bincount(idx_nnz, weights=wh_sq_e) 0-ULP 逐位一致）
        for (int64_t i = 0; i < m; ++i) {
            const int64_t s = get_ip(i);
            const int64_t e = get_ip(i + 1);
            if (s < 0 || e < s || e > idx_len || e > dat_len) {
                bounds_ok = false;
                break;
            }
            const double wi = w_lev[i];
            if (wi > 0.0) {
                for (int64_t k = s; k < e; ++k) {
                    const int64_t col = get_idx(k);
                    if (col < 0 || col >= n_cols) {
                        bounds_ok = false;
                        break;
                    }
                    const double v = h_dat[k];
                    const double wh2 = wi * (v * v);
                    if (std::isfinite(wh2) && wh2 > 0.0) {
                        col_e[static_cast<size_t>(col)] += wh2;
                    }
                }
                if (!bounds_ok) {
                    break;
                }
            } else {
                for (int64_t k = s; k < e; ++k) {
                    const int64_t col = get_idx(k);
                    if (col < 0 || col >= n_cols) {
                        bounds_ok = false;
                        break;
                    }
                }
                if (!bounds_ok) {
                    break;
                }
            }
        }
        if (bounds_ok) {
            std::vector<double> inv_col_e(static_cast<size_t>(n_cols), 0.0);
            for (int64_t c = 0; c < n_cols; ++c) {
                const double ce = col_e[static_cast<size_t>(c)];
                if (ce > 1.0e-15 && std::isfinite(ce)) {
                    inv_col_e[static_cast<size_t>(c)] = 1.0 / ce;
                }
            }
            // Pass 2：单遍筛选安全行并将每行 (safe_v * safe_v) * inv_c 紧致打包输出，交由 np.add.reduceat 完成 0-ULP 求和
            for (int64_t i = 0; i < m; ++i) {
                if (real_m[i] == 0) {
                    continue;
                }
                const int64_t s = get_ip(i);
                const int64_t e = get_ip(i + 1);
                const int64_t rlen = e - s;
                if (rlen < 2) {
                    continue;
                }
                const double wi = w_lev[i];
                bool bad_bridge = false;
                for (int64_t k = s; k < e; ++k) {
                    const int64_t col = get_idx(k);
                    double wh2 = 0.0;
                    if (wi > 0.0) {
                        const double v_raw = h_dat[k];
                        const double tmp = wi * (v_raw * v_raw);
                        if (std::isfinite(tmp) && tmp > 0.0) {
                            wh2 = tmp;
                        }
                    }
                    const double ext = col_e[static_cast<size_t>(col)] - wh2;
                    if (!std::isfinite(ext) || ext < min_ext_gate) {
                        bad_bridge = true;
                        break;
                    }
                }
                if (bad_bridge) {
                    continue;
                }
                if (n_safe_vals + rlen > vals_cap) {
                    bounds_ok = false;
                    break;
                }
                safe_rows_out[n_safe_rows] = i;
                starts_out[n_safe_rows] = n_safe_vals;
                ++n_safe_rows;
                for (int64_t k = s; k < e; ++k) {
                    const int64_t col = get_idx(k);
                    const double inv_c = inv_col_e[static_cast<size_t>(col)];
                    if (inv_c > 0.0) {
                        const double v_raw = h_dat[k];
                        vals_out[n_safe_vals++] = (v_raw * v_raw) * inv_c;
                    } else {
                        vals_out[n_safe_vals++] = 0.0;
                    }
                }
            }
        }
    } catch (const std::bad_alloc&) {
        alloc_failed = true;
    }
    Py_END_ALLOW_THREADS

    if (alloc_failed) {
        return PyErr_NoMemory();
    }
    if (!bounds_ok) {
        PyErr_SetString(PyExc_IndexError, "index out of bounds in schweppe_gm_psi");
        return nullptr;
    }
    return Py_BuildValue("(LL)", static_cast<long long>(n_safe_rows), static_cast<long long>(n_safe_vals));
}

// ============================================================================
// 29. C++17 单遍盒约束钉住行清零与非约束自由列对角累加核
// ============================================================================
static PyObject* py_mask_pin_csc_and_free_diag(PyObject*, PyObject* args) {
    PyObject *obj_ip = nullptr, *obj_idx = nullptr, *obj_dat = nullptr;
    PyObject *obj_pin = nullptr, *obj_cm = nullptr, *obj_out = nullptr, *obj_fdiag = nullptr;
    if (!PyArg_ParseTuple(
            args, "OOOOOOO",
            &obj_ip, &obj_idx, &obj_dat, &obj_pin, &obj_cm, &obj_out, &obj_fdiag)) {
        return nullptr;
    }
    PyBufGuard g_ip, g_idx, g_dat, g_pin, g_cm, g_out, g_fdiag;
    if (!g_ip.acquire(obj_ip, PyBUF_C_CONTIGUOUS) ||
        !g_idx.acquire(obj_idx, PyBUF_C_CONTIGUOUS) ||
        !g_dat.acquire(obj_dat, PyBUF_C_CONTIGUOUS) ||
        !g_pin.acquire(obj_pin, PyBUF_C_CONTIGUOUS) ||
        !g_out.acquire(obj_out, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS)) {
        return nullptr;
    }
    const bool want_diag = (obj_cm != Py_None && obj_fdiag != Py_None);
    if (want_diag) {
        if (!g_cm.acquire(obj_cm, PyBUF_C_CONTIGUOUS) ||
            !g_fdiag.acquire(obj_fdiag, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS)) {
            return nullptr;
        }
    }
    const int32_t* ip32 = nullptr;
    const int64_t* ip64 = nullptr;
    int64_t ip_len = 0;
    if (buf_is_1d_int32(g_ip.view)) {
        ip32 = static_cast<const int32_t*>(g_ip.view.buf);
        ip_len = static_cast<int64_t>(g_ip.view.len / 4);
    } else if (buf_is_1d_int64(g_ip.view)) {
        ip64 = static_cast<const int64_t*>(g_ip.view.buf);
        ip_len = static_cast<int64_t>(g_ip.view.len / 8);
    } else {
        PyErr_SetString(PyExc_ValueError, "a_indptr must be 1D int32/int64");
        return nullptr;
    }
    const int32_t* idx32 = nullptr;
    const int64_t* idx64 = nullptr;
    int64_t idx_len = 0;
    if (buf_is_1d_int32(g_idx.view)) {
        idx32 = static_cast<const int32_t*>(g_idx.view.buf);
        idx_len = static_cast<int64_t>(g_idx.view.len / 4);
    } else if (buf_is_1d_int64(g_idx.view)) {
        idx64 = static_cast<const int64_t*>(g_idx.view.buf);
        idx_len = static_cast<int64_t>(g_idx.view.len / 8);
    } else {
        PyErr_SetString(PyExc_ValueError, "a_indices must be 1D int32/int64");
        return nullptr;
    }
    if (!buf_is_1d_float64(g_dat.view) || !buf_is_1d_bool_or_u8(g_pin.view) ||
        !buf_is_1d_float64(g_out.view)) {
        PyErr_SetString(PyExc_ValueError, "invalid array dtypes in mask_pin_csc_and_free_diag");
        return nullptr;
    }
    if (ip_len < 1) {
        PyErr_SetString(PyExc_ValueError, "a_indptr must have length >= 1");
        return nullptr;
    }
    const int64_t n_cols = ip_len - 1;
    const int64_t n_state = static_cast<int64_t>(g_pin.view.len);
    const int64_t dat_len = static_cast<int64_t>(g_dat.view.len / 8);
    const int64_t out_len = static_cast<int64_t>(g_out.view.len / 8);
    const double* a_dat = static_cast<const double*>(g_dat.view.buf);
    const uint8_t* pin_mask = static_cast<const uint8_t*>(g_pin.view.buf);
    double* out_dat = static_cast<double*>(g_out.view.buf);

    const uint8_t* cm_mask = nullptr;
    double* fdiag = nullptr;
    if (want_diag) {
        if (!buf_is_1d_bool_or_u8(g_cm.view) || !buf_is_1d_float64(g_fdiag.view)) {
            PyErr_SetString(PyExc_ValueError, "invalid cm_mask/free_diag dtype");
            return nullptr;
        }
        if (static_cast<int64_t>(g_cm.view.len) != n_cols ||
            static_cast<int64_t>(g_fdiag.view.len / 8) != n_state) {
            PyErr_SetString(PyExc_ValueError, "cm_mask or free_diag length mismatch");
            return nullptr;
        }
        cm_mask = static_cast<const uint8_t*>(g_cm.view.buf);
        fdiag = static_cast<double*>(g_fdiag.view.buf);
    }

    auto get_ip = [ip32, ip64](int64_t i) noexcept -> int64_t {
        return (ip32 != nullptr) ? static_cast<int64_t>(ip32[i]) : ip64[i];
    };
    auto get_idx = [idx32, idx64](int64_t k) noexcept -> int64_t {
        return (idx32 != nullptr) ? static_cast<int64_t>(idx32[k]) : idx64[k];
    };

    const int64_t nnz_total = get_ip(n_cols);
    if (nnz_total < 0 || nnz_total > idx_len || nnz_total > dat_len || nnz_total > out_len) {
        PyErr_SetString(PyExc_IndexError, "nnz out of bounds in mask_pin_csc_and_free_diag");
        return nullptr;
    }

    bool bounds_ok = true;
    bool has_non_c = false;

    Py_BEGIN_ALLOW_THREADS
    if (want_diag) {
        std::fill_n(fdiag, static_cast<size_t>(n_state), 0.0);
        for (int64_t c = 0; c < n_cols; ++c) {
            const int64_t s = get_ip(c);
            const int64_t e = get_ip(c + 1);
            if (s < 0 || e < s || e > nnz_total) {
                bounds_ok = false;
                break;
            }
            const bool is_non_c = (cm_mask[c] == 0);
            if (is_non_c) {
                if (e > s) {
                    has_non_c = true;
                }
                for (int64_t k = s; k < e; ++k) {
                    const int64_t r = get_idx(k);
                    if (r < 0 || r >= n_state) {
                        bounds_ok = false;
                        break;
                    }
                    const double v = (pin_mask[r] != 0) ? 0.0 : a_dat[k];
                    out_dat[k] = v;
                    fdiag[r] += v * v;
                }
            } else {
                for (int64_t k = s; k < e; ++k) {
                    const int64_t r = get_idx(k);
                    if (r < 0 || r >= n_state) {
                        bounds_ok = false;
                        break;
                    }
                    out_dat[k] = (pin_mask[r] != 0) ? 0.0 : a_dat[k];
                }
            }
            if (!bounds_ok) {
                break;
            }
        }
    } else {
        for (int64_t k = 0; k < nnz_total; ++k) {
            const int64_t r = get_idx(k);
            if (r < 0 || r >= n_state) {
                bounds_ok = false;
                break;
            }
            out_dat[k] = (pin_mask[r] != 0) ? 0.0 : a_dat[k];
        }
    }
    Py_END_ALLOW_THREADS

    if (!bounds_ok) {
        PyErr_SetString(PyExc_IndexError, "row index out of bounds in mask_pin_csc_and_free_diag");
        return nullptr;
    }
    return PyBool_FromLong(has_non_c ? 1L : 0L);
}

// ============================================================================
// 26. C++17 无 GIL 舒尔补分片二维散射累加与加权行累加核（0-ULP 替代 np.add.at）
// ============================================================================
static inline bool buf_is_2d_float64_strided(const Py_buffer& buf) noexcept {
    if (buf.ndim != 2 || buf.itemsize != 8 || buf.shape == nullptr || buf.strides == nullptr) {
        return false;
    }
    if ((buf.strides[0] % 8) != 0 || (buf.strides[1] % 8) != 0) {
        return false;
    }
    const char* f = strip_format_endian(buf.format);
    return f[0] == 'd' && f[1] == '\0';
}

static PyObject* py_scatter_2d_f_add(PyObject*, PyObject* args) {
    PyObject *obj_b = nullptr, *obj_r = nullptr, *obj_c = nullptr, *obj_v = nullptr;
    if (!PyArg_ParseTuple(args, "OOOO", &obj_b, &obj_r, &obj_c, &obj_v)) {
        return nullptr;
    }
    PyBufGuard g_b, g_r, g_c, g_v;
    if (!g_b.acquire(obj_b, PyBUF_WRITABLE | PyBUF_STRIDES) ||
        !g_r.acquire(obj_r, PyBUF_C_CONTIGUOUS) ||
        !g_c.acquire(obj_c, PyBUF_C_CONTIGUOUS) ||
        !g_v.acquire(obj_v, PyBUF_C_CONTIGUOUS)) {
        return nullptr;
    }
    if (!buf_is_2d_float64_strided(g_b.view) ||
        !buf_is_1d_signed_int_32_or_64(g_r.view) ||
        !buf_is_1d_signed_int_32_or_64(g_c.view) ||
        !buf_is_1d_float64(g_v.view)) {
        PyErr_SetString(PyExc_ValueError, "invalid dtype/ndim in scatter_2d_f_add");
        return nullptr;
    }
    const int64_t n_rows = static_cast<int64_t>(g_b.view.shape[0]);
    const int64_t n_cols = static_cast<int64_t>(g_b.view.shape[1]);
    const int64_t s0 = static_cast<int64_t>(g_b.view.strides[0] / 8);
    const int64_t s1 = static_cast<int64_t>(g_b.view.strides[1] / 8);
    const int64_t m = static_cast<int64_t>(g_v.view.len / 8);
    const bool r_is32 = buf_is_1d_int32(g_r.view);
    const bool c_is32 = buf_is_1d_int32(g_c.view);
    const int64_t r_len = static_cast<int64_t>(g_r.view.len / (r_is32 ? 4 : 8));
    const int64_t c_len = static_cast<int64_t>(g_c.view.len / (c_is32 ? 4 : 8));
    if (r_len != m || c_len != m) {
        PyErr_SetString(PyExc_ValueError, "length mismatch in scatter_2d_f_add");
        return nullptr;
    }
    if (m == 0) {
        Py_RETURN_TRUE;
    }
    const int32_t* r32 = r_is32 ? static_cast<const int32_t*>(g_r.view.buf) : nullptr;
    const int64_t* r64 = r_is32 ? nullptr : static_cast<const int64_t*>(g_r.view.buf);
    const int32_t* c32 = c_is32 ? static_cast<const int32_t*>(g_c.view.buf) : nullptr;
    const int64_t* c64 = c_is32 ? nullptr : static_cast<const int64_t*>(g_c.view.buf);
    auto get_r = [r32, r64](int64_t k) noexcept -> int64_t {
        return (r32 != nullptr) ? static_cast<int64_t>(r32[k]) : r64[k];
    };
    auto get_c = [c32, c64](int64_t k) noexcept -> int64_t {
        return (c32 != nullptr) ? static_cast<int64_t>(c32[k]) : c64[k];
    };
    double* b_ptr = static_cast<double*>(g_b.view.buf);
    const double* v_ptr = static_cast<const double*>(g_v.view.buf);

    // 预校验下标越界，确保出错时不污染 B_pack
    for (int64_t k = 0; k < m; ++k) {
        const int64_t r = get_r(k);
        const int64_t c = get_c(k);
        if (r < 0 || r >= n_rows || c < 0 || c >= n_cols) {
            PyErr_SetString(PyExc_IndexError, "index out of bounds in scatter_2d_f_add");
            return nullptr;
        }
    }

    Py_BEGIN_ALLOW_THREADS
    for (int64_t k = 0; k < m; ++k) {
        const int64_t r = get_r(k);
        const int64_t c = get_c(k);
        b_ptr[r * s0 + c * s1] += v_ptr[k];
    }
    Py_END_ALLOW_THREADS
    Py_RETURN_TRUE;
}

static PyObject* py_scatter_weighted_rows_add(PyObject*, PyObject* args) {
    PyObject *obj_u = nullptr, *obj_y = nullptr;
    PyObject *obj_dst = nullptr, *obj_src = nullptr, *obj_w = nullptr;
    if (!PyArg_ParseTuple(args, "OOOOO", &obj_u, &obj_y, &obj_dst, &obj_src, &obj_w)) {
        return nullptr;
    }
    PyBufGuard g_u, g_y, g_dst, g_src, g_w;
    if (!g_u.acquire(obj_u, PyBUF_WRITABLE | PyBUF_STRIDES) ||
        !g_y.acquire(obj_y, PyBUF_STRIDES) ||
        !g_dst.acquire(obj_dst, PyBUF_C_CONTIGUOUS) ||
        !g_src.acquire(obj_src, PyBUF_C_CONTIGUOUS) ||
        !g_w.acquire(obj_w, PyBUF_C_CONTIGUOUS)) {
        return nullptr;
    }
    if (!buf_is_2d_float64_strided(g_u.view) ||
        !buf_is_2d_float64_strided(g_y.view) ||
        !buf_is_1d_signed_int_32_or_64(g_dst.view) ||
        !buf_is_1d_signed_int_32_or_64(g_src.view) ||
        !buf_is_1d_float64(g_w.view)) {
        PyErr_SetString(PyExc_ValueError, "invalid dtype/ndim in scatter_weighted_rows_add");
        return nullptr;
    }
    const int64_t n_u = static_cast<int64_t>(g_u.view.shape[0]);
    const int64_t kp = static_cast<int64_t>(g_u.view.shape[1]);
    const int64_t n_s = static_cast<int64_t>(g_y.view.shape[0]);
    if (static_cast<int64_t>(g_y.view.shape[1]) != kp) {
        PyErr_SetString(PyExc_ValueError, "column count mismatch in scatter_weighted_rows_add");
        return nullptr;
    }
    const int64_t m = static_cast<int64_t>(g_w.view.len / 8);
    const bool dst_is32 = buf_is_1d_int32(g_dst.view);
    const bool src_is32 = buf_is_1d_int32(g_src.view);
    const int64_t dst_len = static_cast<int64_t>(g_dst.view.len / (dst_is32 ? 4 : 8));
    const int64_t src_len = static_cast<int64_t>(g_src.view.len / (src_is32 ? 4 : 8));
    if (dst_len != m || src_len != m) {
        PyErr_SetString(PyExc_ValueError, "length mismatch in scatter_weighted_rows_add");
        return nullptr;
    }
    if (m == 0 || kp == 0) {
        Py_RETURN_TRUE;
    }
    const int32_t* d32 = dst_is32 ? static_cast<const int32_t*>(g_dst.view.buf) : nullptr;
    const int64_t* d64 = dst_is32 ? nullptr : static_cast<const int64_t*>(g_dst.view.buf);
    const int32_t* s32 = src_is32 ? static_cast<const int32_t*>(g_src.view.buf) : nullptr;
    const int64_t* s64 = src_is32 ? nullptr : static_cast<const int64_t*>(g_src.view.buf);
    auto get_dst = [d32, d64](int64_t k) noexcept -> int64_t {
        return (d32 != nullptr) ? static_cast<int64_t>(d32[k]) : d64[k];
    };
    auto get_src = [s32, s64](int64_t k) noexcept -> int64_t {
        return (s32 != nullptr) ? static_cast<int64_t>(s32[k]) : s64[k];
    };

    for (int64_t k = 0; k < m; ++k) {
        const int64_t dr = get_dst(k);
        const int64_t sr = get_src(k);
        if (dr < 0 || dr >= n_u || sr < 0 || sr >= n_s) {
            PyErr_SetString(PyExc_IndexError, "row index out of bounds in scatter_weighted_rows_add");
            return nullptr;
        }
    }

    double* u_ptr = static_cast<double*>(g_u.view.buf);
    const double* y_ptr = static_cast<const double*>(g_y.view.buf);
    const double* w_ptr = static_cast<const double*>(g_w.view.buf);
    const int64_t u_s0 = static_cast<int64_t>(g_u.view.strides[0] / 8);
    const int64_t u_s1 = static_cast<int64_t>(g_u.view.strides[1] / 8);
    const int64_t y_s0 = static_cast<int64_t>(g_y.view.strides[0] / 8);
    const int64_t y_s1 = static_cast<int64_t>(g_y.view.strides[1] / 8);

    Py_BEGIN_ALLOW_THREADS
    if (u_s1 == 1 && y_s1 == 1) {
        // 两侧均行连续：按 k=0..m-1 顺序行累加，与 np.add.at 逐位等价
        for (int64_t k = 0; k < m; ++k) {
            const double w = w_ptr[k];
            double* u_row = u_ptr + get_dst(k) * u_s0;
            const double* y_row = y_ptr + get_src(k) * y_s0;
            for (int64_t c = 0; c < kp; ++c) {
                const double prod = w * y_row[c];
                u_row[c] += prod;
            }
        }
    } else if (u_s1 == 1) {
        // U 行连续、Y 为 Fortran 列连续或任意步长
        for (int64_t k = 0; k < m; ++k) {
            const double w = w_ptr[k];
            double* u_row = u_ptr + get_dst(k) * u_s0;
            const double* y_row = y_ptr + get_src(k) * y_s0;
            for (int64_t c = 0; c < kp; ++c) {
                const double prod = w * y_row[c * y_s1];
                u_row[c] += prod;
            }
        }
    } else {
        for (int64_t k = 0; k < m; ++k) {
            const double w = w_ptr[k];
            double* u_row = u_ptr + get_dst(k) * u_s0;
            const double* y_row = y_ptr + get_src(k) * y_s0;
            for (int64_t c = 0; c < kp; ++c) {
                const double prod = w * y_row[c * y_s1];
                u_row[c * u_s1] += prod;
            }
        }
    }
    Py_END_ALLOW_THREADS
    Py_RETURN_TRUE;
}

// ============================================================================
// 27. C++17 无 GIL 多能分域一致阻尼度量单遍核（0-ULP 替代 Python 分块循环与万次 np.median）
// ============================================================================
static inline bool positive_median_gt_1e6(
    const double* arr,
    int64_t s,
    int64_t e,
    std::vector<double>& scratch,
    double& med_out
) {
    scratch.clear();
    for (int64_t i = s; i < e; ++i) {
        const double v = arr[i];
        if (v > 1.0e-6) {
            scratch.push_back(v);
        }
    }
    const size_t m = scratch.size();
    if (m == 0) {
        med_out = 0.0;
        return false;
    }
    const size_t mid = m / 2;
    std::nth_element(scratch.begin(), scratch.begin() + static_cast<std::ptrdiff_t>(mid), scratch.end());
    const double hi = scratch[mid];
    if ((m & 1U) != 0U) {
        med_out = hi;
    } else {
        double lo = scratch[0];
        for (size_t i = 1; i < mid; ++i) {
            if (scratch[i] > lo) {
                lo = scratch[i];
            }
        }
        med_out = 0.5 * (lo + hi);
    }
    return true;
}

static PyObject* py_me_domain_consistent_damp_diag(PyObject*, PyObject* args) {
    PyObject *obj_dm = nullptr, *obj_dg = nullptr;
    PyObject *obj_ps = nullptr, *obj_pe = nullptr;
    PyObject *obj_bs = nullptr, *obj_be = nullptr;
    PyObject *obj_bo = nullptr, *obj_bp = nullptr;
    PyObject *obj_out = nullptr, *obj_pm = nullptr, *obj_ph = nullptr;
    if (!PyArg_ParseTuple(
            args, "OOOOOOOOOOO",
            &obj_dm, &obj_dg,
            &obj_ps, &obj_pe,
            &obj_bs, &obj_be, &obj_bo, &obj_bp,
            &obj_out, &obj_pm, &obj_ph)) {
        return nullptr;
    }
    PyBufGuard g_dm, g_dg, g_ps, g_pe, g_bs, g_be, g_bo, g_bp, g_out, g_pm, g_ph;
    if (!g_dm.acquire(obj_dm, PyBUF_C_CONTIGUOUS) ||
        !g_dg.acquire(obj_dg, PyBUF_C_CONTIGUOUS) ||
        !g_ps.acquire(obj_ps, PyBUF_C_CONTIGUOUS) ||
        !g_pe.acquire(obj_pe, PyBUF_C_CONTIGUOUS) ||
        !g_bs.acquire(obj_bs, PyBUF_C_CONTIGUOUS) ||
        !g_be.acquire(obj_be, PyBUF_C_CONTIGUOUS) ||
        !g_bo.acquire(obj_bo, PyBUF_C_CONTIGUOUS) ||
        !g_bp.acquire(obj_bp, PyBUF_C_CONTIGUOUS) ||
        !g_out.acquire(obj_out, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) ||
        !g_pm.acquire(obj_pm, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) ||
        !g_ph.acquire(obj_ph, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS)) {
        return nullptr;
    }
    if (!buf_is_1d_float64(g_dm.view) || !buf_is_1d_float64(g_dg.view) ||
        !buf_is_1d_float64(g_out.view) || !buf_is_1d_float64(g_pm.view) ||
        !buf_is_1d_int32(g_ps.view) || !buf_is_1d_int32(g_pe.view) ||
        !buf_is_1d_int32(g_bs.view) || !buf_is_1d_int32(g_be.view) ||
        !buf_is_1d_int32(g_bo.view) || !buf_is_1d_int32(g_bp.view) ||
        !buf_is_1d_bool_or_u8(g_ph.view)) {
        PyErr_SetString(PyExc_ValueError, "invalid dtype in me_domain_consistent_damp_diag");
        return nullptr;
    }
    const int64_t n = static_cast<int64_t>(g_dm.view.len / 8);
    const int64_t n_pot = static_cast<int64_t>(g_ps.view.len / 4);
    const int64_t n_blk = static_cast<int64_t>(g_bs.view.len / 4);
    if (static_cast<int64_t>(g_dg.view.len / 8) != n ||
        static_cast<int64_t>(g_out.view.len / 8) != n ||
        static_cast<int64_t>(g_pe.view.len / 4) != n_pot ||
        static_cast<int64_t>(g_pm.view.len / 8) != n_pot ||
        static_cast<int64_t>(g_ph.view.len) != n_pot ||
        static_cast<int64_t>(g_be.view.len / 4) != n_blk ||
        static_cast<int64_t>(g_bo.view.len / 4) != n_blk ||
        static_cast<int64_t>(g_bp.view.len / 4) != n_blk) {
        PyErr_SetString(PyExc_ValueError, "length mismatch in me_domain_consistent_damp_diag");
        return nullptr;
    }

    const double* dm = static_cast<const double*>(g_dm.view.buf);
    const double* dg = static_cast<const double*>(g_dg.view.buf);
    const int32_t* ps = static_cast<const int32_t*>(g_ps.view.buf);
    const int32_t* pe = static_cast<const int32_t*>(g_pe.view.buf);
    const int32_t* bs = static_cast<const int32_t*>(g_bs.view.buf);
    const int32_t* be = static_cast<const int32_t*>(g_be.view.buf);
    const int32_t* bo = static_cast<const int32_t*>(g_bo.view.buf);
    const int32_t* bp = static_cast<const int32_t*>(g_bp.view.buf);
    double* out = static_cast<double*>(g_out.view.buf);
    double* pot_med = static_cast<double*>(g_pm.view.buf);
    uint8_t* pot_has = static_cast<uint8_t*>(g_ph.view.buf);

    for (int64_t p = 0; p < n_pot; ++p) {
        if (ps[p] < 0 || pe[p] < ps[p] || pe[p] > n) {
            PyErr_SetString(PyExc_IndexError, "pot slice out of bounds in me_domain_consistent_damp_diag");
            return nullptr;
        }
    }
    for (int64_t b = 0; b < n_blk; ++b) {
        if (bs[b] < 0 || be[b] < bs[b] || be[b] > n ||
            bo[b] < -1 || bo[b] >= n_pot || bp[b] < -1 || bp[b] >= n_pot) {
            PyErr_SetString(PyExc_IndexError, "block slice/owner out of bounds in me_domain_consistent_damp_diag");
            return nullptr;
        }
    }

    bool alloc_ok = true;
    Py_BEGIN_ALLOW_THREADS
    try {
        for (int64_t i = 0; i < n; ++i) {
            const double a = dm[i];
            const double b = 1.0e-8 * dg[i];
            out[i] = (std::isnan(a) || std::isnan(b)) ? (a + b) : ((a >= b) ? a : b);
        }
        std::vector<double> scratch;
        int64_t max_span = 0;
        for (int64_t p = 0; p < n_pot; ++p) {
            const int64_t sp = static_cast<int64_t>(pe[p]) - static_cast<int64_t>(ps[p]);
            if (sp > max_span) max_span = sp;
        }
        for (int64_t b = 0; b < n_blk; ++b) {
            const int64_t sp = static_cast<int64_t>(be[b]) - static_cast<int64_t>(bs[b]);
            if (sp > max_span) max_span = sp;
        }
        scratch.reserve(static_cast<size_t>(max_span));

        for (int64_t p = 0; p < n_pot; ++p) {
            double mv = 0.0;
            const bool hp = positive_median_gt_1e6(dm, ps[p], pe[p], scratch, mv);
            pot_med[p] = mv;
            pot_has[p] = hp ? 1U : 0U;
        }

        for (int64_t b = 0; b < n_blk; ++b) {
            const int64_t s = bs[b];
            const int64_t e = be[b];
            if (e <= s) continue;
            const int32_t self_p = bp[b];
            double med_b = 0.0;
            bool has_pos = false;
            if (self_p >= 0) {
                has_pos = (pot_has[self_p] != 0U);
                med_b = pot_med[self_p];
            } else {
                has_pos = positive_median_gt_1e6(dm, s, e, scratch, med_b);
            }
            if (has_pos) {
                const double rel_thr = (1.0e-3 * med_b > 1.0e-6) ? (1.0e-3 * med_b) : 1.0e-6;
                const double flr_cap = 0.25 * med_b;
                for (int64_t i = s; i < e; ++i) {
                    const double dmi = dm[i];
                    const double dgi = dg[i];
                    if (!(dgi > 1.0e-12)) continue;
                    bool is_blind = (dmi <= 1.0e-6);
                    if (!is_blind && dmi < rel_thr) {
                        const double dm_c = (dmi > 1.0e-15) ? dmi : 1.0e-15;
                        if (dgi > 10.0 * dm_c) {
                            is_blind = true;
                        }
                    }
                    if (is_blind) {
                        const double d_flr = (flr_cap < dgi) ? flr_cap : dgi;
                        const double cur = out[i];
                        out[i] = (std::isnan(cur) || std::isnan(d_flr)) ? (cur + d_flr) : ((d_flr > cur) ? d_flr : cur);
                    }
                }
            } else {
                const int32_t own_p = bo[b];
                const bool has_ref = (own_p >= 0 && pot_has[own_p] != 0U);
                const double ref_cap = has_ref ? (0.25 * pot_med[own_p]) : 0.0;
                for (int64_t i = s; i < e; ++i) {
                    const double dmi = dm[i];
                    const double dgi = dg[i];
                    if (dmi <= 1.0e-6 && dgi > 1.0e-12) {
                        if (has_ref) {
                            const double d_flr = (ref_cap < dgi) ? ref_cap : dgi;
                            const double cur = out[i];
                            out[i] = (std::isnan(cur) || std::isnan(d_flr)) ? (cur + d_flr) : ((d_flr > cur) ? d_flr : cur);
                        } else {
                            out[i] = dgi;
                        }
                    }
                }
            }
        }
    } catch (const std::bad_alloc&) {
        alloc_ok = false;
    }
    Py_END_ALLOW_THREADS

    if (!alloc_ok) {
        PyErr_NoMemory();
        return nullptr;
    }
    Py_RETURN_TRUE;
}

// ============================================================================
// 28. C++17 单遍无分配流体本构流形精确回拉核（含可选盒约束原位钳位）
// ============================================================================
static PyObject* py_retract_pipe_flows_exact(PyObject*, PyObject* args) {
    PyObject *obj_pot = nullptr, *obj_ei = nullptr, *obj_ej = nullptr, *obj_c2 = nullptr;
    double q_s = 0.0;
    PyObject *obj_lo = nullptr, *obj_hi = nullptr, *obj_out = nullptr;
    if (!PyArg_ParseTuple(
            args, "OOOOdOOO",
            &obj_pot, &obj_ei, &obj_ej, &obj_c2, &q_s, &obj_lo, &obj_hi, &obj_out)) {
        return nullptr;
    }
    PyBufGuard g_pot, g_ei, g_ej, g_c2, g_lo, g_hi, g_out;
    const bool has_bounds = (obj_lo != Py_None && obj_hi != Py_None);
    if (!g_pot.acquire(obj_pot, PyBUF_C_CONTIGUOUS) ||
        !g_ei.acquire(obj_ei, PyBUF_C_CONTIGUOUS) ||
        !g_ej.acquire(obj_ej, PyBUF_C_CONTIGUOUS) ||
        !g_c2.acquire(obj_c2, PyBUF_C_CONTIGUOUS) ||
        !g_out.acquire(obj_out, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) ||
        (has_bounds && (!g_lo.acquire(obj_lo, PyBUF_C_CONTIGUOUS) || !g_hi.acquire(obj_hi, PyBUF_C_CONTIGUOUS)))) {
        return nullptr;
    }
    if (!buf_is_1d_float64(g_pot.view) || !buf_is_1d_float64(g_c2.view) || !buf_is_1d_float64(g_out.view) ||
        !buf_is_1d_signed_int_32_or_64(g_ei.view) || !buf_is_1d_signed_int_32_or_64(g_ej.view) ||
        (has_bounds && (!buf_is_1d_float64(g_lo.view) || !buf_is_1d_float64(g_hi.view)))) {
        PyErr_SetString(PyExc_ValueError, "invalid dtype in retract_pipe_flows_exact");
        return nullptr;
    }
    const int64_t n_pot = static_cast<int64_t>(g_pot.view.len / 8);
    const int64_t m = static_cast<int64_t>(g_c2.view.len / 8);
    const bool ei32_flag = buf_is_1d_int32(g_ei.view);
    const bool ej32_flag = buf_is_1d_int32(g_ej.view);
    const int64_t ei_len = static_cast<int64_t>(g_ei.view.len / (ei32_flag ? 4 : 8));
    const int64_t ej_len = static_cast<int64_t>(g_ej.view.len / (ej32_flag ? 4 : 8));
    if (ei_len != m || ej_len != m || static_cast<int64_t>(g_out.view.len / 8) != m ||
        (has_bounds && (static_cast<int64_t>(g_lo.view.len / 8) != m || static_cast<int64_t>(g_hi.view.len / 8) != m))) {
        PyErr_SetString(PyExc_ValueError, "length mismatch in retract_pipe_flows_exact");
        return nullptr;
    }
    const int32_t* ei32 = ei32_flag ? static_cast<const int32_t*>(g_ei.view.buf) : nullptr;
    const int64_t* ei64 = ei32_flag ? nullptr : static_cast<const int64_t*>(g_ei.view.buf);
    const int32_t* ej32 = ej32_flag ? static_cast<const int32_t*>(g_ej.view.buf) : nullptr;
    const int64_t* ej64 = ej32_flag ? nullptr : static_cast<const int64_t*>(g_ej.view.buf);
    auto get_ei = [ei32, ei64](int64_t k) noexcept -> int64_t {
        return (ei32 != nullptr) ? static_cast<int64_t>(ei32[k]) : ei64[k];
    };
    auto get_ej = [ej32, ej64](int64_t k) noexcept -> int64_t {
        return (ej32 != nullptr) ? static_cast<int64_t>(ej32[k]) : ej64[k];
    };
    for (int64_t k = 0; k < m; ++k) {
        const int64_t i = get_ei(k);
        const int64_t j = get_ej(k);
        if (i < 0 || i >= n_pot || j < 0 || j >= n_pot) {
            PyErr_SetString(PyExc_IndexError, "node index out of bounds in retract_pipe_flows_exact");
            return nullptr;
        }
    }
    const double* pot = static_cast<const double*>(g_pot.view.buf);
    const double* c2 = static_cast<const double*>(g_c2.view.buf);
    const double* lo = has_bounds ? static_cast<const double*>(g_lo.view.buf) : nullptr;
    const double* hi = has_bounds ? static_cast<const double*>(g_hi.view.buf) : nullptr;
    double* out = static_cast<double*>(g_out.view.buf);
    const double qs2 = q_s * q_s;

    Py_BEGIN_ALLOW_THREADS
    for (int64_t k = 0; k < m; ++k) {
        const double u = c2[k] * (pot[get_ei(k)] - pot[get_ej(k)]);
        const double hyp = std::hypot(qs2, 2.0 * u);
        const double den_raw = qs2 + hyp;
        const double denom = (den_raw > 1.0e-300) ? den_raw : 1.0e-300;
        const double q_sq = (2.0 * u * u) / denom;
        const double q_mag = std::sqrt((q_sq > 0.0) ? q_sq : 0.0);
        double qv = std::isnan(u) ? u : ((u > 0.0) ? q_mag : ((u < 0.0) ? -q_mag : 0.0));
        if (has_bounds) {
            const double lv = lo[k];
            const double hv = hi[k];
            if (std::isnan(qv) || std::isnan(lv) || std::isnan(hv)) {
                qv = std::numeric_limits<double>::quiet_NaN();
            } else {
                if (qv < lv) qv = lv;
                if (qv > hv) qv = hv;
            }
        }
        out[k] = qv;
    }
    Py_END_ALLOW_THREADS
    Py_RETURN_TRUE;
}

// ============================================================================
// 29. C++17 单遍无分配 AC 支路/变压器复电流评估核（0-ULP，交由 np.abs 取模）
// ============================================================================
static PyObject* py_eval_ac_branch_current_complex(PyObject*, PyObject* args) {
    PyObject *obj_own = nullptr, *obj_other = nullptr, *obj_third = nullptr;
    PyObject *obj_ys = nullptr, *obj_ym = nullptr, *obj_yt = nullptr;
    PyObject *obj_vc = nullptr, *obj_out = nullptr;
    int has_third_int = 0;
    if (!PyArg_ParseTuple(
            args, "OOOOOOOOi",
            &obj_own, &obj_other, &obj_third,
            &obj_ys, &obj_ym, &obj_yt,
            &obj_vc, &obj_out, &has_third_int)) {
        return nullptr;
    }
    const bool has_third = (has_third_int != 0 && obj_third != Py_None && obj_yt != Py_None);
    PyBufGuard g_own, g_other, g_third, g_ys, g_ym, g_yt, g_vc, g_out;
    if (!g_own.acquire(obj_own, PyBUF_C_CONTIGUOUS) ||
        !g_other.acquire(obj_other, PyBUF_C_CONTIGUOUS) ||
        !g_ys.acquire(obj_ys, PyBUF_C_CONTIGUOUS) ||
        !g_ym.acquire(obj_ym, PyBUF_C_CONTIGUOUS) ||
        !g_vc.acquire(obj_vc, PyBUF_C_CONTIGUOUS) ||
        !g_out.acquire(obj_out, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) ||
        (has_third && (!g_third.acquire(obj_third, PyBUF_C_CONTIGUOUS) || !g_yt.acquire(obj_yt, PyBUF_C_CONTIGUOUS)))) {
        return nullptr;
    }
    Int64View own, other, third;
    if (!own.bind(g_own.view, "own") || !other.bind(g_other.view, "other") ||
        (has_third && !third.bind(g_third.view, "third"))) {
        return nullptr;
    }
    if (!buf_is_1d_complex128(g_ys.view) || !buf_is_1d_complex128(g_ym.view) ||
        !buf_is_1d_complex128(g_vc.view) || !buf_is_1d_complex128(g_out.view) ||
        (has_third && !buf_is_1d_complex128(g_yt.view))) {
        PyErr_SetString(PyExc_ValueError, "invalid dtype in eval_ac_branch_current_complex");
        return nullptr;
    }
    const int64_t m = own.size;
    const int64_t n_bus = static_cast<int64_t>(g_vc.view.len / 16);
    if (other.size != m ||
        static_cast<int64_t>(g_ys.view.len / 16) != m ||
        static_cast<int64_t>(g_ym.view.len / 16) != m ||
        static_cast<int64_t>(g_out.view.len / 16) != m ||
        (has_third && (third.size != m || static_cast<int64_t>(g_yt.view.len / 16) != m))) {
        PyErr_SetString(PyExc_ValueError, "length mismatch in eval_ac_branch_current_complex");
        return nullptr;
    }
    for (int64_t k = 0; k < m; ++k) {
        if (own.ptr[k] < 0 || own.ptr[k] >= n_bus || other.ptr[k] < 0 || other.ptr[k] >= n_bus ||
            (has_third && (third.ptr[k] < 0 || third.ptr[k] >= n_bus))) {
            PyErr_SetString(PyExc_IndexError, "bus index out of bounds in eval_ac_branch_current_complex");
            return nullptr;
        }
    }
    const double* ys = static_cast<const double*>(g_ys.view.buf);
    const double* ym = static_cast<const double*>(g_ym.view.buf);
    const double* yt = has_third ? static_cast<const double*>(g_yt.view.buf) : nullptr;
    const double* vc = static_cast<const double*>(g_vc.view.buf);
    double* out = static_cast<double*>(g_out.view.buf);

    Py_BEGIN_ALLOW_THREADS
    for (int64_t k = 0; k < m; ++k) {
        const int64_t io = own.ptr[k];
        const int64_t it = other.ptr[k];
        const double vo_r = vc[2 * io], vo_i = vc[2 * io + 1];
        const double vt_r = vc[2 * it], vt_i = vc[2 * it + 1];
        const double ys_r = ys[2 * k], ys_i = ys[2 * k + 1];
        const double ym_r = ym[2 * k], ym_i = ym[2 * k + 1];
        double re = (ys_r * vo_r - ys_i * vo_i) + (ym_r * vt_r - ym_i * vt_i);
        double im = (ys_r * vo_i + ys_i * vo_r) + (ym_r * vt_i + ym_i * vt_r);
        if (has_third) {
            const int64_t i3 = third.ptr[k];
            const double v3_r = vc[2 * i3], v3_i = vc[2 * i3 + 1];
            const double yt_r = yt[2 * k], yt_i = yt[2 * k + 1];
            re += (yt_r * v3_r - yt_i * v3_i);
            im += (yt_r * v3_i + yt_i * v3_r);
        }
        out[2 * k] = re;
        out[2 * k + 1] = im;
    }
    Py_END_ALLOW_THREADS
    Py_RETURN_TRUE;
}

// ============================================================================
// 30. C++17 固定宽度（4/6 元）曲率列栈上排序直写规范 CSC 核（0-ULP 替代 column_stack+argsort）
// ============================================================================
static PyObject* py_pack_fixed_width_cols_to_csc(PyObject*, PyObject* args) {
    PyObject *obj_rows_tup = nullptr, *obj_vals_tup = nullptr;
    PyObject *obj_indptr = nullptr, *obj_indices = nullptr, *obj_data = nullptr;
    if (!PyArg_ParseTuple(
            args, "OOOOO",
            &obj_rows_tup, &obj_vals_tup, &obj_indptr, &obj_indices, &obj_data)) {
        return nullptr;
    }
    if (!PyTuple_Check(obj_rows_tup) || !PyTuple_Check(obj_vals_tup)) {
        PyErr_SetString(PyExc_TypeError, "rows and vals must be tuples in pack_fixed_width_cols_to_csc");
        return nullptr;
    }
    const Py_ssize_t width = PyTuple_GET_SIZE(obj_rows_tup);
    if (width < 1 || width > 6 || PyTuple_GET_SIZE(obj_vals_tup) != width) {
        PyErr_SetString(PyExc_ValueError, "width must be in [1, 6] and match in pack_fixed_width_cols_to_csc");
        return nullptr;
    }
    PyBufGuard g_r[6], g_v[6], g_ip, g_idx, g_dat;
    if (!g_ip.acquire(obj_indptr, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) ||
        !g_idx.acquire(obj_indices, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) ||
        !g_dat.acquire(obj_data, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS)) {
        return nullptr;
    }
    if (!buf_is_1d_int32(g_ip.view) || !buf_is_1d_int32(g_idx.view) || !buf_is_1d_float64(g_dat.view)) {
        PyErr_SetString(PyExc_ValueError, "invalid output dtype in pack_fixed_width_cols_to_csc");
        return nullptr;
    }
    int64_t m = -1;
    const int32_t* r32[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    const int64_t* r64[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    const double* vp[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    for (Py_ssize_t w = 0; w < width; ++w) {
        if (!g_r[w].acquire(PyTuple_GET_ITEM(obj_rows_tup, w), PyBUF_C_CONTIGUOUS) ||
            !g_v[w].acquire(PyTuple_GET_ITEM(obj_vals_tup, w), PyBUF_C_CONTIGUOUS)) {
            return nullptr;
        }
        if (!buf_is_1d_signed_int_32_or_64(g_r[w].view) || !buf_is_1d_float64(g_v[w].view)) {
            PyErr_SetString(PyExc_ValueError, "invalid column dtype in pack_fixed_width_cols_to_csc");
            return nullptr;
        }
        const bool is32 = buf_is_1d_int32(g_r[w].view);
        const int64_t rl = static_cast<int64_t>(g_r[w].view.len / (is32 ? 4 : 8));
        const int64_t vl = static_cast<int64_t>(g_v[w].view.len / 8);
        if (rl != vl || (m >= 0 && rl != m)) {
            PyErr_SetString(PyExc_ValueError, "column length mismatch in pack_fixed_width_cols_to_csc");
            return nullptr;
        }
        m = rl;
        r32[w] = is32 ? static_cast<const int32_t*>(g_r[w].view.buf) : nullptr;
        r64[w] = is32 ? nullptr : static_cast<const int64_t*>(g_r[w].view.buf);
        vp[w] = static_cast<const double*>(g_v[w].view.buf);
    }
    const int64_t max_nnz = m * static_cast<int64_t>(width);
    if (static_cast<int64_t>(g_ip.view.len / 4) < m + 1 ||
        static_cast<int64_t>(g_idx.view.len / 4) < max_nnz ||
        static_cast<int64_t>(g_dat.view.len / 8) < max_nnz) {
        PyErr_SetString(PyExc_ValueError, "output buffer too small in pack_fixed_width_cols_to_csc");
        return nullptr;
    }

    int32_t* out_ip = static_cast<int32_t*>(g_ip.view.buf);
    int32_t* out_idx = static_cast<int32_t*>(g_idx.view.buf);
    double* out_dat = static_cast<double*>(g_dat.view.buf);
    int64_t nnz_out = 0;
    bool has_dup = false;

    Py_BEGIN_ALLOW_THREADS
    out_ip[0] = 0;
    int32_t lr[6];
    double lv[6];
    for (int64_t j = 0; j < m; ++j) {
        int cnt = 0;
        for (Py_ssize_t w = 0; w < width; ++w) {
            const int64_t rv = (r32[w] != nullptr) ? static_cast<int64_t>(r32[w][j]) : r64[w][j];
            const double vv = vp[w][j];
            if (rv >= 0 && std::isfinite(vv) && vv != 0.0) {
                const int32_t rv32 = static_cast<int32_t>(rv);
                // 栈上插入排序（至多 6 个元素）
                int pos = cnt;
                while (pos > 0 && lr[pos - 1] > rv32) {
                    lr[pos] = lr[pos - 1];
                    lv[pos] = lv[pos - 1];
                    --pos;
                }
                lr[pos] = rv32;
                lv[pos] = vv;
                ++cnt;
            }
        }
        // 同列重复行号按原序原位累加合并（与 SciPy COO sum_duplicates 严格 0-ULP 逐位一致），
        // 避免自环/同端支路导致整批退回 Python argsort + coo_tocsr 慢路径
        int w_out = 0;
        for (int p = 0; p < cnt; ++p) {
            if (w_out > 0 && lr[p] == lr[w_out - 1]) {
                lv[w_out - 1] += lv[p];
            } else {
                lr[w_out] = lr[p];
                lv[w_out] = lv[p];
                ++w_out;
            }
        }
        for (int p = 0; p < w_out; ++p) {
            out_idx[nnz_out] = lr[p];
            out_dat[nnz_out] = lv[p];
            ++nnz_out;
        }
        out_ip[j + 1] = static_cast<int32_t>(nnz_out);
    }
    Py_END_ALLOW_THREADS

    (void)has_dup;
    return PyLong_FromLongLong(static_cast<long long>(nnz_out));
}

// ============================================================================
// 35. 上三角 CSR 到规范对称 CSC 的两遍无排序索引映射核（0-ULP 逐位等价于 Gu + triu(Gu, 1).T）
// ============================================================================
static PyObject* py_upper_csr_to_sym_csc_map(PyObject*, PyObject* args) {
    Py_ssize_t n_in = 0;
    PyObject *obj_ia = nullptr, *obj_ja = nullptr;
    PyObject *obj_sym_ip = nullptr, *obj_sym_idx = nullptr, *obj_sym_src = nullptr;
    if (!PyArg_ParseTuple(
            args,
            "nOOOOO",
            &n_in,
            &obj_ia,
            &obj_ja,
            &obj_sym_ip,
            &obj_sym_idx,
            &obj_sym_src)) {
        return nullptr;
    }
    if (n_in < 0) {
        PyErr_SetString(PyExc_ValueError, "n must be non-negative");
        return nullptr;
    }
    const int64_t n = static_cast<int64_t>(n_in);
    PyBufGuard g_ia, g_ja, g_sip, g_sidx, g_ssrc;
    const int32_t *ia32 = nullptr, *ja32 = nullptr;
    const int64_t *ia64 = nullptr, *ja64 = nullptr;
    int64_t n_ia = 0, n_ja = 0;
    if (!bind_1d_int_buf(obj_ia, g_ia, ia32, ia64, n_ia) ||
        !bind_1d_int_buf(obj_ja, g_ja, ja32, ja64, n_ja)) {
        return nullptr;
    }
    if (obj_ia == Py_None || obj_ja == Py_None || n_ia < n + 1) {
        PyErr_SetString(PyExc_ValueError, "invalid ia/ja buffers for upper_csr_to_sym_csc_map");
        return nullptr;
    }
    if (!g_sip.acquire(obj_sym_ip, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) ||
        !g_sidx.acquire(obj_sym_idx, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) ||
        !g_ssrc.acquire(obj_sym_src, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS)) {
        return nullptr;
    }
    const bool sip_ok = (g_sip.view.ndim == 1 && g_sip.view.itemsize == 4 &&
                         (g_sip.view.format == nullptr || g_sip.view.format[0] == 'i' || g_sip.view.format[0] == 'l'));
    const bool sidx_ok = (g_sidx.view.ndim == 1 && g_sidx.view.itemsize == 4 &&
                          (g_sidx.view.format == nullptr || g_sidx.view.format[0] == 'i' || g_sidx.view.format[0] == 'l'));
    const bool ssrc_ok = (g_ssrc.view.ndim == 1 && g_ssrc.view.itemsize == 8 &&
                          (g_ssrc.view.format == nullptr || g_ssrc.view.format[0] == 'q' || g_ssrc.view.format[0] == 'l'));
    if (!sip_ok || !sidx_ok || !ssrc_ok) {
        PyErr_SetString(PyExc_ValueError, "output buffers must be 1D contiguous int32/int32/int64");
        return nullptr;
    }
    const int64_t sip_cap = static_cast<int64_t>(g_sip.view.len / 4);
    const int64_t sidx_cap = static_cast<int64_t>(g_sidx.view.len / 4);
    const int64_t ssrc_cap = static_cast<int64_t>(g_ssrc.view.len / 8);
    if (sip_cap < n + 1) {
        PyErr_SetString(PyExc_ValueError, "sym_indptr buffer too small");
        return nullptr;
    }
    int32_t* sym_ip = static_cast<int32_t*>(g_sip.view.buf);
    int32_t* sym_idx = static_cast<int32_t*>(g_sidx.view.buf);
    int64_t* sym_src = static_cast<int64_t*>(g_ssrc.view.buf);

    int64_t total_nnz = 0;
    bool valid = true;

    Py_BEGIN_ALLOW_THREADS
    auto get_ia = [&](int64_t idx) -> int64_t {
        return (ia32 != nullptr) ? static_cast<int64_t>(ia32[idx]) : ia64[idx];
    };
    auto get_ja = [&](int64_t idx) -> int64_t {
        return (ja32 != nullptr) ? static_cast<int64_t>(ja32[idx]) : ja64[idx];
    };

    if (n == 0) {
        sym_ip[0] = 0;
        total_nnz = 0;
    } else if (get_ia(0) != 0 || get_ia(n) < 0 || get_ia(n) > n_ja) {
        valid = false;
    } else {
        std::vector<int64_t> col_cnt(static_cast<size_t>(n), 0);
        // 第一遍：校验上三角严格递增规范性并统计对称 CSC 每列非零数
        for (int64_t i = 0; i < n; ++i) {
            const int64_t p0 = get_ia(i);
            const int64_t p1 = get_ia(i + 1);
            if (p1 < p0) {
                valid = false;
                break;
            }
            int64_t prev_j = -1;
            for (int64_t p = p0; p < p1; ++p) {
                const int64_t j = get_ja(p);
                if (j < i || j >= n || j <= prev_j) {
                    valid = false;
                    break;
                }
                prev_j = j;
                col_cnt[static_cast<size_t>(j)] += 1;
                if (j > i) {
                    col_cnt[static_cast<size_t>(i)] += 1;
                }
            }
            if (!valid) {
                break;
            }
        }
        if (valid) {
            std::vector<int64_t> write_ptr(static_cast<size_t>(n), 0);
            int64_t acc = 0;
            for (int64_t c = 0; c < n; ++c) {
                if (acc > 2147483647LL) {
                    valid = false;
                    break;
                }
                sym_ip[c] = static_cast<int32_t>(acc);
                write_ptr[static_cast<size_t>(c)] = acc;
                acc += col_cnt[static_cast<size_t>(c)];
            }
            if (valid && (acc > 2147483647LL || acc > sidx_cap || acc > ssrc_cap)) {
                valid = false;
            }
            if (valid) {
                sym_ip[n] = static_cast<int32_t>(acc);
                total_nnz = acc;
                // 第二遍 A：按行 i 升序填入所有上三角元素 (i <= j) 至列 j，列内行号天然严格升序且 <= j
                for (int64_t i = 0; i < n; ++i) {
                    const int64_t p0 = get_ia(i);
                    const int64_t p1 = get_ia(i + 1);
                    const int32_t i32 = static_cast<int32_t>(i);
                    for (int64_t p = p0; p < p1; ++p) {
                        const int64_t j = get_ja(p);
                        const int64_t dst = write_ptr[static_cast<size_t>(j)]++;
                        sym_idx[dst] = i32;
                        sym_src[dst] = p;
                    }
                }
                // 第二遍 B：按行 i 填入严格下三角镜像元素 (j > i) 至列 i，紧接在 <= i 之后天然严格升序
                for (int64_t i = 0; i < n; ++i) {
                    const int64_t p0 = get_ia(i);
                    const int64_t p1 = get_ia(i + 1);
                    int64_t dst = write_ptr[static_cast<size_t>(i)];
                    for (int64_t p = p0; p < p1; ++p) {
                        const int64_t j = get_ja(p);
                        if (j > i) {
                            sym_idx[dst] = static_cast<int32_t>(j);
                            sym_src[dst] = p;
                            ++dst;
                        }
                    }
                    write_ptr[static_cast<size_t>(i)] = dst;
                }
            }
        }
    }
    Py_END_ALLOW_THREADS

    if (!valid) {
        return PyLong_FromLongLong(-1LL);
    }
    return PyLong_FromLongLong(static_cast<long long>(total_nnz));
}

// ============================================================================
// 36. C++17 对称 CSR 单遍提取上三角 CSR 核 (upper_csr_from_symmetric_csr)
// ============================================================================
// 利用对称 CSR 升序列号通过 std::lower_bound 跳过下三角扫描，直出 (ia, ja, a)
// 及按需可选的 (upper_mask, sup_keys)，严格 0-ULP 逐位等价。
static PyObject* py_upper_csr_from_symmetric_csr(PyObject*, PyObject* args) {
    long long n_ll = 0;
    int sorted_rows = 0;
    PyObject *obj_ip = nullptr, *obj_idx = nullptr, *obj_dat = nullptr;
    PyObject *obj_ia = nullptr, *obj_ja = nullptr, *obj_a = nullptr;
    PyObject *obj_mask = nullptr, *obj_keys = nullptr;
    if (!PyArg_ParseTuple(
            args, "LOOOOOOOOi",
            &n_ll, &obj_ip, &obj_idx, &obj_dat,
            &obj_ia, &obj_ja, &obj_a, &obj_mask, &obj_keys, &sorted_rows)) {
        return nullptr;
    }
    if (n_ll < 0) {
        return PyLong_FromLongLong(-1LL);
    }
    const int64_t n = static_cast<int64_t>(n_ll);
    PyBufGuard g_ip, g_idx, g_dat, g_ia, g_ja, g_a, g_mask, g_keys;
    if (!g_ip.acquire(obj_ip, PyBUF_C_CONTIGUOUS) ||
        !g_idx.acquire(obj_idx, PyBUF_C_CONTIGUOUS) ||
        !g_dat.acquire(obj_dat, PyBUF_C_CONTIGUOUS) ||
        !g_ia.acquire(obj_ia, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) ||
        !g_ja.acquire(obj_ja, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) ||
        !g_a.acquire(obj_a, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS)) {
        return nullptr;
    }
    const bool want_mask = (obj_mask != nullptr && obj_mask != Py_None);
    const bool want_keys = (obj_keys != nullptr && obj_keys != Py_None);
    if (want_mask && !g_mask.acquire(obj_mask, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS)) {
        return nullptr;
    }
    if (want_keys && !g_keys.acquire(obj_keys, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS)) {
        return nullptr;
    }
    if (!buf_is_1d_signed_int_32_or_64(g_ip.view) ||
        !buf_is_1d_signed_int_32_or_64(g_idx.view) ||
        !buf_is_1d_float64(g_dat.view) ||
        !buf_is_1d_int32(g_ia.view) ||
        !buf_is_1d_int32(g_ja.view) ||
        !buf_is_1d_float64(g_a.view)) {
        return PyLong_FromLongLong(-1LL);
    }
    if (want_mask && !buf_is_1d_bool_or_u8(g_mask.view)) {
        return PyLong_FromLongLong(-1LL);
    }
    if (want_keys && !buf_is_1d_int64(g_keys.view)) {
        return PyLong_FromLongLong(-1LL);
    }
    const int64_t ip_len = static_cast<int64_t>(g_ip.view.shape[0]);
    const int64_t idx_len = static_cast<int64_t>(g_idx.view.shape[0]);
    const int64_t dat_len = static_cast<int64_t>(g_dat.view.shape[0]);
    const int64_t ia_len = static_cast<int64_t>(g_ia.view.shape[0]);
    const int64_t ja_len = static_cast<int64_t>(g_ja.view.shape[0]);
    const int64_t a_len = static_cast<int64_t>(g_a.view.shape[0]);
    if (ip_len < n + 1 || ia_len < n + 1) {
        return PyLong_FromLongLong(-1LL);
    }
    const bool ip32 = (g_ip.view.itemsize == 4);
    const bool idx32 = (g_idx.view.itemsize == 4);
    const int32_t* ip_i32 = ip32 ? static_cast<const int32_t*>(g_ip.view.buf) : nullptr;
    const int64_t* ip_i64 = ip32 ? nullptr : static_cast<const int64_t*>(g_ip.view.buf);
    const int32_t* idx_i32 = idx32 ? static_cast<const int32_t*>(g_idx.view.buf) : nullptr;
    const int64_t* idx_i64 = idx32 ? nullptr : static_cast<const int64_t*>(g_idx.view.buf);
    auto get_ip = [ip32, ip_i32, ip_i64](int64_t k) noexcept -> int64_t {
        return ip32 ? static_cast<int64_t>(ip_i32[k]) : ip_i64[k];
    };
    auto get_idx = [idx32, idx_i32, idx_i64](int64_t k) noexcept -> int64_t {
        return idx32 ? static_cast<int64_t>(idx_i32[k]) : idx_i64[k];
    };
    const int64_t nnz = (n > 0) ? get_ip(n) : 0;
    if (nnz < 0 || nnz > idx_len || nnz > dat_len) {
        return PyLong_FromLongLong(-1LL);
    }
    if (want_mask && static_cast<int64_t>(g_mask.view.shape[0]) < nnz) {
        return PyLong_FromLongLong(-1LL);
    }
    const double* dat_ptr = static_cast<const double*>(g_dat.view.buf);
    int32_t* out_ia = static_cast<int32_t*>(g_ia.view.buf);
    int32_t* out_ja = static_cast<int32_t*>(g_ja.view.buf);
    double* out_a = static_cast<double*>(g_a.view.buf);
    uint8_t* out_mask = want_mask ? static_cast<uint8_t*>(g_mask.view.buf) : nullptr;
    int64_t* out_keys = want_keys ? static_cast<int64_t*>(g_keys.view.buf) : nullptr;
    const int64_t keys_len = want_keys ? static_cast<int64_t>(g_keys.view.shape[0]) : 0;

    bool valid = true;
    int64_t u_nnz = 0;
    Py_BEGIN_ALLOW_THREADS
    out_ia[0] = 0;
    for (int64_t i = 0; i < n; ++i) {
        const int64_t p0 = get_ip(i);
        const int64_t p1 = get_ip(i + 1);
        if (p0 < 0 || p1 < p0 || p1 > nnz) {
            valid = false;
            break;
        }
        int64_t p_start = p0;
        if (sorted_rows && p1 > p0) {
            if (idx32) {
                const int32_t* lo = std::lower_bound(idx_i32 + p0, idx_i32 + p1, static_cast<int32_t>(i));
                p_start = static_cast<int64_t>(lo - idx_i32);
            } else {
                const int64_t* lo = std::lower_bound(idx_i64 + p0, idx_i64 + p1, i);
                p_start = static_cast<int64_t>(lo - idx_i64);
            }
            if (want_mask) {
                if (p_start > p0) {
                    std::memset(out_mask + p0, 0, static_cast<size_t>(p_start - p0));
                }
                if (p1 > p_start) {
                    std::memset(out_mask + p_start, 1, static_cast<size_t>(p1 - p_start));
                }
            }
            const int64_t row_u = p1 - p_start;
            if (u_nnz + row_u > ja_len || u_nnz + row_u > a_len ||
                (want_keys && u_nnz + row_u > keys_len) ||
                u_nnz + row_u > static_cast<int64_t>(INT32_MAX)) {
                valid = false;
                break;
            }
            const int64_t row_base = i * n;
            for (int64_t p = p_start; p < p1; ++p) {
                const int64_t c = get_idx(p);
                if (c < i || c > static_cast<int64_t>(INT32_MAX)) {
                    valid = false;
                    break;
                }
                out_ja[u_nnz] = static_cast<int32_t>(c);
                out_a[u_nnz] = dat_ptr[p];
                if (want_keys) {
                    out_keys[u_nnz] = row_base + c;
                }
                ++u_nnz;
            }
            if (!valid) {
                break;
            }
        } else {
            const int64_t row_base = i * n;
            for (int64_t p = p0; p < p1; ++p) {
                const int64_t c = get_idx(p);
                if (c >= i) {
                    if (want_mask) {
                        out_mask[p] = 1;
                    }
                    if (u_nnz >= ja_len || u_nnz >= a_len ||
                        (want_keys && u_nnz >= keys_len) ||
                        c > static_cast<int64_t>(INT32_MAX) ||
                        u_nnz >= static_cast<int64_t>(INT32_MAX)) {
                        valid = false;
                        break;
                    }
                    out_ja[u_nnz] = static_cast<int32_t>(c);
                    out_a[u_nnz] = dat_ptr[p];
                    if (want_keys) {
                        out_keys[u_nnz] = row_base + c;
                    }
                    ++u_nnz;
                } else if (want_mask) {
                    out_mask[p] = 0;
                }
            }
            if (!valid) {
                break;
            }
        }
        out_ia[i + 1] = static_cast<int32_t>(u_nnz);
    }
    Py_END_ALLOW_THREADS

    if (!valid) {
        return PyLong_FromLongLong(-1LL);
    }
    return PyLong_FromLongLong(static_cast<long long>(u_nnz));
}

// ============================================================================
// 37. C++17 CSR 逐列（可选行加权）平方和单遍核 (csr_col_sq_sum)
// ============================================================================
// 按行升序标量累加，与原 np.bincount(idx, weights=(v*v)*w_r) 累加顺序逐位一致（严格 0-ULP），
// 彻底免除 np.repeat 及多个 nnz 级临时大数组分配。
static PyObject* py_csr_col_sq_sum(PyObject*, PyObject* args) {
    long long n_rows_ll = 0, n_cols_ll = 0;
    PyObject *obj_ip = nullptr, *obj_idx = nullptr, *obj_dat = nullptr;
    PyObject *obj_rw = nullptr, *obj_out = nullptr;
    if (!PyArg_ParseTuple(
            args, "LLOOOOO",
            &n_rows_ll, &n_cols_ll, &obj_ip, &obj_idx, &obj_dat, &obj_rw, &obj_out)) {
        return nullptr;
    }
    if (n_rows_ll < 0 || n_cols_ll < 0) {
        Py_RETURN_FALSE;
    }
    const int64_t n_rows = static_cast<int64_t>(n_rows_ll);
    const int64_t n_cols = static_cast<int64_t>(n_cols_ll);
    PyBufGuard g_ip, g_idx, g_dat, g_rw, g_out;
    if (!g_ip.acquire(obj_ip, PyBUF_C_CONTIGUOUS) ||
        !g_idx.acquire(obj_idx, PyBUF_C_CONTIGUOUS) ||
        !g_dat.acquire(obj_dat, PyBUF_C_CONTIGUOUS) ||
        !g_out.acquire(obj_out, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS)) {
        return nullptr;
    }
    const bool has_rw = (obj_rw != nullptr && obj_rw != Py_None);
    if (has_rw && !g_rw.acquire(obj_rw, PyBUF_C_CONTIGUOUS)) {
        return nullptr;
    }
    if (!buf_is_1d_signed_int_32_or_64(g_ip.view) ||
        !buf_is_1d_signed_int_32_or_64(g_idx.view) ||
        !buf_is_1d_float64(g_dat.view) ||
        !buf_is_1d_float64(g_out.view)) {
        Py_RETURN_FALSE;
    }
    if (has_rw && !buf_is_1d_float64(g_rw.view)) {
        Py_RETURN_FALSE;
    }
    if (static_cast<int64_t>(g_ip.view.shape[0]) < n_rows + 1 ||
        static_cast<int64_t>(g_out.view.shape[0]) < n_cols ||
        (has_rw && static_cast<int64_t>(g_rw.view.shape[0]) < n_rows)) {
        Py_RETURN_FALSE;
    }
    const bool ip32 = (g_ip.view.itemsize == 4);
    const bool idx32 = (g_idx.view.itemsize == 4);
    const int32_t* ip_i32 = ip32 ? static_cast<const int32_t*>(g_ip.view.buf) : nullptr;
    const int64_t* ip_i64 = ip32 ? nullptr : static_cast<const int64_t*>(g_ip.view.buf);
    const int32_t* idx_i32 = idx32 ? static_cast<const int32_t*>(g_idx.view.buf) : nullptr;
    const int64_t* idx_i64 = idx32 ? nullptr : static_cast<const int64_t*>(g_idx.view.buf);
    auto get_ip = [ip32, ip_i32, ip_i64](int64_t k) noexcept -> int64_t {
        return ip32 ? static_cast<int64_t>(ip_i32[k]) : ip_i64[k];
    };
    auto get_idx = [idx32, idx_i32, idx_i64](int64_t k) noexcept -> int64_t {
        return idx32 ? static_cast<int64_t>(idx_i32[k]) : idx_i64[k];
    };
    const int64_t nnz = (n_rows > 0) ? get_ip(n_rows) : 0;
    if (nnz < 0 || nnz > static_cast<int64_t>(g_idx.view.shape[0]) ||
        nnz > static_cast<int64_t>(g_dat.view.shape[0])) {
        Py_RETURN_FALSE;
    }
    const double* dat_ptr = static_cast<const double*>(g_dat.view.buf);
    const double* rw_ptr = has_rw ? static_cast<const double*>(g_rw.view.buf) : nullptr;
    double* out_ptr = static_cast<double*>(g_out.view.buf);

    bool ok = true;
    Py_BEGIN_ALLOW_THREADS
    std::fill(out_ptr, out_ptr + n_cols, 0.0);
    if (!has_rw) {
        for (int64_t r = 0; r < n_rows; ++r) {
            const int64_t p0 = get_ip(r);
            const int64_t p1 = get_ip(r + 1);
            if (p0 < 0 || p1 < p0 || p1 > nnz) {
                ok = false;
                break;
            }
            for (int64_t p = p0; p < p1; ++p) {
                const int64_t c = get_idx(p);
                if (c < 0 || c >= n_cols) {
                    ok = false;
                    break;
                }
                const double v = dat_ptr[p];
                out_ptr[c] += v * v;
            }
            if (!ok) {
                break;
            }
        }
    } else {
        for (int64_t r = 0; r < n_rows; ++r) {
            const int64_t p0 = get_ip(r);
            const int64_t p1 = get_ip(r + 1);
            if (p0 < 0 || p1 < p0 || p1 > nnz) {
                ok = false;
                break;
            }
            const double w_r = rw_ptr[r];
            if (!(std::isfinite(w_r) && w_r > 0.0)) {
                continue;
            }
            for (int64_t p = p0; p < p1; ++p) {
                const int64_t c = get_idx(p);
                if (c < 0 || c >= n_cols) {
                    ok = false;
                    break;
                }
                const double v = dat_ptr[p];
                out_ptr[c] += (v * v) * w_r;
            }
            if (!ok) {
                break;
            }
        }
    }
    Py_END_ALLOW_THREADS
    if (!ok) {
        Py_RETURN_FALSE;
    }
    Py_RETURN_TRUE;
}

// ============================================================================
// 38. C++17 O(M + K) 稳定计数分桶核 (stable_bucket_partition)
// ============================================================================
// 替代 np.argsort(keys, kind="mergesort") + np.unique(return_index=True)：
// 当键跨度 <= max_span 时单次线性计数分桶，严格保持同桶下标先后顺序逐位一致。
static PyObject* py_stable_bucket_partition(PyObject*, PyObject* args) {
    PyObject *obj_idx = nullptr, *obj_keys = nullptr;
    PyObject *obj_out_idx = nullptr, *obj_out_uniq = nullptr, *obj_out_starts = nullptr;
    long long max_span_ll = 65536;
    if (!PyArg_ParseTuple(
            args, "OOOOOL",
            &obj_idx, &obj_keys, &obj_out_idx, &obj_out_uniq, &obj_out_starts, &max_span_ll)) {
        return nullptr;
    }
    if (max_span_ll <= 0) {
        return PyLong_FromLongLong(-1LL);
    }
    PyBufGuard g_idx, g_keys, g_oi, g_ou, g_os;
    if (!g_idx.acquire(obj_idx, PyBUF_C_CONTIGUOUS) ||
        !g_keys.acquire(obj_keys, PyBUF_C_CONTIGUOUS) ||
        !g_oi.acquire(obj_out_idx, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) ||
        !g_ou.acquire(obj_out_uniq, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) ||
        !g_os.acquire(obj_out_starts, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS)) {
        return nullptr;
    }
    if (!buf_is_1d_signed_int_32_or_64(g_idx.view) ||
        !buf_is_1d_int64(g_keys.view) ||
        !buf_is_1d_int64(g_oi.view) ||
        !buf_is_1d_int64(g_ou.view) ||
        !buf_is_1d_int64(g_os.view)) {
        return PyLong_FromLongLong(-1LL);
    }
    const int64_t m = static_cast<int64_t>(g_keys.view.shape[0]);
    if (static_cast<int64_t>(g_idx.view.shape[0]) != m ||
        static_cast<int64_t>(g_oi.view.shape[0]) < m) {
        return PyLong_FromLongLong(-1LL);
    }
    if (m == 0) {
        return PyLong_FromLongLong(0LL);
    }
    const int64_t out_cap = std::min(
        static_cast<int64_t>(g_ou.view.shape[0]),
        static_cast<int64_t>(g_os.view.shape[0]));
    const bool idx32 = (g_idx.view.itemsize == 4);
    const int32_t* idx_i32 = idx32 ? static_cast<const int32_t*>(g_idx.view.buf) : nullptr;
    const int64_t* idx_i64 = idx32 ? nullptr : static_cast<const int64_t*>(g_idx.view.buf);
    const int64_t* keys_ptr = static_cast<const int64_t*>(g_keys.view.buf);
    int64_t* out_idx = static_cast<int64_t*>(g_oi.view.buf);
    int64_t* out_uniq = static_cast<int64_t*>(g_ou.view.buf);
    int64_t* out_starts = static_cast<int64_t*>(g_os.view.buf);

    int64_t n_uniq = -1;
    Py_BEGIN_ALLOW_THREADS
    int64_t min_k = keys_ptr[0];
    int64_t max_k = keys_ptr[0];
    for (int64_t i = 1; i < m; ++i) {
        const int64_t kv = keys_ptr[i];
        if (kv < min_k) min_k = kv;
        if (kv > max_k) max_k = kv;
    }
    const uint64_t diff_u = static_cast<uint64_t>(max_k) - static_cast<uint64_t>(min_k);
    if (diff_u < static_cast<uint64_t>(max_span_ll)) {
        const size_t span = static_cast<size_t>(diff_u + 1ULL);
        try {
            std::vector<int64_t> counts(span, 0);
            for (int64_t i = 0; i < m; ++i) {
                ++counts[static_cast<size_t>(keys_ptr[i] - min_k)];
            }
            int64_t acc = 0;
            int64_t u = 0;
            bool cap_ok = true;
            for (size_t b = 0; b < span; ++b) {
                const int64_t c = counts[b];
                if (c > 0) {
                    if (u >= out_cap) {
                        cap_ok = false;
                        break;
                    }
                    out_uniq[u] = min_k + static_cast<int64_t>(b);
                    out_starts[u] = acc;
                    counts[b] = acc;
                    acc += c;
                    ++u;
                }
            }
            if (cap_ok) {
                if (idx32) {
                    for (int64_t i = 0; i < m; ++i) {
                        const size_t b = static_cast<size_t>(keys_ptr[i] - min_k);
                        out_idx[counts[b]++] = static_cast<int64_t>(idx_i32[i]);
                    }
                } else {
                    for (int64_t i = 0; i < m; ++i) {
                        const size_t b = static_cast<size_t>(keys_ptr[i] - min_k);
                        out_idx[counts[b]++] = idx_i64[i];
                    }
                }
                n_uniq = u;
            }
        } catch (const std::bad_alloc&) {
            n_uniq = -1;
        }
    }
    Py_END_ALLOW_THREADS

    return PyLong_FromLongLong(static_cast<long long>(n_uniq));
}

// ============================================================================
// 39. C++17 按索引单遍缩放核 (scale_data_by_indices): out[k] = data[k] * scale[indices[k]]
// ============================================================================
static PyObject* py_scale_data_by_indices(PyObject*, PyObject* args) {
    PyObject *obj_idx = nullptr, *obj_dat = nullptr, *obj_scale = nullptr, *obj_out = nullptr;
    if (!PyArg_ParseTuple(args, "OOOO", &obj_idx, &obj_dat, &obj_scale, &obj_out)) {
        return nullptr;
    }
    PyBufGuard g_idx, g_dat, g_sc, g_out;
    if (!g_idx.acquire(obj_idx, PyBUF_C_CONTIGUOUS) ||
        !g_dat.acquire(obj_dat, PyBUF_C_CONTIGUOUS) ||
        !g_sc.acquire(obj_scale, PyBUF_C_CONTIGUOUS) ||
        !g_out.acquire(obj_out, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS)) {
        return nullptr;
    }
    if (!buf_is_1d_signed_int_32_or_64(g_idx.view) ||
        !buf_is_1d_float64(g_dat.view) ||
        !buf_is_1d_float64(g_sc.view) ||
        !buf_is_1d_float64(g_out.view)) {
        Py_RETURN_FALSE;
    }
    const int64_t nnz = static_cast<int64_t>(g_idx.view.shape[0]);
    const int64_t n_sc = static_cast<int64_t>(g_sc.view.shape[0]);
    if (static_cast<int64_t>(g_dat.view.shape[0]) < nnz ||
        static_cast<int64_t>(g_out.view.shape[0]) < nnz) {
        Py_RETURN_FALSE;
    }
    const bool idx32 = (g_idx.view.itemsize == 4);
    const int32_t* idx_i32 = idx32 ? static_cast<const int32_t*>(g_idx.view.buf) : nullptr;
    const int64_t* idx_i64 = idx32 ? nullptr : static_cast<const int64_t*>(g_idx.view.buf);
    const double* dat_ptr = static_cast<const double*>(g_dat.view.buf);
    const double* sc_ptr = static_cast<const double*>(g_sc.view.buf);
    double* out_ptr = static_cast<double*>(g_out.view.buf);

    bool bounds_ok = true;
    Py_BEGIN_ALLOW_THREADS
    if (idx32) {
        for (int64_t k = 0; k < nnz; ++k) {
            const int32_t ix = idx_i32[k];
            if (ix < 0 || static_cast<int64_t>(ix) >= n_sc) {
                bounds_ok = false;
                break;
            }
        }
        if (bounds_ok) {
#ifdef _OPENMP
            const int n_threads = (nnz >= 65536) ? resolve_openmp_threads() : 1;
#pragma omp parallel for num_threads(n_threads) schedule(static) if(nnz >= 65536)
#endif
            for (int64_t k = 0; k < nnz; ++k) {
                out_ptr[k] = dat_ptr[k] * sc_ptr[idx_i32[k]];
            }
        }
    } else {
        for (int64_t k = 0; k < nnz; ++k) {
            const int64_t ix = idx_i64[k];
            if (ix < 0 || ix >= n_sc) {
                bounds_ok = false;
                break;
            }
        }
        if (bounds_ok) {
#ifdef _OPENMP
            const int n_threads = (nnz >= 65536) ? resolve_openmp_threads() : 1;
#pragma omp parallel for num_threads(n_threads) schedule(static) if(nnz >= 65536)
#endif
            for (int64_t k = 0; k < nnz; ++k) {
                out_ptr[k] = dat_ptr[k] * sc_ptr[idx_i64[k]];
            }
        }
    }
    Py_END_ALLOW_THREADS
    if (!bounds_ok) {
        Py_RETURN_FALSE;
    }
    Py_RETURN_TRUE;
}

static PyMethodDef NativeMethods[] = {
    {"register_blas_capsules", py_register_blas_capsules, METH_VARARGS,
     "Register SciPy cython_blas/cython_lapack PyCapsule function pointers."},
    {"supernodal_selected_inverse", py_supernodal_selected_inverse, METH_VARARGS,
     "Supernodal Takahashi selected inversion in C++17 + BLAS-3."},
    {"leverage_from_selected_inv", py_leverage_from_selected_inv, METH_VARARGS,
     "OpenMP parallel diag(H G^-1 H^T) from selected inverse Z_low."},
    {"assemble_aat_upper_csr", py_assemble_aat_upper_csr, METH_VARARGS,
     "OpenMP parallel fixed-pattern upper-triangular CSR assembly for G = A A^T (+ beta I)."},
    {"build_csc_transpose_map", py_build_csc_transpose_map, METH_VARARGS,
     "Build static CSC->CSR row transpose map (r_ptr, r_col, r_src) once per fixed pattern."},
    {"assemble_aat_upper_csr_cached", py_assemble_aat_upper_csr_cached, METH_VARARGS,
     "OpenMP Gustavson fixed-pattern upper-triangular CSR assembly reusing static transpose map."},
    {"complex_voltage", py_complex_voltage, METH_VARARGS,
     "OpenMP parallel complex voltage calculation V * exp(1j * theta)."},
    {"eval_ac_branch_power_values", py_eval_ac_branch_power_values, METH_VARARGS,
     "OpenMP parallel AC branch/transformer P/Q measurement evaluation."},
    {"fill_ac_branch_power_jacobian", py_fill_ac_branch_power_jacobian, METH_VARARGS,
     "OpenMP parallel AC branch/transformer P/Q Jacobian with optional direct CSR scatter."},
    {"fill_ac_balance_jacobian", py_fill_ac_balance_jacobian, METH_VARARGS,
     "OpenMP parallel AC nodal power-balance Jacobian with fused reduction and direct CSR scatter."},
    {"parse_meas_bulk_bytes", py_parse_meas_bulk_bytes, METH_VARARGS,
     "Single-pass C++17 std::from_chars bulk parser for standard unquoted <Measurement> blocks."},
    {"eval_dc_branch_power_values", py_eval_dc_branch_power_values, METH_VARARGS,
     "Single-pass C++17 DC branch P/I measurement evaluation."},
    {"eval_fluid_pipe_law", py_eval_fluid_pipe_law, METH_VARARGS,
     "Single-pass C++17 fluid mixed-formulation pipe law residual evaluation."},
    {"eval_fluid_upwind_mix", py_eval_fluid_upwind_mix, METH_VARARGS,
     "Single-pass C++17 C1-positive upwind thermal/enthalpy balance reduction."},
    {"eval_fluid_upwind_mix_full", py_eval_fluid_upwind_mix_full, METH_VARARGS,
     "Single-pass C++17 C1-positive upwind thermal/enthalpy balance with stagnant closure."},
    {"jac_fluid_upwind_mix", py_jac_fluid_upwind_mix, METH_VARARGS,
     "Single-pass C++17 C1-positive upwind thermal/enthalpy exact analytical Jacobian."},
    {"eval_fluid_classic_passive_flow", py_eval_fluid_classic_passive_flow, METH_VARARGS,
     "Single-pass C++17 classic passive pipe flow and analytical derivative evaluation."},
    {"add_csc_vvt_to_upper_csr", py_add_csc_vvt_to_upper_csr, METH_VARARGS,
     "In-place C++17 accumulation of upper_tri((D*V)*(D*V)^T) onto fixed upper CSR."},
    {"row_scale_csr_data", py_row_scale_csr_data, METH_VARARGS,
     "Single-pass C++17/OpenMP CSR row weighting with NaN-safe zero masking."},
    {"spearman_corr_fast", py_spearman_corr_fast, METH_VARARGS,
     "Single-pass C++17 O(N) radix-sort Spearman rank correlation with average tie ranks."},
    {"quantiles_1d_fast", py_quantiles_1d_fast, METH_VARARGS,
     "GIL-free C++17 bounded nth_element multi-target linear percentiles (0-ULP np.percentile replacement)."},
    {"fill_ac_branch_current_jacobian", py_fill_ac_branch_current_jacobian, METH_VARARGS,
     "Single-pass C++17 AC branch/transformer current magnitude Jacobian with optional direct CSR scatter."},
    {"bfs_active_alm_subspace", py_bfs_active_alm_subspace, METH_VARARGS,
     "Single-pass C++17 bipartite BFS for active ALM equality-connected state subspace."},
    {"scale_csr_data_masked", py_scale_csr_data_masked, METH_VARARGS,
     "Single-pass C++17/OpenMP masked scaling: out[i] = (sw[i] > 0) ? data[i]*sw[i] : 0.0."},
    {"check_finite_and_extract_diag", py_check_finite_and_extract_diag, METH_VARARGS,
     "Single-pass C++17/OpenMP finiteness check, diagonal extraction, and weak-diagonal detection."},
    {"aat_diag_and_non_constraint_diag", py_aat_diag_and_non_constraint_diag, METH_VARARGS,
     "Single-pass C++17 accumulation of full and non-constraint A*A^T diagonals."},
    {"weighted_residual_topk", py_weighted_residual_topk, METH_VARARGS,
     "Single-pass C++17 zero-allocation min-heap Top-K weighted residual selector."},
    {"scatter_chunk_to_csr_data", py_scatter_chunk_to_csr_data, METH_VARARGS,
     "Single-pass C++17 zero-copy CSR Jacobian chunk scatter/accumulate (replaces np.add.at)."},
    {"schweppe_gm_psi", py_schweppe_gm_psi, METH_VARARGS,
     "Two-pass C++17 zero-allocation Schweppe-GM redundancy pre-whitening scale psi."},
    {"mask_pin_csc_and_free_diag", py_mask_pin_csc_and_free_diag, METH_VARARGS,
     "Single-pass C++17 CSC pinned-row zeroing and optional non-constraint free diagonal accumulation."},
    {"scatter_2d_f_add", py_scatter_2d_f_add, METH_VARARGS,
     "GIL-free C++17 ordered 2D scatter accumulation (0-ULP replacement for np.add.at on B_pack)."},
    {"scatter_weighted_rows_add", py_scatter_weighted_rows_add, METH_VARARGS,
     "GIL-free C++17 zero-alloc ordered weighted row accumulation (0-ULP replacement for np.add.at on U)."},
    {"me_domain_consistent_damp_diag", py_me_domain_consistent_damp_diag, METH_VARARGS,
     "GIL-free C++17 single-pass multi-energy block-median consistent damping metric."},
    {"retract_pipe_flows_exact", py_retract_pipe_flows_exact, METH_VARARGS,
     "GIL-free C++17 single-pass exact smooth pipe-law flow manifold retraction with optional clipping."},
    {"eval_ac_branch_current_complex", py_eval_ac_branch_current_complex, METH_VARARGS,
     "GIL-free C++17 single-pass complex branch/transformer current evaluation (zero temp arrays)."},
    {"pack_fixed_width_cols_to_csc", py_pack_fixed_width_cols_to_csc, METH_VARARGS,
     "GIL-free C++17 stack-sorted 4/6-element column packer to canonical CSC."},
    {"upper_csr_to_sym_csc_map", py_upper_csr_to_sym_csc_map, METH_VARARGS,
     "GIL-free C++17 two-pass zero-sort upper CSR to canonical symmetric CSC index map."},
    {"upper_csr_from_symmetric_csr", py_upper_csr_from_symmetric_csr, METH_VARARGS,
     "GIL-free C++17 single-pass upper CSR extraction from symmetric CSR using lower_bound."},
    {"csr_col_sq_sum", py_csr_col_sq_sum, METH_VARARGS,
     "GIL-free C++17 row-ordered CSR column squared-sum (0-ULP bincount replacement)."},
    {"stable_bucket_partition", py_stable_bucket_partition, METH_VARARGS,
     "GIL-free C++17 O(M+K) stable counting bucket partition (0-ULP mergesort+unique replacement)."},
    {"scale_data_by_indices", py_scale_data_by_indices, METH_VARARGS,
     "GIL-free C++17 single-pass out[k] = data[k] * scale[indices[k]] (zero fancy-index temp)."},
    {nullptr, nullptr, 0, nullptr},
};

static struct PyModuleDef NativeModule = {
    PyModuleDef_HEAD_INIT,
    "_native",
    "Cross-platform C++17/OpenMP native numerical micro-kernels for secore.",
    -1,
    NativeMethods,
};

}  // namespace

PyMODINIT_FUNC PyInit__native(void) {
#ifdef _OPENMP
    // 若用户未显式指定 OMP_NUM_THREADS，将 GNU libgomp 默认并行线程上限收敛至 4 核，
    // 防止静态链接的 20 线程 libgomp 与 Intel MKL libiomp5md 在多核/大小核主机上发生自旋互抢。
    const char* env_omp = std::getenv("OMP_NUM_THREADS");
    if (env_omp == nullptr || env_omp[0] == '\0') {
        const int max_t = omp_get_max_threads();
        if (max_t > 4) {
            omp_set_num_threads(4);
        }
    }
#endif
    PyObject* mod = PyModule_Create(&NativeModule);
    if (mod == nullptr) {
        return nullptr;
    }
    // 导出编译期源码摘要（setup.py 注入，形如 h<16位十六进制>），供 Python 侧比对以拒绝过期二进制
#if defined(SE_NATIVE_SRC_SHA256)
#define SE_NATIVE_STR_IMPL(x) #x
#define SE_NATIVE_STR(x) SE_NATIVE_STR_IMPL(x)
    if (PyModule_AddStringConstant(mod, "SOURCE_SHA256", SE_NATIVE_STR(SE_NATIVE_SRC_SHA256)) < 0) {
        Py_DECREF(mod);
        return nullptr;
    }
#endif
    return mod;
}
