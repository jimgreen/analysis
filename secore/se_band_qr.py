"""Bounded-work QR for tall sparse Jacobians with short row spans."""
import numpy as np
from scipy.linalg import solve_triangular
from scipy.sparse import block_diag, csr_matrix, diags, eye
from scipy.sparse.csgraph import reverse_cuthill_mckee


def _norm_bound(matrix):
    a = abs(matrix)
    # ||M||_2^2 <= || |M|^T |M| ||_inf without forming the product.
    return np.sqrt(np.max(a.T @ np.asarray(a.sum(axis=1)).ravel()))


def band_qr(matrix, *, rhs=None):
    """Return R and local blocks only when R passes an inverse norm check.

    If rhs is supplied, also return the first n entries of Q.T @ rhs.
    Rows enter the QR front at their first nonzero. Orthogonal elimination
    leaves at most one row span of columns for the next front. No dense
    object has a dimension equal to the total number of states on both axes.
    """
    m, n = matrix.shape
    size = 48
    if m < n or not n or n*size > 2_100_000:
        return None
    a = matrix.tocsr(copy=True)
    a.sum_duplicates()
    a.eliminate_zeros()
    a.sort_indices()
    rows = np.flatnonzero(np.diff(a.indptr))
    if len(rows) < n:
        return None
    first = a.indices[a.indptr[rows]]
    span = int(np.max(a.indices[a.indptr[rows+1]-1] - first))
    if span > size:
        return None
    front = first // size
    counts = np.bincount(front, minlength=(n+size-1)//size)
    if counts.max() * (size+span) > 2_000_000:
        return None
    # Permute rows once. Repeated CSR column slicing on the full system
    # would require a scan over the network for every small panel.
    last = a.indices[a.indptr[rows+1]-1]
    row_order = rows[np.lexsort((last, first))]
    ordered = a[row_order]
    if rhs is not None:
        ordered_rhs = rhs[row_order]
        projected = np.empty(n)
        tail_rhs = np.empty(0)
    cursor = 0
    tail = np.empty((0, 0))
    # Roundoff in a weak pivot can generate nonzero entries beyond the
    # original row span. Keep the entire computed QR panel, including its
    # coupling to the next block, in both solves and certification.
    band_count = min(n, size+span)
    bands = np.zeros((n, band_count))
    blocks = []
    scales = np.zeros(n)
    np.maximum.at(scales, a.indices, abs(a.data))
    if not np.all((scales > 0.) & np.isfinite(scales)):
        return None
    bound = _norm_bound(a)
    if not np.isfinite(bound) or bound == 0.:
        return None
    for block, count in enumerate(counts):
        start = block*size
        stop = min(n, start+size)
        width = stop-start
        panel = np.zeros((len(tail)+count, min(n-start, width+span)))
        if len(panel) < width:
            return None
        panel[:len(tail), :tail.shape[1]] = tail
        local = ordered[cursor:cursor+count]
        panel[len(tail)+np.repeat(np.arange(count), np.diff(local.indptr)),
              local.indices-start] = local.data
        if rhs is None:
            upper = np.linalg.qr(panel, mode="r")
        else:
            # Apply the same Householder transformations to the residual.
            # The extra row (if present) contains only discarded residual.
            b = np.r_[tail_rhs, ordered_rhs[cursor:cursor+count]]
            front_r = np.linalg.qr(np.column_stack((panel, b)), mode="r")[:panel.shape[1]]
            upper = front_r[:, :-1]
            projected[start:stop] = front_r[:width, -1]
            tail_rhs = front_r[width:, -1].copy()
        cursor += count
        tail = upper[width:, width:].copy()
        for k in range(upper.shape[1]):
            values = np.diagonal(upper, offset=k)[:width]
            bands[start:start+len(values), k] = values
        main = upper[:width, :width].copy()
        if np.min(abs(np.diag(main))) <= np.finfo(float).eps * bound:
            return None
        inv = solve_triangular(main, np.eye(width), check_finite=False)
        blocks.append((start, inv, inv @ upper[:width, width:]))

    r = diags([bands[:n-k, k] for k in range(band_count)], np.arange(band_count), format="csr")
    # Block diagonal inverse plus one neighbouring block gives a sparse Z.
    # For ||I-ZR|| < 1, ||R^-1|| <= ||Z|| / (1-||I-ZR||).
    z = block_diag([inv for _, inv, _ in blocks], format="csr")
    z.eliminate_zeros()
    unit = eye(n, format="csr")
    z = z + (unit - z @ r) @ z
    # Certify rank in column-equilibrated units. Keep the unscaled R
    # and variance blocks for physical state errors and directions.
    z = z.multiply(scales[:, None]).tocsr()
    error = _norm_bound(unit - z @ r.multiply(1./scales))
    condition = _norm_bound(a.multiply(1./scales)) * _norm_bound(z)
    if not error + max(m, n)*np.finfo(float).eps*condition < 1.:
        return None
    return (r, blocks) if rhs is None else (r, blocks, projected)


def band_variances(blocks):
    """Diagonal of R^-1 R^-T from a reverse sweep over adjacent blocks."""
    result = []
    covariance = np.empty((0, 0))
    for _, inv, transfer in reversed(blocks):
        k = transfer.shape[1]
        covariance = inv @ inv.T + transfer @ covariance[:k, :k] @ transfer.T
        result.append(np.diag(covariance))
    return np.concatenate(result[::-1])


def ordered_band_qr(matrix, *, rhs=None):
    """Factor in native order or reduce the structural bandwidth first."""
    direct = band_qr(matrix, rhs=rhs)
    m, n = matrix.shape
    if direct is not None:
        return direct[0], direct[1], np.arange(n), *direct[2:]
    if m < n or n*48 > 2_100_000:
        return None
    pattern = matrix.tocsr(copy=True)
    pattern.sum_duplicates()
    pattern.eliminate_zeros()
    degree = np.diff(pattern.indptr).astype(float)
    if degree.max(initial=0) > 49 or degree @ degree > 12_000_000:
        return None
    pattern.data[:] = 1
    graph = (pattern.T @ pattern).tocsr()
    order = reverse_cuthill_mckee(graph, symmetric_mode=True)
    a = matrix.tocsr()
    for p in (order, order[::-1]):
        qr = band_qr(a[:, p], rhs=rhs)
        if qr is not None:
            return qr[0], qr[1], p, *qr[2:]
    return None



def disjoint_row_rank(matrix):
    """Rank certificate for repeated small supports, before forming the Gram.

    The shortest rows must split into independent groups covering all columns.
    A tall submatrix bounds the minimum singular value from below. For a
    dependent pair we also verify equality on *all* rows, including ties
    between groups. Any other ambiguity goes to the general sparse path.
    """
    m, n = matrix.shape
    sizes = np.diff(matrix.indptr)
    width = int(sizes.min())
    if width < 2 or width > 16 or n % width or m < n:
        return None
    rows = np.flatnonzero(sizes == width)
    if rows.size < n or rows.size*width > 2_000_000:
        return None
    a = matrix.tocsr(copy=True)
    a.sort_indices()
    indices = a.indptr[rows, None] + np.arange(width)
    support = a.indices[indices]
    _, start, group, count = np.unique(support[:, 0], return_index=True,
                                       return_inverse=True, return_counts=True)
    if len(start)*width != n or count.min() < width or count.max()*n > 2_000_000:
        return None
    columns = support[start]
    if (not np.all(support == columns[group])
            or not np.all(np.bincount(columns.ravel(), minlength=n) == 1)):
        return None

    # Normalize measurement units before comparing a local singular value
    # to a global norm bound. Preserve the original matrix for equality tests.
    scale = np.add.reduceat(abs(a.data), a.indptr[:-1])
    if not np.all((scale > 0.) & np.isfinite(scale)):
        return None
    a.data /= np.repeat(scale, sizes)
    order = np.argsort(group, kind="stable")
    pos = np.arange(len(rows)) - np.repeat(np.cumsum(count)-count, count)
    blocks = np.zeros((len(start), count.max(), width))
    blocks[group[order], pos] = a.data[indices[order]]
    s = np.linalg.svd(blocks, compute_uv=False)
    threshold = max(m, n)*np.finfo(float).eps*_norm_bound(a)
    if not np.isfinite(threshold) or not np.isfinite(s).all():
        return None
    weak = columns[s[:, -1] <= threshold]
    if not weak.size:
        return n, 0, np.empty(0), []
    if width != 2 or np.any(s[:, 0] <= threshold):
        return None
    if (matrix[:, weak[:, 0]] - matrix[:, weak[:, 1]]).nnz:
        return None
    return n-len(weak), len(weak), np.empty(0), [(int(i), 1.) for i in weak[:, 1]]


def local_left_inverse_certifies(matrix):
    """Prove full column rank even if some rows join distant graph regions.

    Search for a sparse left inverse of the column-scaled design using
    short incident rows. A failed or expensive search is inconclusive.
    Only the residual and condition bound on the actual design count.
    """
    m, n = matrix.shape
    if m < n or not n:
        return False
    a = matrix.tocsr(copy=True).astype(float, copy=False)
    a.sum_duplicates()
    a.eliminate_zeros()
    scales = np.zeros(n)
    np.maximum.at(scales, a.indices, abs(a.data))
    if not np.all((scales > 0.) & np.isfinite(scales)):
        return False
    a.data /= scales[a.indices]
    width = np.diff(a.indptr)
    columns = a.tocsc()
    # Bound local least-squares work and storage, including Z @ A.
    budget = 12_000_000
    ptr, sources, coefficients = [0], [], []
    for j in range(n):
        rows = columns.indices[columns.indptr[j]:columns.indptr[j+1]]
        sizes = width[rows]
        rows = rows[sizes <= min(32, int(sizes.min())+2)]
        if not rows.size or rows.size > 48:
            return False
        support = np.unique(np.concatenate([a.indices[a.indptr[i]:a.indptr[i+1]] for i in rows]))
        budget -= rows.size * support.size * min(rows.size, support.size)
        if budget < 0 or support.size > 96 or len(sources) > 1_000_000:
            return False
        local = np.zeros((support.size, rows.size))
        for k, i in enumerate(rows):
            sl = slice(a.indptr[i], a.indptr[i+1])
            local[np.searchsorted(support, a.indices[sl]), k] = a.data[sl]
        unit = np.zeros(support.size)
        unit[np.searchsorted(support, j)] = 1.
        coeff = np.linalg.lstsq(local, unit, rcond=None)[0]
        if not np.linalg.norm(local @ coeff - unit) < .1:
            return False
        sources.extend(rows)
        coefficients.extend(coeff)
        ptr.append(len(sources))
    z = csr_matrix((coefficients, sources, ptr), shape=(n, m))
    defect = _norm_bound(eye(n, format="csr") - z @ a)
    return bool(defect + max(m, n)*np.finfo(float).eps*_norm_bound(z)*_norm_bound(a) < 1.)
