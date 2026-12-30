"""Profile the first five damped normal factorizations only. No solver file is changed."""
import csv
import sys
import time
from unittest.mock import patch

from lfcore import solver_common
from scan import ROOT
from continuation import prepare


class SampleComplete(BaseException):
    """Stop profiling at the requested factor count, outside the LM retry path."""


def main():
    case = prepare(ROOT / "ac_grid/case13659_pegase/scenarios/sc1_heavy_load")
    legacy = "--legacy" in sys.argv
    count = 0
    factor = solver_common.splu
    solve = solver_common._solve_damped_normal
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["mode", "step", "matrix_nnz", "factor_nnz", "seconds"])

    def timed(a, **kwargs):
        nonlocal count
        if count == 5:
            raise SampleComplete()
        if legacy:
            kwargs = dict(permc_spec="MMD_AT_PLUS_A")
        start = time.perf_counter()
        lu = factor(a, **kwargs)
        duration = time.perf_counter() - start
        count += 1
        writer.writerow(["legacy" if legacy else "symmetric", count, a.nnz, lu.nnz, duration])
        return lu

    def measured(matrix, rhs):
        with patch.object(solver_common, "splu", timed):
            return solve(matrix, rhs)

    with patch.object(solver_common, "_solve_damped_normal", measured):
        try:
            case.run()
        except SampleComplete:
            pass
    assert count == 5


if __name__ == "__main__":
    main()
