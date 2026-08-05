from __future__ import annotations

import scipy


SOLVER_NAME = "HiGHS via scipy.optimize.milp"
SOLVER_VERSION = f"SciPy {scipy.__version__}"


def solver_metadata() -> dict[str, str]:
    """Return the open-source solver identity stored with each experiment."""

    return {"solver": SOLVER_NAME, "solver_version": SOLVER_VERSION}
