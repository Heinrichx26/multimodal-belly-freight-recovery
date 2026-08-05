"""Generic robust time-feasible multimodal network recovery tools.

The package is intentionally independent from the earlier Transportation
Research Part D implementation.  It contains the model objects, scenario
construction, an open-solver extensive-form benchmark, and an
incumbent-separation Benders solver used by the Omega transfer experiments.
"""

from .types import (
    Demand,
    FirstStageDecision,
    NetworkInstance,
    Path,
    Resource,
    Scenario,
    TimeArc,
    TimeNode,
)
from .paths import enumerate_time_feasible_paths, pareto_filter_paths
from .dominance import (
    ConvexDominanceCertificate,
    apply_convex_dominance,
    convex_dominance_filter_paths,
    find_convex_dominance_certificates,
)
from .scenarios import BudgetUncertainty, generate_budget_scenarios
from .extensive import ExtensiveFormSolution, solve_extensive_form
from .benders import BendersSolution, solve_branch_and_benders_cut
from .service_envelope import (
    EnvelopeSupportCertificate,
    envelope_support_certificate,
    support_upper_bound,
)

__all__ = [
    "BendersSolution",
    "BudgetUncertainty",
    "ConvexDominanceCertificate",
    "Demand",
    "EnvelopeSupportCertificate",
    "ExtensiveFormSolution",
    "FirstStageDecision",
    "NetworkInstance",
    "Path",
    "Resource",
    "Scenario",
    "TimeArc",
    "TimeNode",
    "apply_convex_dominance",
    "convex_dominance_filter_paths",
    "enumerate_time_feasible_paths",
    "envelope_support_certificate",
    "find_convex_dominance_certificates",
    "generate_budget_scenarios",
    "pareto_filter_paths",
    "solve_branch_and_benders_cut",
    "solve_extensive_form",
    "support_upper_bound",
]
