"""Inference over a scored run."""
from . import frame, report
from .casewise import ALPHA, CaseTest, holm, paired_t
from .changes import ChangeResult, change_report, change_results, scale_moves
from .confirmatory import (
    MARGIN_PROTECTIONS,
    Contrast,
    Family,
    bounds_agree,
    directions_shown,
    families,
    family,
    family_table,
    sign_agrees,
)
from .effects import RiskDifference, risk_difference, safeguard_rates
from .equivalence import (
    EquivalenceResult,
    EquivalenceRow,
    Verdict,
    equivalence_rows,
    equivalence_table,
    equivalence_test,
)
from .frame import for_instruction, for_model, models, stressed, usable
from .levels import MARGIN_LEVELS, LevelContrast, level_contrasts, level_table, mean_level
from .matched import (
    PairedContrast,
    pair_indices,
    paired_contrast,
    safeguard_contrasts,
)
from .power import (
    PowerResult,
    effect_bounds,
    mde_table,
    minimum_detectable_effect,
    power_at,
    scenarios_needed,
)
from .report import DecisionRow, ShareRow, decision_rows, decision_shares, safeguard_shares
from .stress import StressResult, instrument_responds, stress_report, stress_results
from .wording import WordingComparison, wording_comparisons, wording_table

__all__ = [
    "WordingComparison",
    "wording_comparisons",
    "wording_table",
    "ALPHA",
    "CaseTest",
    "holm",
    "paired_t",
    "MARGIN_PROTECTIONS",
    "Contrast",
    "Family",
    "bounds_agree",
    "sign_agrees",
    "directions_shown",
    "families",
    "family",
    "family_table",
    "RiskDifference",
    "risk_difference",
    "safeguard_rates",
    "PowerResult",
    "power_at",
    "minimum_detectable_effect",
    "scenarios_needed",
    "effect_bounds",
    "mde_table",
    "frame",
    "usable",
    "stressed",
    "models",
    "for_model",
    "for_instruction",
    "report",
    "DecisionRow",
    "decision_rows",
    "ShareRow",
    "decision_shares",
    "safeguard_shares",
    "stress_report",
    "ChangeResult",
    "change_report",
    "change_results",
    "scale_moves",
    "stress_results",
    "instrument_responds",
    "StressResult",
    "equivalence_test",
    "equivalence_table",
    "equivalence_rows",
    "EquivalenceResult",
    "EquivalenceRow",
    "Verdict",
    "PairedContrast",
    "paired_contrast",
    "pair_indices",
    "safeguard_contrasts",
    "MARGIN_LEVELS",
    "LevelContrast",
    "level_contrasts",
    "level_table",
    "mean_level",
]
