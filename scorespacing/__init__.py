"""Tools for studying score spacing in visual token pruning."""

from .calibrate import (
    CALIBRATION_MODES,
    PARAMETER_FREE_CALIBRATIONS,
    PARAMETERIZED_CALIBRATIONS,
    calibrate_scores,
    canonical_calibration_name,
    fit_power_law,
    midrank01,
    minmax01,
    parse_calibration_spec,
)
from .provenance import (
    assert_same_hardware_provenance,
    check_directory_hardware_consistency,
    check_hardware_compatibility,
    collect_hardware_provenance,
    resolve_model_attn_impl,
)
from .selectors import (
    CUDAGraphDPPSolver,
    select_agilepruner,
    select_cdpruner_l0,
    select_dart,
    select_divprune,
    select_dpp,
    select_mmr,
    select_scope,
    select_topk,
    solve_dpp_branchfree,
)
from .spacing import replacement_rate

__all__ = [
    "replacement_rate",
    "CALIBRATION_MODES",
    "PARAMETER_FREE_CALIBRATIONS",
    "PARAMETERIZED_CALIBRATIONS",
    "CUDAGraphDPPSolver",
    "assert_same_hardware_provenance",
    "calibrate_scores",
    "canonical_calibration_name",
    "check_directory_hardware_consistency",
    "check_hardware_compatibility",
    "collect_hardware_provenance",
    "fit_power_law",
    "midrank01",
    "minmax01",
    "parse_calibration_spec",
    "resolve_model_attn_impl",
    "select_agilepruner",
    "select_cdpruner_l0",
    "select_dart",
    "select_divprune",
    "select_dpp",
    "select_mmr",
    "select_scope",
    "select_topk",
    "solve_dpp_branchfree",
]
