import numpy as np
import json
from typing import Dict, Any
from enum import Enum


class Status(Enum):
    STABLE = "STABLE"
    UNSTABLE = "UNSTABLE"
    NEUTRAL = "NEUTRALLY STABLE"
    TRIVIAL = "STABLE (trivial case)"
    TRANSVERSAL_PERTURBATIONS = "UNSTABLE (due to transversal perturbations)"


def _analyze_tangential(
    p_active: np.ndarray, c_active: np.ndarray, n: int, lambda_val: float
) -> Dict[str, Any]:
    """
    Helper function to analyze tangential stability
    for active components.
    """
    J_active = np.zeros((len(p_active), len(p_active)))
    z = n - 1 + lambda_val

    inner_term = lambda_val - c_active * p_active
    off_diagonal_term = -np.outer(p_active, inner_term) / z
    diagonal_term = 1 - (2 * lambda_val * p_active) / z

    J_active[:, :] = off_diagonal_term
    np.fill_diagonal(J_active, diagonal_term)

    eigenvalues = np.linalg.eigvals(J_active)
    spectral_radius = np.max(np.abs(eigenvalues))

    if spectral_radius < 1:
        conclusion = Status.STABLE
    else:
        conclusion = Status.UNSTABLE

    return {
        "conclusion": conclusion.value,
        "spectral_radius": round(spectral_radius, 6),
    }


def _analyze_transversal(
    zero_idx: np.ndarray, c_values: np.ndarray, n: int, lambda_val: float
) -> Dict[str, Any]:
    """
    Helper function to analyze transversal stability
    for zero components.
    """
    z_boundary = n - 1 + lambda_val
    normal_eigenvalues = {}
    is_unstable = False

    for i in zero_idx:
        lambda_norm = (n - 1 + c_values[i]) / z_boundary
        normal_eigenvalues[f"p_{i}"] = round(lambda_norm, 6)
        if lambda_norm > 1:
            is_unstable = True

    conclusion = Status.UNSTABLE if is_unstable else Status.STABLE

    return {"conclusion": conclusion.value, "normal_eigenvalues": normal_eigenvalues}


def get_stability_analysis(
    p_point_to_analyze: np.ndarray, c_values: np.ndarray
) -> Dict[str, Any]:
    """
    Performs a full stability analysis for a GIVEN point p,
    not necessarily an equilibrium point.
    """
    n = len(c_values)
    res = {}

    lambda_val = np.sum(c_values * p_point_to_analyze * (1 - p_point_to_analyze))

    active_mask = p_point_to_analyze > 1e-9
    active_idx = np.flatnonzero(active_mask)

    if active_idx.size > 0:
        res["tangential_stability"] = _analyze_tangential(
            p_point_to_analyze[active_mask], c_values[active_mask], n, lambda_val
        )
    else:
        res["tangential_stability"] = {"conclusion": Status.TRIVIAL.value}

    zero_idx = np.flatnonzero(~active_mask)
    if zero_idx.size > 0:
        res["transversal_stability"] = _analyze_transversal(
            zero_idx, c_values, n, lambda_val
        )

    transversal_status = res.get("transversal_stability", {}).get("conclusion")
    if transversal_status == Status.UNSTABLE.value:
        res["conclusion"] = Status.TRANSVERSAL_PERTURBATIONS
    else:
        res["conclusion"] = res["tangential_stability"]["conclusion"]

    return res


if __name__ == "__main__":
    # Define parameters for the unstable "what-if" scenario
    c_values_input = np.array([0.8, 0.1, 0.9])
    p_to_test_input = np.array([0.470588, 0.0, 0.529412])

    stability_results = get_stability_analysis(p_to_test_input, c_values_input)

    results_to_save = {
        "analysis_info": {
            "point_analyzed": p_to_test_input.tolist(),
            "parameters_c": c_values_input.tolist(),
        },
        "stability_results": stability_results,
    }

    output_filename = "stability_analysis.json"
    with open(output_filename, "w", encoding="utf-8") as f:
        json.dump(results_to_save, f, indent=4)
