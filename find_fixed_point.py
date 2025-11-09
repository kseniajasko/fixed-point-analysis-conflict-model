import numpy as np
import json
from typing import List, Optional, Set, Tuple, Dict, Any


def calculate_equilibrium_point(
    c_values: List[float], p_initial: Optional[List[float]] = None
) -> Tuple[np.ndarray, float, Set[int]]:
    """
    Calculates the coordinates of the equilibrium
    fixed point p^\infty for the dynamical system.
    """
    c_values = np.array(c_values)
    n = len(c_values)

    # Step 1: Determine the initial set of active indices (M_0)
    if p_initial is not None:
        initial_active_indices = {k for k, p_k in enumerate(p_initial) if p_k > 0}
    else:
        initial_active_indices = set(range(n))

    # Step 2: Find the equilibrium set M* through iteration
    candidate_set = initial_active_indices.copy()

    while True:
        previous_set = candidate_set.copy()
        num_active = len(candidate_set)

        if num_active <= 1:
            current_lambda = 0.0
        else:
            active_c = c_values[list(candidate_set)]
            sum_inv_c = np.sum(1.0 / active_c)
            current_lambda = (num_active - 1) / sum_inv_c

        candidate_set = {k for k in candidate_set if c_values[k] > current_lambda}

        if candidate_set == previous_set:
            break

    equilibrium_set = candidate_set
    final_lambda = current_lambda

    # Step 3: Calculate the coordinates of the fixed point p^\infty
    p_infinity = np.zeros(n)
    if equilibrium_set:
        indices = list(equilibrium_set)
        p_infinity[indices] = 1.0 - final_lambda / c_values[indices]

    return p_infinity, final_lambda, equilibrium_set


if __name__ == "__main__":
    # Define initial vector p^0 and set of parameters
    p_initial = [0.0, 0.5, 0.2, 0.3]
    c_values = [0.7, 0.8, 0.9, 0.3]

    p_final, lambda_val, m_star = calculate_equilibrium_point(c_values, p_initial)

    results = {
        "equilibrium_set_M_star": sorted(list(m_star)),
        "final_threshold_lambda": round(float(lambda_val), 6),
        "equilibrium_vector_p_infinity": np.round(p_final, 6).tolist(),
    }

    output_filename = "equilibrium_analysis_results.json"
    with open(output_filename, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)
