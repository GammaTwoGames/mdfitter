import numpy as np
from typing import Dict, Tuple, List
import parmed as pmd


def map_parsys_indices_to_atom_types(
    prmtop_file: str,
    parsys: List
) -> Dict[Tuple[int, int], List[List[str]]]:
    """
    For each (list_idx, pos) in parsys[1], retrieve ALL atom type combinations
    that correspond to this numeric parameter.

    Args:
        prmtop_file: Path to the Amber prmtop file used to build parsys.
        parsys: The parsys list obtained from prmtop_to_parsys.

    Returns:
        Dictionary mapping (list_idx, pos) -> list of lists of atom type strings.
        For example, a bond parameter might map to [['c3','c3'], ['c3','c2']]
        if the same force constant appears for two different bond types.
        If no match found, the value is an empty list.
    """
    # Load structure and extract parameters with atom types
    parm = pmd.load_file(prmtop_file)
    bonds, angles, dihedrals = extract_parameters(parm)

    # Helper to find all entries matching target values
    def find_entries(entries, target_vals, tol=1e-4):
        matches = []
        for entry in entries:
            vals = entry[1]
            if len(vals) != len(target_vals):
                continue
            if all(np.isclose(v, t, atol=tol, rtol=1e-4) for v, t in zip(vals, target_vals)):
                matches.append(entry[0])
        return matches

    result = {}

    # Bonds (list_idx 0,1)
    for pos in range(len(parsys[1][0])):
        k = parsys[1][0][pos]
        req = parsys[1][1][pos]
        types = find_entries(bonds, [k, req])
        result[(0, pos)] = types
        result[(1, pos)] = types

    # Angles (list_idx 2,3) – convert theta from rad to deg
    for pos in range(len(parsys[1][2])):
        k = parsys[1][2][pos]
        theta_rad = parsys[1][3][pos]
        theta_deg = theta_rad * 180.0 / np.pi
        types = find_entries(angles, [k, theta_deg])
        result[(2, pos)] = types
        result[(3, pos)] = types

    # Dihedrals (list_idx 4,5,6) – convert phase from rad to deg
    for pos in range(len(parsys[1][4])):
        k = parsys[1][4][pos]
        per = parsys[1][5][pos]
        phase_rad = parsys[1][6][pos]
        phase_deg = phase_rad * 180.0 / np.pi
        types = find_entries(dihedrals, [k, per, phase_deg])
        result[(4, pos)] = types
        result[(5, pos)] = types
        result[(6, pos)] = types

    return result

import os
import copy
import numpy as np
from typing import List, Optional, Dict, Any


def compute_parameter_sensitivity(
    parsys: List,
    list_idx: int,
    contributions: List[Dict],
    preloaded: Dict[str, Any],
    template_prmtop: str,
    temp_dir: str = 'temp_sensitivity',
    relative_step: float = 0.001,
    contributions_val: Optional[List[Dict]] = None,
    preloaded_val: Optional[Dict[str, Any]] = None,
    verbose: bool = True,
) -> np.ndarray:
    """
    Compute the change in loss when each parameter in parsys[1][list_idx] is increased by relative_step.

    Args:
        parsys: Current parameter structure.
        list_idx: Index in parsys[1] (0..6).
        contributions: List of contributions for loss calculation.
        preloaded: Preloaded data for contributions.
        template_prmtop: Path to the combined prmtop template.
        temp_dir: Directory for temporary files.
        relative_step: Fractional increase (e.g., 0.001 = 0.1%).
        contributions_val: Optional validation contributions (if needed for loss).
        preloaded_val: Optional preloaded data for validation contributions.
        verbose: If True, print progress.

    Returns:
        Array of sensitivities: loss_perturbed - loss_original for each parameter.
    """
    os.makedirs(temp_dir, exist_ok=True)

    # Compute original loss (using full data, or optionally validation)
    # For consistency, we compute loss once on the same data as will be used for perturbations.
    # We'll use contributions and preloaded (the training set) for sensitivity.
    temp_combined = os.path.join(temp_dir, 'combined_orig.prmtop')
    parsys_to_prmtop(template_prmtop, temp_combined, parsys)
    split_combined_prmtop(temp_combined, contributions, temp_dir)
    loss_original = compute_loss(contributions, preloaded, temp_prmtop_dir=temp_dir)

    n_params = len(parsys[1][list_idx])
    sensitivities = np.zeros(n_params)

    for pos in range(n_params):
        # Create a copy with increased parameter
        parsys_copy = copy.deepcopy(parsys)
        original_val = parsys_copy[1][list_idx][pos]
        parsys_copy[1][list_idx][pos] = original_val * (1.0 + relative_step)

        # Write temporary prmtop
        temp_combined = os.path.join(temp_dir, f'combined_{list_idx}_{pos}.prmtop')
        parsys_to_prmtop(template_prmtop, temp_combined, parsys_copy)
        split_combined_prmtop(temp_combined, contributions, temp_dir)

        # Compute loss
        loss_perturbed = compute_loss(contributions, preloaded, temp_prmtop_dir=temp_dir)
        sensitivities[pos] = loss_perturbed - loss_original

        if verbose:
            print(f"list_idx={list_idx}, pos={pos+1}/{n_params}, "
                  f"orig={original_val:.4f}, delta_loss={sensitivities[pos]:.6f}")

    return sensitivities

import numpy as np
from typing import List, Union


def select_top_indices_by_sensitivity(
    sensitivities: Union[List[float], np.ndarray],
    k: float = 0.9
) -> List[int]:
    """
    Select the smallest set of indices whose cumulative absolute sensitivity
    accounts for at least a fraction k of the total absolute sensitivity.

    Args:
        sensitivities: Array of sensitivity values (e.g., from compute_parameter_sensitivity).
        k: Fraction of total absolute sensitivity to cover (0 < k <= 1).

    Returns:
        List of indices (positions in the original array) that together contribute
        at least k of the total absolute sensitivity.
    """
    sens = np.asarray(sensitivities)
    abs_sens = np.abs(sens)
    total = np.sum(abs_sens)
    if total == 0:
        return []

    # Sort indices by descending absolute sensitivity
    sorted_indices = np.argsort(abs_sens)[::-1]
    cumsum = np.cumsum(abs_sens[sorted_indices])
    n = np.searchsorted(cumsum, k * total) + 1
    return sorted_indices[:n].tolist()

import copy
import os
from typing import List, Tuple, Any, Dict
from mdfitter.loss import scan_parameter, parsys_to_prmtop, split_combined_prmtop, compute_loss


def evaluate_parameter_impact(
    param_indices: List[Tuple[int, int, int, float]],
    parsys: List,
    contributions_train: List[Dict],
    preloaded_train: Dict[str, Any],
    contributions_val: List[Dict],
    preloaded_val: Dict[str, Any],
    template_prmtop: str,
    temp_dir: str = 'temp_eval',
    n_points: int = 7,
    plot: bool = False,
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """
    For each parameter, find its optimal value via scan on training data,
    then compute the loss change on validation data.

    Args:
        param_indices: List of (i, j, k, bond_range) for parameters to evaluate.
        parsys: Current parameter structure.
        contributions_train, preloaded_train: Training data.
        contributions_val, preloaded_val: Validation data.
        template_prmtop: Path to combined prmtop template.
        temp_dir: Directory for temporary files.
        n_points: Number of points in scan (default 7).
        plot: Whether to show scan plots.
        verbose: Print progress.

    Returns:
        List of dicts, each with keys:
            'idx': (i, j, k, bond_range)
            'optimal_value': value found by scan
            'loss_change': validation loss change (loss_opt - loss_initial)
    """
    os.makedirs(temp_dir, exist_ok=True)

    # Initial validation loss (using current parsys)
    temp_combined = os.path.join(temp_dir, 'combined_initial.prmtop')
    parsys_to_prmtop(template_prmtop, temp_combined, parsys)
    split_combined_prmtop(temp_combined, contributions_val, temp_dir)
    loss_initial = compute_loss(contributions_val, preloaded_val, temp_prmtop_dir=temp_dir)
    if verbose:
        print(f"Initial validation loss: {loss_initial:.6f}")

    results = []
    for idx, param_idx in enumerate(param_indices):
        if verbose:
            print(f"\nProcessing {idx+1}/{len(param_indices)}: {param_idx}")

        # Scan the parameter on training data
        scan_result = scan_parameter(
            idx=param_idx,
            parsys=parsys,
            contributions=contributions_train,
            preloaded=preloaded_train,
            template_prmtop=template_prmtop,
            temp_dir=temp_dir,
            n_points=n_points,
            plot=plot
        )
        opt_val = scan_result['optimal_value']

        # Create a copy with the optimal value
        parsys_temp = copy.deepcopy(parsys)
        i, j, k, _ = param_idx
        parsys_temp[i][j][k] = opt_val

        # Compute validation loss after update
        temp_combined = os.path.join(temp_dir, f'combined_{idx}.prmtop')
        parsys_to_prmtop(template_prmtop, temp_combined, parsys_temp)
        split_combined_prmtop(temp_combined, contributions_val, temp_dir)
        loss_opt = compute_loss(contributions_val, preloaded_val, temp_prmtop_dir=temp_dir)

        loss_change = loss_opt - loss_initial
        if verbose:
            print(f"  Optimal value: {opt_val:.6f}, validation loss change: {loss_change:+.6f}")

        results.append({
            'idx': param_idx,
            'optimal_value': opt_val,
            'loss_change': loss_change,
        })

    return results

import copy
import os
from typing import List, Tuple, Any, Dict
from mdfitter.loss import scan_parameter, parsys_to_prmtop, split_combined_prmtop, compute_loss


def evaluate_parameter_impact(
    param_indices: List[Tuple[int, int, int, float]],
    parsys: List,
    contributions_train: List[Dict],
    preloaded_train: Dict[str, Any],
    contributions_val: List[Dict],
    preloaded_val: Dict[str, Any],
    template_prmtop: str,
    temp_dir: str = 'temp_eval',
    n_points: int = 7,
    plot: bool = False,
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """
    For each parameter, find its optimal value via scan on training data,
    then compute the loss change on validation data.

    Important: The prmtop file is built using all molecules from both
    training and validation contributions (to ensure consistent ordering).
    Validation loss is computed only on validation contributions.

    Args:
        param_indices: List of (i, j, k, bond_range) for parameters to evaluate.
        parsys: Current parameter structure.
        contributions_train, preloaded_train: Training data.
        contributions_val, preloaded_val: Validation data.
        template_prmtop: Path to combined prmtop template.
        temp_dir: Directory for temporary files.
        n_points: Number of points in scan (default 7).
        plot: Whether to show scan plots.
        verbose: Print progress.

    Returns:
        List of dicts, each with keys:
            'idx': (i, j, k, bond_range)
            'optimal_value': value found by scan
            'loss_change': validation loss change (loss_opt - loss_initial)
    """
    os.makedirs(temp_dir, exist_ok=True)

    # Combine all contributions for prmtop construction
    all_contributions = contributions_train + contributions_val

    # Initial validation loss (using current parsys)
    temp_combined = os.path.join(temp_dir, 'combined_initial.prmtop')
    parsys_to_prmtop(template_prmtop, temp_combined, parsys)
    split_combined_prmtop(temp_combined, all_contributions, temp_dir)
    loss_initial = compute_loss(contributions_val, preloaded_val, temp_prmtop_dir=temp_dir)
    if verbose:
        print(f"Initial validation loss: {loss_initial:.6f}")

    results = []
    for idx, param_idx in enumerate(param_indices):
        if verbose:
            print(f"\nProcessing {idx+1}/{len(param_indices)}: {param_idx}")

        # Scan the parameter on training data
        scan_result = scan_parameter(
            indices=param_idx,
            parsys=parsys,
            contributions=all_contributions,
            preloaded=preloaded_train,
            template_prmtop=template_prmtop,
            temp_dir=temp_dir,
            n_points=n_points,
            plot=plot
        )
        opt_val = scan_result['optimal_value']

        # Create a copy with the optimal value
        parsys_temp = copy.deepcopy(parsys)
        i, j, k, _ = param_idx
        parsys_temp[i][j][k] = opt_val

        # Compute validation loss after update (prmtop built from all contributions)
        temp_combined = os.path.join(temp_dir, f'combined_{idx}.prmtop')
        parsys_to_prmtop(template_prmtop, temp_combined, parsys_temp)
        split_combined_prmtop(temp_combined, all_contributions, temp_dir)
        loss_opt = compute_loss(contributions_val, preloaded_val, temp_prmtop_dir=temp_dir)

        loss_change = loss_opt - loss_initial
        if verbose:
            print(f"  Optimal value: {opt_val:.6f}, validation loss change: {loss_change:+.6f}")

        results.append({
            'idx': param_idx,
            'optimal_value': opt_val,
            'loss_change': loss_change,
        })

    return results
