import os
import glob
import numpy as np
from typing import List, Dict, Any, Tuple

from mdfitter.file_utils import read_file

import parmed as pmd


def preload_energy_data(xyz_dir: str) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    Preload QM energies and coordinates from a directory of XYZ files.
    Energy is expected in the second line, after any '#' comment.
    """
    xyz_files = sorted(glob.glob(os.path.join(xyz_dir, "*.xyz")))
    qm_energies = []
    coordinates_list = []

    for fname in xyz_files:
        with open(fname) as f:
            f.readline()  # skip atom count
            line2 = f.readline().strip()
            # Remove everything after '#' if present
            if '#' in line2:
                line2 = line2.split('#')[0]
            # Take the last token as energy
            tokens = line2.split()
            if not tokens:
                continue
            try:
                energy = float(tokens[-1])
            except ValueError:
                continue

        # Read coordinates (skip first two lines)
        lines = read_file(fname)[2:]
        coords = []
        for line in lines:
            parts = line.split()
            if len(parts) >= 4:
                x, y, z = map(float, parts[1:4])
                coords.append([x, y, z])
        if len(coords) == 0:
            continue

        qm_energies.append(energy)
        coordinates_list.append(np.array(coords))

    if not qm_energies:
        raise ValueError(f"No valid energy data found in {xyz_dir}")

    return np.array(qm_energies), coordinates_list


def preload_geometry_data(ref_xyz: str) -> np.ndarray:
    """
    Preload reference geometry from a single XYZ file.

    Args:
        ref_xyz: path to XYZ file with QM-optimised geometry.

    Returns:
        ref_coords: numpy array of shape (n_atoms, 3) in Angstrom.
    """
    lines = read_file(ref_xyz)[2:]  # skip header
    coords = []
    for line in lines:
        parts = line.split()
        if len(parts) >= 4:
            x, y, z = map(float, parts[1:4])
            coords.append([x, y, z])
    if not coords:
        raise ValueError(f"No coordinates found in {ref_xyz}")
    return np.array(coords)

import os
import numpy as np
from typing import List, Dict, Any, Tuple
from mdfitter.file_utils import read_file



def preload_all_contributions(contributions: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Preload data for all contributions in the configuration.

    Args:
        contributions: list of contribution dicts (as defined in the config).

    Returns:
        preloaded: dict with same keys as contributions, each containing:
            - 'type': original type
            - 'metric', 'weight'
            - for 'energy': 'qm_energies' (np.ndarray), 'coordinates_list' (list of np.ndarray)
            - for 'geometry': 'ref_coords' (np.ndarray), 'pairs' (list of tuples), 
              and optionally 'distance_threshold' if pairs='auto'.
    """
    preloaded = {}
    for i, contrib in enumerate(contributions):
        key = contrib.get('name', f'contrib_{i}')
        typ = contrib['type']
        data = {
            'type': typ,
            'metric': contrib.get('metric', 'mse' if typ == 'energy' else 'distance'),
            'weight': contrib.get('weight', 1.0),
        }
        if typ == 'energy':
            qm_energies, coords_list = preload_energy_data(contrib['xyz_dir'])
            data['qm_energies'] = qm_energies
            data['coordinates_list'] = coords_list
        elif typ == 'geometry':
            ref_coords = preload_geometry_data(contrib['ref_xyz'])
            data['ref_coords'] = ref_coords
            # Handle 'pairs' key: can be list of tuples or 'auto'
            pairs = contrib.get('pairs')
            if pairs is None:
                raise ValueError(f"Geometry contribution '{key}' must contain 'pairs' key")
            if isinstance(pairs, str) and pairs.lower() == 'auto':
                # Auto-generate pairs based on distance threshold
                threshold = contrib.get('distance_threshold', 5.0)  # default 5 Å
                n_atoms = len(ref_coords)
                auto_pairs = []
                for i in range(n_atoms):
                    for j in range(i+1, n_atoms):
                        dist = np.linalg.norm(ref_coords[i] - ref_coords[j])
                        if dist <= threshold:
                            auto_pairs.append((i, j))
                data['pairs'] = auto_pairs
                if contrib.get('verbose', False):
                    print(f"Auto-generated {len(auto_pairs)} pairs with distance <= {threshold} Å for '{key}'")
            elif isinstance(pairs, list):
                data['pairs'] = pairs
            else:
                raise ValueError(f"Invalid 'pairs' for geometry contribution '{key}': must be list or 'auto'")
        else:
            raise ValueError(f"Unknown contribution type: {typ}")
        preloaded[key] = data
    return preloaded

from openmm import app, unit, Platform, Context, Vec3
from openmm.openmm import LangevinIntegrator
import numpy as np


def _get_system(prmtop_file, system_cache=None):
    """Load or retrieve cached AmberPrmtopFile and system."""
    if system_cache is None:
        system_cache = {}
    if prmtop_file not in system_cache:
        prmtop = app.AmberPrmtopFile(prmtop_file)
        system = prmtop.createSystem(
            nonbondedMethod=app.NoCutoff,
            nonbondedCutoff=1.0 * unit.nanometers,
            constraints = None
        )
        system_cache[prmtop_file] = (prmtop.topology, system)
    return system_cache[prmtop_file]


def compute_mm_energies(prmtop_file, coordinates_list, system_cache=None):
    """
    Compute MM potential energies for a list of coordinate sets.

    Args:
        prmtop_file: path to Amber prmtop file.
        coordinates_list: list of numpy arrays, each of shape (n_atoms, 3) in Angstrom.
        system_cache: optional dict for caching systems (advanced).

    Returns:
        numpy array of MM energies in kcal/mol.
    """
    topology, system = _get_system(prmtop_file, system_cache)

    integrator = LangevinIntegrator(300 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picoseconds)
    platform = Platform.getPlatformByName('CPU')
    context = Context(system, integrator, platform)

    mm_energies = []
    for coords in coordinates_list:
        # Convert from Angstrom to nanometers
        positions = [Vec3(x/10, y/10, z/10) for x, y, z in coords]
        context.setPositions(positions)
        state = context.getState(getEnergy=True)
        energy_kj = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        energy_kcal = energy_kj / 4.184
        mm_energies.append(energy_kcal)

    del context, integrator
    return np.array(mm_energies)

def prmtop_to_parsys(file):
    """
    Extract all force field parameters from an Amber prmtop file into a structured list.

    The returned structure contains two main blocks:
        [0]: atomic parameters - [charges, LJ_depth, LJ_radius]
        [1]: bond parameters - [bond_k, bond_req, angle_k, angle_req, dihedral_k, dihedral_per, dihedral_phase]

    Args:
        file: Path to input Amber prmtop file.

    Returns:
        list: Structured parameter list compatible with parsys_to_prmtop.
    """
    import parmed as pmd
    prmtop = pmd.load_file(file)
    
    LJ_depth = prmtop.LJ_depth
    LJ_radius = prmtop.LJ_radius

    charge = [atom.charge for atom in prmtop.atoms]

    bond_k = prmtop.parm_data['BOND_FORCE_CONSTANT']
    bond_req = prmtop.parm_data['BOND_EQUIL_VALUE']

    angle_k = prmtop.parm_data['ANGLE_FORCE_CONSTANT']
    angle_req = prmtop.parm_data['ANGLE_EQUIL_VALUE']

    dihedral_k = prmtop.parm_data['DIHEDRAL_FORCE_CONSTANT']
    dihedral_per = prmtop.parm_data['DIHEDRAL_PERIODICITY']
    dihedral_phase = prmtop.parm_data['DIHEDRAL_PHASE']

    parsys = [[charge, LJ_depth, LJ_radius], 
              [bond_k, bond_req, angle_k, angle_req, dihedral_k, dihedral_per, dihedral_phase]]
    
    return parsys


def parsys_to_prmtop(file_in, file_out, parsys):
    """
    Write modified force field parameters into a new Amber prmtop file.

    The input parsys structure must match the format produced by prmtop_to_parsys:
        [0]: [charges (list), LJ_depth (list), LJ_radius (list)]
        [1]: [bond_k, bond_req, angle_k, angle_req, dihedral_k, dihedral_per, dihedral_phase] (all lists)

    Args:
        file_in: Path to template Amber prmtop file.
        file_out: Path where modified prmtop will be saved.
        parsys: Parameter structure obtained from prmtop_to_parsys.

    Notes:
        - Bond and angle equilibrium values are converted from radians to degrees for ParmEd.
        - Dihedral phase is assumed to be in degrees (as stored in prmtop).
        - LJ parameters are recalculated after modification.
        - Existing file_out is removed if present.
    """
    import os
    import numpy as np
    import parmed as pmd

    prmtop = pmd.load_file(file_in)

    # --- Atomic parameters ---
    prmtop.LJ_depth = parsys[0][1]
    prmtop.LJ_radius = parsys[0][2]
    for i, atom in enumerate(prmtop.atoms):
        atom.charge = parsys[0][0][i]

    # --- Bond parameters ---
    for i in range(len(parsys[1][0])):
        prmtop.bond_types[i].k = parsys[1][0][i]
        prmtop.bond_types[i].req = parsys[1][1][i]

    # --- Angle parameters ---
    for i in range(len(parsys[1][2])):
        prmtop.angle_types[i].k = parsys[1][2][i]
        prmtop.angle_types[i].theteq = parsys[1][3][i] * 180 / np.pi  # convert radians → degrees

    # --- Dihedral parameters ---
    for i in range(len(parsys[1][4])):
        prmtop.dihedral_types[i].phi_k = parsys[1][4][i]
        prmtop.dihedral_types[i].per  = int(parsys[1][5][i])          # periodicity (integer)
        prmtop.dihedral_types[i].phase = parsys[1][6][i] * 180 / np.pi               # convert radians → degrees

    prmtop.recalculate_LJ()

    # Remove old file if exists
    try:
        os.remove(file_out)
    except FileNotFoundError:
        pass

    prmtop.save(file_out)

from mdfitter.amber_wrapper import build_combined_system

def build_combined_from_contributions(contributions, output_dir, forcefield='gaff2', extra_frcmods=None):
    """
    Build a combined Amber prmtop/inpcrd from a list of contribution dictionaries.

    Args:
        contributions: list of dicts, each must contain 'mol2' (path to charged mol2).
                       Optionally may contain 'frcmod' (path to frcmod file or list).
        output_dir: directory where combined files will be saved.
        forcefield: force field name (e.g., 'gaff2').
        extra_frcmods: optional list of frcmod files to load for all molecules.

    Returns:
        dict with 'prmtop' and 'inpcrd' paths.
    """
    molecule_list = []
    for c in contributions:
        mol2 = c.get('mol2')
        if not mol2:
            raise ValueError("Each contribution must contain 'mol2' key")
        frcmod = c.get('frcmod')
        entry = {'mol2': mol2}
        if frcmod is not None:
            entry['frcmod'] = frcmod
        molecule_list.append(entry)
        
    return build_combined_system(molecule_list, output_dir, forcefield, extra_frcmods=extra_frcmods)

import numpy as np
import matplotlib.pyplot as plt

import numpy as np

HARTREE_TO_KCAL = 627.509

def compute_loss(contributions, preloaded, temp_prmtop_dir='temp_prmtops', verbose=False, plot=False, plot_dir=None):
    """
    Compute total weighted loss from energy and geometry contributions.

    For each contribution of type 'energy':
        - Convert QM energies from Hartree to kcal/mol.
        - Compute MM energies using compute_mm_energies.
        - Normalize both sets by subtracting their minima.
        - Compute metric (MSE, MAE, R2) between normalized QM and MM.
        - Multiply by weight and add to total loss.
        - If plot=True, create a scatter plot (QM vs MM) for the contribution.

    For each contribution of type 'geometry':
        - Expects preloaded data with:
            - 'ref_coords': numpy array of reference coordinates (Angstrom).
            - 'pairs': list of (i, j) atom index tuples for distance comparison.
        - Performs MM energy minimization starting from ref_coords using minimize_energy.
        - Computes QM and MM distances for each pair.
        - Calculates mean squared error over distances (metric = 'distance').
        - Multiplies by weight and adds to total loss.

    Args:
        contributions: list of dicts, each with keys:
            'name', 'type', 'metric', 'weight' (plus type-specific keys).
        preloaded: dict mapping contribution name to preloaded data.
        temp_prmtop_dir: directory where prmtop files are stored (named as '{name}.prmtop').
        verbose: if True, print details for each contribution.
        plot: if True, show/save comparison plots for energy contributions.
        plot_dir: if provided and plot=True, save plots to this directory instead of showing.

    Returns:
        float: total loss.
    """
    total_loss = 0.0
    for c in contributions:
        name = c['name']
        data = preloaded.get(name)
        if data is None:
            if verbose:
                print(f"Warning: No preloaded data for '{name}', skipping.")
            continue

        if c['type'] == 'energy':
            # --- energy contribution (unchanged, with plots) ---
            qm_hartree = data.get('qm_energies')
            coords_list = data.get('coordinates_list')
            if qm_hartree is None or coords_list is None:
                if verbose:
                    print(f"Warning: Missing qm_energies or coordinates_list for '{name}', skipping.")
                continue
            if len(qm_hartree) == 0 or len(coords_list) == 0:
                if verbose:
                    print(f"Warning: Empty data for '{name}', skipping.")
                continue

            qm_kcal = qm_hartree * HARTREE_TO_KCAL
            prmtop = f"{temp_prmtop_dir}/{name}.prmtop"
            mm = compute_mm_energies(prmtop, coords_list)

            # Normalize (shift to mean)
            qm_norm = qm_kcal - np.mean(qm_kcal)
            mm_norm = mm - np.mean(mm)

            metric = c.get('metric', 'mse')
            if metric == 'mse':
                loss_val = np.mean((qm_norm - mm_norm)**2)
            elif metric == 'mae':
                loss_val = np.mean(np.abs(qm_norm - mm_norm))
            elif metric == 'r2':
                ss_res = np.sum((qm_norm - mm_norm)**2)
                ss_tot = np.sum((qm_norm - np.mean(qm_norm))**2)
                loss_val = ss_res / ss_tot if ss_tot != 0 else 0.0
            else:
                raise ValueError(f"Unknown metric for energy: {metric}")

            weighted = c.get('weight', 1.0) * loss_val
            total_loss += weighted

            if verbose:
                print(f"{name}: metric={metric}, loss={loss_val:.6f}, weight={c.get('weight',1.0)} -> contribution={weighted:.6f}")

            if plot:
                try:
                    import matplotlib.pyplot as plt
                    plt.figure(figsize=(6,6))
                    plt.scatter(qm_norm, mm_norm, alpha=0.7, edgecolors='k', linewidth=0.5)
                    # diagonal line y=x
                    lims = [
                        min(min(qm_norm), min(mm_norm)),
                        max(max(qm_norm), max(mm_norm))
                    ]
                    plt.plot(lims, lims, 'r--', label='y=x')
                    plt.xlabel('QM normalized energy (kcal/mol)')
                    plt.ylabel('MM normalized energy (kcal/mol)')
                    plt.title(f'{name} – {metric}')
                    plt.legend()
                    plt.grid(alpha=0.3)
                    if plot_dir:
                        import os
                        os.makedirs(plot_dir, exist_ok=True)
                        plt.savefig(os.path.join(plot_dir, f"{name}.png"), dpi=150, bbox_inches='tight')
                    else:
                        plt.show()
                    plt.close()
                except ImportError:
                    if verbose:
                        print("matplotlib not available, skipping plot")

        elif c['type'] == 'geometry':
            # --- new geometry handling ---
            ref_coords = data.get('ref_coords')
            pairs = data.get('pairs')
            if ref_coords is None or pairs is None:
                if verbose:
                    print(f"Warning: Missing ref_coords or pairs for geometry contribution '{name}', skipping.")
                continue

            prmtop = f"{temp_prmtop_dir}/{name}.prmtop"

            # Perform MM minimization starting from reference coordinates
            from mdfitter.openmm_wrapper import minimize_energy
            mm_result = minimize_energy(
                prmtop_file=prmtop,
                positions_angstrom=ref_coords,
                max_iterations=5000,
                tolerance=0.1,
                platform_name='CPU'
            )
            mm_coords = mm_result['positions_angstrom']

            # Compute distances for each pair
            qm_dists = []
            mm_dists = []
            for i, j in pairs:
                qm_d = np.linalg.norm(ref_coords[i] - ref_coords[j])
                mm_d = np.linalg.norm(mm_coords[i] - mm_coords[j])
                qm_dists.append(qm_d)
                mm_dists.append(mm_d)

            qm_dists = np.array(qm_dists)
            mm_dists = np.array(mm_dists)

            loss_val = np.mean((qm_dists - mm_dists)**2)  # MSE over distances
            weighted = c.get('weight', 1.0) * loss_val
            total_loss += weighted

            if verbose:
                print(f"{name} (geometry): distance MSE = {loss_val:.6f}, weight={c.get('weight',1.0)} -> contribution={weighted:.6f}")

        else:
            if verbose:
                print(f"Warning: Unknown contribution type '{c['type']}', skipping.")
            continue

    if verbose:
        print(f"Total loss = {total_loss:.6f}")
    return total_loss

def _bootstrap_ci(rng, stat_fn, n_samples, n_boot=10000, ci=95.0):
    """
    Percentile bootstrap confidence interval for a statistic on n_samples samples.

    Args:
        rng: numpy Generator (np.random.default_rng).
        stat_fn: callable(idx_array) -> float. Receives resampled indices
                 and returns the statistic value.
        n_samples: number of samples per bootstrap draw (same as the data size).
        n_boot: number of bootstrap resamples.
        ci: confidence level in percent (e.g., 95).

    Returns:
        (lo, hi): lower and upper percentile bounds of the bootstrap distribution.
    """
    boot = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n_samples, size=n_samples)
        boot[b] = stat_fn(idx)
    alpha = (100.0 - ci) / 2.0
    return float(np.percentile(boot, alpha)), float(np.percentile(boot, 100.0 - alpha))


def print_loss_stats(stats, n_boot=10000, ci=95.0):
    """Pretty-print the per-contribution stats dict returned by compute_loss_with_points."""
    if not stats:
        print("No stats to print.")
        return
    header = (f"{'name':<24} {'type':<9} {'metric':<12} {'n':>5} "
              f"{'weight':>8} {'loss_unwtd':>13} {'CI95_unwtd':>26} "
              f"{'loss_wtd':>13} {'CI95_wtd':>26}")
    print(f"\n=== Per-contribution stats (bootstrap {ci:.0f}% CI, n_boot={n_boot}) ===")
    print(header)
    print("-" * len(header))
    for nm, s in stats.items():
        lo, hi = s['ci95_unweighted']
        lo_w, hi_w = s['ci95_weighted']
        print(f"{nm:<24} {s['type']:<9} {s['metric']:<12} {s['n_samples']:>5d} "
              f"{s['weight']:>8.3f} {s['loss_unweighted']:>13.6f} "
              f"[{lo:>11.6f},{hi:>11.6f}] "
              f"{s['loss_weighted']:>13.6f} "
              f"[{lo_w:>11.6f},{hi_w:>11.6f}]")


def compute_loss_with_points(
    contributions, preloaded,
    temp_prmtop_dir='temp_prmtops',
    verbose=False, plot=False, plot_dir=None,
    print_points=False,
    with_stats=False,
    n_boot=10000,
    bootstrap_seed=None,
    ci=95.0,
    print_stats=True,
):
    """
    Same computation as compute_loss, plus per-contribution centred (QM, MM)
    points and, optionally, per-contribution error statistics with bootstrap CIs.

    Returns:
        with_stats=False (default):
            (total_loss: float, points: dict)
        with_stats=True:
            (total_loss: float, points: dict, stats: dict)

    points[name] = {'type': 'energy'|'geometry', 'qm': np.ndarray, 'mm': np.ndarray}
        - energy  : mean-centred energies (kcal/mol) used for loss and scatter plot
        - geometry: raw interatomic distances (Å) used for MSE-over-distances

    stats[name] = {
        'type': 'energy' | 'geometry',
        'metric': 'mse' | 'mae' | 'r2' | 'distance-mse',
        'n_samples': int,
        'weight': float,
        'loss_unweighted': float,
        'loss_weighted':   float,
        'ci95_unweighted': (lo, hi),
        'ci95_weighted':   (weight*lo, weight*hi),
    }

    Bootstrap is percentile-based: for each contribution, the per-sample error
    array is resampled with replacement n_boot times, the loss is recomputed,
    and the 2.5 / 97.5 percentiles are returned. This estimates the sampling
    variability of the loss estimate itself, not of individual parameters.

    Args:
        with_stats: if True, run bootstrap and return stats as a third value.
        n_boot: number of bootstrap resamples (default 10000).
        bootstrap_seed: RNG seed for reproducibility (None → nondeterministic).
        ci: confidence level in percent (default 95).
        print_stats: if with_stats=True, print a summary table to stdout.
        Other args: identical to the original compute_loss.
    """
    total_loss = 0.0
    points = {}
    stats = {}
    rng = np.random.default_rng(bootstrap_seed) if with_stats else None

    for c in contributions:
        name = c['name']
        data = preloaded.get(name)
        if data is None:
            if verbose:
                print(f"Warning: No preloaded data for '{name}', skipping.")
            continue

        weight = float(c.get('weight', 1.0))

        if c['type'] == 'energy':
            qm_hartree = data.get('qm_energies')
            coords_list = data.get('coordinates_list')
            if qm_hartree is None or coords_list is None:
                if verbose:
                    print(f"Warning: Missing qm_energies or coordinates_list for '{name}', skipping.")
                continue
            if len(qm_hartree) == 0 or len(coords_list) == 0:
                if verbose:
                    print(f"Warning: Empty data for '{name}', skipping.")
                continue

            qm_kcal = qm_hartree * HARTREE_TO_KCAL
            prmtop = f"{temp_prmtop_dir}/{name}.prmtop"
            mm = compute_mm_energies(prmtop, coords_list)

            qm_norm = qm_kcal - np.mean(qm_kcal)
            mm_norm = mm - np.mean(mm)

            metric = c.get('metric', 'mse')
            err = qm_norm - mm_norm
            if metric == 'mse':
                loss_val = float(np.mean(err ** 2))
            elif metric == 'mae':
                loss_val = float(np.mean(np.abs(err)))
            elif metric == 'r2':
                ss_res = float(np.sum(err ** 2))
                ss_tot = float(np.sum((qm_norm - np.mean(qm_norm)) ** 2))
                loss_val = ss_res / ss_tot if ss_tot != 0 else 0.0
            else:
                raise ValueError(f"Unknown metric for energy: {metric}")

            weighted = weight * loss_val
            total_loss += weighted

            points[name] = {
                'type': 'energy',
                'qm': qm_norm.copy(),
                'mm': mm_norm.copy(),
            }

            if print_points:
                print(f"[{name}] energy points (QM vs MM, mean-centred kcal/mol):")
                for q, m in zip(qm_norm, mm_norm):
                    print(f"    {q:14.6f}  {m:14.6f}")

            if with_stats:
                n = len(err)
                if metric == 'mse':
                    def stat_fn(idx, e=err):
                        return float(np.mean(e[idx] ** 2))
                elif metric == 'mae':
                    def stat_fn(idx, e=err):
                        return float(np.mean(np.abs(e[idx])))
                else:  # r2
                    q_arr, m_arr = qm_norm, mm_norm
                    def stat_fn(idx, q=q_arr, m=m_arr):
                        qq, mm_ = q[idx], m[idx]
                        ss_res = float(np.sum((qq - mm_) ** 2))
                        ss_tot = float(np.sum((qq - np.mean(qq)) ** 2))
                        return ss_res / ss_tot if ss_tot != 0 else 0.0
                lo, hi = _bootstrap_ci(rng, stat_fn, n, n_boot=n_boot, ci=ci)
                stats[name] = {
                    'type': 'energy',
                    'metric': metric,
                    'n_samples': n,
                    'weight': weight,
                    'loss_unweighted': loss_val,
                    'loss_weighted': weighted,
                    'ci95_unweighted': (lo, hi),
                    'ci95_weighted': (weight * lo, weight * hi),
                }

            if verbose:
                print(f"{name}: metric={metric}, loss={loss_val:.6f}, "
                      f"weight={weight} -> contribution={weighted:.6f}")

            if plot:
                try:
                    import matplotlib.pyplot as plt
                    plt.figure(figsize=(6, 6))
                    plt.scatter(qm_norm, mm_norm, alpha=0.7, edgecolors='k', linewidth=0.5)
                    lims = [min(min(qm_norm), min(mm_norm)),
                            max(max(qm_norm), max(mm_norm))]
                    plt.plot(lims, lims, 'r--', label='y=x')
                    plt.xlabel('QM normalized energy (kcal/mol)')
                    plt.ylabel('MM normalized energy (kcal/mol)')
                    plt.title(f'{name} – {metric}')
                    plt.legend()
                    plt.grid(alpha=0.3)
                    if plot_dir:
                        import os
                        os.makedirs(plot_dir, exist_ok=True)
                        plt.savefig(os.path.join(plot_dir, f"{name}.png"),
                                    dpi=150, bbox_inches='tight')
                    else:
                        plt.show()
                    plt.close()
                except ImportError:
                    if verbose:
                        print("matplotlib not available, skipping plot")

        elif c['type'] == 'geometry':
            ref_coords = data.get('ref_coords')
            pairs = data.get('pairs')
            if ref_coords is None or pairs is None:
                if verbose:
                    print(f"Warning: Missing ref_coords or pairs for geometry contribution '{name}', skipping.")
                continue

            prmtop = f"{temp_prmtop_dir}/{name}.prmtop"

            from mdfitter.openmm_wrapper import minimize_energy
            mm_result = minimize_energy(
                prmtop_file=prmtop,
                positions_angstrom=ref_coords,
                max_iterations=5000,
                tolerance=0.1,
                platform_name='CPU',
            )
            mm_coords = mm_result['positions_angstrom']

            qm_dists, mm_dists = [], []
            for i, j in pairs:
                qm_dists.append(np.linalg.norm(ref_coords[i] - ref_coords[j]))
                mm_dists.append(np.linalg.norm(mm_coords[i] - mm_coords[j]))

            qm_dists = np.array(qm_dists)
            mm_dists = np.array(mm_dists)

            sq = (qm_dists - mm_dists) ** 2
            loss_val = float(np.mean(sq))
            weighted = weight * loss_val
            total_loss += weighted

            points[name] = {
                'type': 'geometry',
                'qm': qm_dists.copy(),
                'mm': mm_dists.copy(),
            }

            if print_points:
                print(f"[{name}] geometry points (QM vs MM distances, Å):")
                for q, m in zip(qm_dists, mm_dists):
                    print(f"    {q:14.6f}  {m:14.6f}")

            if with_stats:
                n = len(sq)
                def stat_fn(idx, s=sq):
                    return float(np.mean(s[idx]))
                lo, hi = _bootstrap_ci(rng, stat_fn, n, n_boot=n_boot, ci=ci)
                stats[name] = {
                    'type': 'geometry',
                    'metric': 'distance-mse',
                    'n_samples': n,
                    'weight': weight,
                    'loss_unweighted': loss_val,
                    'loss_weighted': weighted,
                    'ci95_unweighted': (lo, hi),
                    'ci95_weighted': (weight * lo, weight * hi),
                }

            if verbose:
                print(f"{name} (geometry): distance MSE = {loss_val:.6f}, "
                      f"weight={weight} -> contribution={weighted:.6f}")

        else:
            if verbose:
                print(f"Warning: Unknown contribution type '{c['type']}', skipping.")
            continue

    if with_stats and print_stats and stats:
        print_loss_stats(stats, n_boot=n_boot, ci=ci)
        if verbose:
            print(f"Total loss = {total_loss:.6f}")

    if verbose and not (with_stats and print_stats and stats):
        print(f"Total loss = {total_loss:.6f}")

    if with_stats:
        return total_loss, points, stats
    return total_loss, points


import os
import glob
import re
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional

def _get_atom_types_from_mol2(mol2_file: str, atom_indices: List[int]) -> List[str]:
    """
    Extract atom types from a mol2 file for given atom indices (0‑based).

    The indices refer to the order of atoms in the file (first atom index = 0).
    """
    types = []
    with open(mol2_file) as f:
        lines = f.readlines()

    in_atoms = False
    for line in lines:
        if line.startswith("@<TRIPOS>ATOM"):
            in_atoms = True
            continue
        if line.startswith("@<TRIPOS>"):
            in_atoms = False
        if in_atoms and line.strip():
            parts = line.split()
            if len(parts) >= 6:
                types.append(parts[5])   # GAFF atom type

    # Build result for requested indices
    result = []
    for idx in atom_indices:
        if 0 <= idx < len(types):
            result.append(types[idx])
        else:
            print(f"Warning: Atom index {idx} out of range (max {len(types)-1}) in {mol2_file}")
            result.append("?")
    return result

from typing import List, Dict, Any, Union
import glob
import re
import os
import numpy as np
import matplotlib.pyplot as plt

def validate_scans(
    xyz_dir: str,
    prmtop_source: Union[str, Dict[str, str]],
    mol2_file: Optional[str] = None,
    plot: bool = True,
    save_dir: Optional[str] = None,
    normalize_energy: bool = True
) -> Dict[str, Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]]:
    """
    Validate relaxed surface scans by comparing QM and MM energies for each scanned coordinate.

    For every XYZ file in xyz_dir, the function extracts:
        - QM energy from the second line (last token before '#' if present)
        - The scanned coordinate value and description from a comment in the second line
        - Cartesian coordinates (for MM energy calculation)

    MM energies are computed using the provided prmtop file(s). If a dictionary of force fields
    is given (e.g., {'GAFF1': 'path1.prmtop', 'OUR_FF': 'path2.prmtop'}), energies are computed
    for each and plotted together.

    Args:
        xyz_dir: Directory containing scan.*.xyz files.
        prmtop_source: Either a path to an Amber prmtop file (str) or a dictionary mapping
                       force field names to prmtop file paths.
        mol2_file: Optional path to a mol2 file to retrieve atom types for plot titles.
        plot: If True, display the comparison plots.
        save_dir: If provided, save plots to this directory instead of showing.
        normalize_energy: If True, shift QM and MM energies to zero minimum; otherwise use raw energies.

    Returns:
        Dictionary mapping coordinate description (e.g., "A(2,3,4)") to a tuple
        (values, qm_energies, mm_energies_dict) where:
            - values: scanned coordinate values
            - qm_energies: normalized (or raw) QM energies in kcal/mol
            - mm_energies_dict: dict with same keys as prmtop_source, each containing MM energies
    """

    # Prepare list of (label, prmtop_path)
    if isinstance(prmtop_source, str):
        ff_items = [('MM', prmtop_source)]
    else:
        ff_items = list(prmtop_source.items())

    # Load QM data
    qm_hartree, coords_list = preload_energy_data(xyz_dir)
    qm_kcal = qm_hartree * 627.509

    # Parse comments and scanned values
    xyz_files = sorted(glob.glob(os.path.join(xyz_dir, "*.xyz")))
    comments = []
    for fname in xyz_files:
        with open(fname) as f:
            f.readline()
            line2 = f.readline().strip()
            if '#' in line2:
                comments.append(line2.split('#', 1)[1].strip())
            else:
                comments.append("")

    desc_list = []
    value_list = []
    for com in comments:
        match = re.search(r'([A-Z]+\([0-9,]+\))=([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)', com)
        if match:
            desc_list.append(match.group(1))
            value_list.append(float(match.group(2)))
        else:
            desc_list.append("unknown")
            value_list.append(0.0)

    # Compute MM energies for each force field
    mm_dict = {}
    for label, prmtop in ff_items:
        mm_kcal = compute_mm_energies(prmtop, coords_list)
        mm_dict[label] = mm_kcal

    # Group by description
    groups = {}
    for i, desc in enumerate(desc_list):
        groups.setdefault(desc, {'vals': [], 'qm': [], 'mm': {lab: [] for lab in mm_dict}})
        groups[desc]['vals'].append(value_list[i])
        groups[desc]['qm'].append(qm_kcal[i])
        for lab, mm_arr in mm_dict.items():
            groups[desc]['mm'][lab].append(mm_arr[i])

    result = {}
    for desc, data in groups.items():
        # Sort by scanned value
        idx = np.argsort(data['vals'])
        vals = np.array(data['vals'])[idx]
        qm = np.array(data['qm'])[idx]
        mm_dict_sorted = {lab: np.array(data['mm'][lab])[idx] for lab in mm_dict}

        # Normalize if requested
        if normalize_energy:
            qm_norm = qm - np.mean(qm)
            mm_norm_dict = {lab: arr - np.mean(arr) for lab, arr in mm_dict_sorted.items()}
        else:
            qm_norm = qm
            mm_norm_dict = mm_dict_sorted

        result[desc] = (vals, qm_norm, mm_norm_dict)

        if plot:
            title = f'Scan profile for {desc}'
            if mol2_file:
                indices = list(map(int, re.findall(r'\d+', desc)))
                if indices:
                    #from mdfitter.parameters import _get_atom_types_from_mol2  # assuming you have this
                    atom_types = _get_atom_types_from_mol2(mol2_file, indices)
                    title += f" ({','.join(atom_types)})"

            plt.figure(figsize=(4,3))
            plt.plot(vals, qm_norm, label='QM (norm)', linewidth=2, color = 'black')
            for lab, mm_norm in mm_norm_dict.items():
                plt.plot(vals, mm_norm, label=f'{lab} (norm)')
                
            plt.xlabel('Scanned coordinate')
            plt.ylabel('Normalized energy (kcal/mol)' if normalize_energy else 'Energy (kcal/mol)')
            plt.title(title)
            plt.legend()
            plt.grid(alpha=0.3)
            if save_dir:
                os.makedirs(save_dir, exist_ok=True)
                safe_name = desc.replace('(', '_').replace(')', '_').replace(',', '_')
                plt.savefig(os.path.join(save_dir, f"{safe_name}.png"))
                plt.close()
            else:
                plt.show()

    return result


import os
import parmed as pmd
from typing import List, Dict, Any

def split_combined_prmtop(
    combined_prmtop: str,
    contributions: List[Dict[str, Any]],
    output_dir: str
) -> None:
    """
    Split a combined Amber prmtop file into individual prmtop files for each contribution.

    Args:
        combined_prmtop: Path to the combined Amber prmtop file (e.g., from build_combined_system).
        contributions: List of contribution dictionaries, each must contain a 'name' key.
        output_dir: Directory where the individual prmtop files will be saved.

    The function loads the combined system and uses its `.split()` method, which is assumed
    to return a list of tuples `(structure, list_of_contribution_indices)`. For each such
    fragment, the structure is assigned to all contributions whose indices appear in the list.
    Finally, each contribution's prmtop is saved as `{name}.prmtop` in `output_dir`.

    Note:
        - The exact behavior of `.split()` depends on how the combined system was built.
          Typically, it returns one fragment per unique residue (molecule) together with
          the indices of contributions that use that molecule.
        - If a contribution index is missing or out of range, a warning is printed.
    """
    # Load the combined system
    combined = pmd.load_file(combined_prmtop)

    # Split into fragments (expecting list of (structure, index_list) tuples)
    fragments = combined.split()

    # Prepare array for contribution prmtops
    prmtops = [None] * len(contributions)

    # Assign each fragment to the corresponding contributions
    for frag_struct, idx_list in fragments:
        for idx in idx_list:
            if idx < 0 or idx >= len(contributions):
                print(f"Warning: contribution index {idx} out of range, skipping")
                continue
            prmtops[idx] = frag_struct

    # Create output directory if needed
    os.makedirs(output_dir, exist_ok=True)

    # Save each contribution's prmtop
    for i, contrib in enumerate(contributions):
        if prmtops[i] is None:
            name = contrib.get('name', f'contrib_{i}')
            print(f"Warning: no fragment assigned for contribution '{name}', skipping")
            continue
        name = contrib.get('name', f'contrib_{i}')
        out_path = os.path.join(output_dir, f"{name}.prmtop")
        # Remove old file if exists (optional, save will overwrite but we ensure clean state)
        if os.path.exists(out_path):
            os.remove(out_path)
        prmtops[i].save(out_path)

import numpy as np
from typing import List, Tuple, Any


def create_parameter_mask(
    parsys: List,
    filtered_bonds: List,
    filtered_angles: List,
    filtered_dihedrals: List,
    verbose: bool = False
) -> Tuple[List[int], List[int], List[int]]:
    """
    Create a mask indicating which parameters in parsys[1] should be optimised.

    The mask is built by comparing the numerical values of the filtered interactions
    (obtained, for example, from user‑selected atom types) with the actual parameters
    stored in parsys[1]. A tolerance is used for floating‑point comparisons.

    Args:
        parsys: The parameter structure obtained from prmtop_to_parsys().
                parsys[1] contains:
                    [0] bond_k (list)
                    [1] bond_req (list)
                    [2] angle_k (list)
                    [3] angle_req (list)
                    [4] dihedral_k (list)
                    [5] dihedral_per (list)
                    [6] dihedral_phase (list)
        filtered_bonds: List of bond entries, each of the form [atom_types, [k, req]].
        filtered_angles: List of angle entries, each [atom_types, [k, theteq]].
        filtered_dihedrals: List of dihedral entries, each [atom_types, [k, per, phase]].
        verbose: If True, print warnings about unmatched dihedrals.

    Returns:
        A tuple (bond_mask, angle_mask, dihedral_mask) where each mask is a list of 0/1
        of the same length as the corresponding parameter list in parsys[1].
        A value of 1 means the parameter should be optimised.
    """
    # Extract the value lists from the filtered interactions
    bond_vals = [entry[1] for entry in filtered_bonds]
    angle_vals = [entry[1] for entry in filtered_angles]
    dihedral_vals = [entry[1] for entry in filtered_dihedrals]

    # --- Bonds ---
    bond_pairs = list(zip(parsys[1][0], parsys[1][1]))
    bond_mask = []
    for k, req in bond_pairs:
        found = False
        for vals in bond_vals:
            if len(vals) == 2 and np.isclose(k, vals[0], rtol=1e-4, atol=1e-6) and np.isclose(req, vals[1], rtol=1e-4, atol=1e-6):
                found = True
                break
        bond_mask.append(1 if found else 0)

    # --- Angles ---
    angle_pairs = list(zip(parsys[1][2], parsys[1][3]))
    angle_mask = []
    for k, theta_rad in angle_pairs:
        theta_deg = theta_rad * 180 / np.pi
        found = False
        for vals in angle_vals:
            if len(vals) == 2 and np.isclose(k, vals[0], rtol=1e-4, atol=1e-6) and np.isclose(theta_deg, vals[1], rtol=1e-4, atol=1e-6):
                found = True
                break
        angle_mask.append(1 if found else 0)

    # --- Dihedrals ---
    dihedral_mask = []
    for k, per, phase_rad in zip(parsys[1][4], parsys[1][5], parsys[1][6]):
        phase_deg = phase_rad * 180 / np.pi
        found = False
        for vals in dihedral_vals:
            if len(vals) == 3:
                k_val, per_val, phase_val = vals
                if (np.isclose(k, k_val, rtol=1e-3, atol=1e-4) and
                    per == per_val and
                    np.isclose(phase_deg, phase_val, rtol=1e-3, atol=1e-2)):
                    found = True
                    break
        dihedral_mask.append(1 if found else 0)
        if not found and verbose:
            print(f"Dihedral not matched: k={k:.4f}, per={per}, phase_rad={phase_rad:.6f} (deg={phase_deg:.2f})")

    return bond_mask, angle_mask, dihedral_mask

import random
from typing import List, Tuple, Literal


def get_optimisation_indices(
    bond_mask: List[int],
    angle_mask: List[int],
    dihedral_mask: List[int],
    order: Literal['sequential', 'random'] = 'random'
) -> List[Tuple[int, int]]:
    """
    Generate a flat list of (list_idx, position) tuples pointing to all parameters
    that should be optimised, based on the provided masks.

    The indices correspond to the structure of ``parsys[1]``:
        - list_idx 0 : bond force constants (k)
        - list_idx 1 : bond equilibrium lengths (req)
        - list_idx 2 : angle force constants (k)
        - list_idx 3 : angle equilibrium angles (theteq)
        - list_idx 4 : dihedral force constants (phi_k)
        - list_idx 5 : dihedral periodicities (per)   – always excluded
        - list_idx 6 : dihedral phases (phase)         – always excluded

    Args:
        bond_mask:     0/1 list for bond parameters (same length as bond_k and bond_req).
        angle_mask:    0/1 list for angle parameters (same length as angle_k and angle_req).
        dihedral_mask: 0/1 list for dihedral parameters (same length as dihedral_k).
        order:         'sequential' – indices appear in the same order as the parameters;
                       'random'     – indices are shuffled to avoid bias in coordinate descent.

    Returns:
        A list of tuples (list_idx, pos) that can be used to update the corresponding
        entries in ``parsys[1]`` during optimisation.
    """
    indices = []

    # Bond force constants (list_idx 0)
    for pos, val in enumerate(bond_mask):
        if val:
            indices.append((1, 0, pos, 0.1))

    # Bond equilibrium lengths (list_idx 1)
    for pos, val in enumerate(bond_mask):
        if val:
            indices.append((1, 1, pos, 0.005))

    # Angle force constants (list_idx 2)
    for pos, val in enumerate(angle_mask):
        if val:
            indices.append((1, 2, pos, 0.2))

    # Angle equilibrium angles (list_idx 3)
    for pos, val in enumerate(angle_mask):
        if val:
            indices.append((1, 3, pos, 0.1))

    # Dihedral force constants (list_idx 4) – only this dihedral term is optimised
    for pos, val in enumerate(dihedral_mask):
        if val:
            indices.append((1, 4, pos, 0.3))

    # Dihedral periodicities (list_idx 5) and phases (list_idx 6) are intentionally omitted

    if order == 'random':
        random.shuffle(indices)

    return indices

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
from typing import Tuple, Dict, Any, Optional
import copy
import os


def scan_parameter(
    indices: Tuple[int, int, int, float],
    parsys: list,
    contributions: list,
    preloaded: dict,
    template_prmtop: str,
    temp_dir: str = 'mod_params',
    scan_factor: float = 0.3,
    n_points: int = 7,
    plot: bool = True
) -> Dict[str, Any]:
    """
    Perform a 1D scan of a single parameter, find its optimal value via cubic spline.

    Args:
        indices: Tuple (i, j, k, bond) where:
            i, j, k – indices in parsys[1][i][j] pointing to the parameter.
            bond – fractional range to scan (e.g., 0.3 means ±30%).
        parsys: The full parameter structure (list of two blocks).
        contributions: List of contribution dicts (as used in loss function).
        preloaded: Preloaded data from preload_all_contributions.
        template_prmtop: Path to the original combined prmtop (used as template).
        temp_dir: Directory for temporary prmtop files.
        scan_factor: Fraction of the current value to scan around (e.g., 0.3 = ±30%).
        n_points: Number of scan points.
        plot: If True, display the scan and spline plot.

    Returns:
        Dictionary with keys:
            'optimal_value': optimal parameter value found.
            'initial_value': original parameter value.
            'initial_loss': loss at original value.
            'optimal_loss': loss at optimal value.
            'scan_values': array of scanned values.
            'losses': array of losses at scanned points.
    """
    i, j, k, bond_range = indices

    # Check if parameter is zero – skip optimisation for zero parameters
    current_val = parsys[i][j][k]
    if current_val == 0.0:
        print(f"Parameter {i},{j},{k} is zero – skipping scan.")
        return {
            'optimal_value': current_val,
            'initial_value': current_val,
            'initial_loss': None,
            'optimal_loss': None,
            'scan_values': np.array([current_val]),
            'losses': np.array([np.nan])
        }

    # Generate scan values around current value
    lower = current_val * (1 - bond_range)
    upper = current_val * (1 + bond_range)

    if j == 3 and upper >= 3.14159265359:
        upper = 3.14159265359
        
    scan_values = np.linspace(lower, upper, n_points)

    losses = []

    for val in scan_values:
        # Create a fresh copy of parsys
        parsys_copy = copy.deepcopy(parsys)
        parsys_copy[i][j][k] = val

        # Write temporary combined prmtop
        temp_combined = os.path.join(temp_dir, 'combined.prmtop')
        os.makedirs(temp_dir, exist_ok=True)
        parsys_to_prmtop(template_prmtop, temp_combined, parsys_copy)

        # Split into individual prmtops (needed by compute_loss)
        split_combined_prmtop(temp_combined, contributions, temp_dir)

        # Compute loss using the temporary prmtop directory
        loss = compute_loss(contributions, preloaded, temp_prmtop_dir=temp_dir)
        losses.append(loss)

    losses = np.array(losses)

    # Fit cubic spline
    cs = CubicSpline(scan_values, losses)

    # Evaluate on dense grid to find minimum
    x_dense = np.linspace(scan_values.min(), scan_values.max(), 200)
    y_dense = cs(x_dense)
    idx_min = np.argmin(y_dense)
    opt_value = x_dense[idx_min]
    opt_loss = y_dense[idx_min]

    # Initial loss is at the central value
    central_idx = n_points // 2
    initial_loss = losses[central_idx]

    if plot:
        plt.figure(figsize=(8,5))
        plt.plot(scan_values, losses, 'o', label='Calculated')
        plt.plot(x_dense, y_dense, '-', label='Cubic spline')
        plt.axvline(opt_value, color='red', linestyle='--', label=f'Optimum = {opt_value:.4f}')
        plt.axvline(current_val, color='gray', linestyle=':', label=f'Initial = {current_val:.4f}')
        plt.xlabel('Parameter value')
        plt.ylabel('Loss')
        plt.title(f'Scan of parameter ({i},{j},{k})')
        plt.legend()
        plt.grid(alpha=0.3)
        plt.show()

    return {
        'optimal_value': opt_value,
        'initial_value': current_val,
        'initial_loss': initial_loss,
        'optimal_loss': opt_loss,
        'scan_values': scan_values,
        'losses': losses
    }


import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional
import copy
import os


def coordinate_descent(
    parsys: list,
    indices: List[Tuple[int, int, int, float]],
    contributions: list,
    preloaded: dict,
    template_prmtop: str,
    temp_dir: str = 'temp_opt',
    n_epochs: int = 1,
    verbose: bool = True
) -> Tuple[list, List[float]]:
    """
    Coordinate descent over a list of parameters.

    Args:
        parsys: current parameter structure.
        indices: list of (i, j, k, bond_range) for each parameter to optimise.
        contributions, preloaded, template_prmtop: as in scan_parameter.
        temp_dir: directory for temporary prmtop files.
        n_epochs: number of complete passes.
        verbose: if True, print progress and show intra‑epoch and overall progress plots.

    Returns:
        Updated parsys and list of loss values recorded at the end of each epoch.
    """
    parsys_current = copy.deepcopy(parsys)

    # Compute initial loss
    temp_combined = os.path.join(temp_dir, 'combined.prmtop')
    os.makedirs(temp_dir, exist_ok=True)
    parsys_to_prmtop(template_prmtop, temp_combined, parsys_current)
    split_combined_prmtop(temp_combined, contributions, temp_dir)
    initial_loss = compute_loss(contributions, preloaded, temp_prmtop_dir=temp_dir)
    print(f"Initial loss: {initial_loss:.6f}")

    all_epoch_losses = [initial_loss]  # track overall progress (including initial)

    for epoch in range(n_epochs):
        if verbose:
            print(f"\nEpoch {epoch+1}/{n_epochs}")
            print(f"{'Step':<6} {'Value before':<12} {'Value after':<12} {'Loss before':<12} {'Loss after':<12}")

        # Track loss after each parameter in this epoch
        intra_epoch_losses = [all_epoch_losses[-1]]

        total_params = len(indices)
        for step, (i, j, k, bond_range) in enumerate(indices):
            res = scan_parameter(
                indices=(i, j, k, bond_range),
                parsys=parsys_current,
                contributions=contributions,
                preloaded=preloaded,
                template_prmtop=template_prmtop,
                temp_dir=temp_dir,
                plot=False
            )

            old_val = res['initial_value']
            new_val = res['optimal_value']
            parsys_current[i][j][k] = new_val

            current_loss = res['optimal_loss']
            intra_epoch_losses.append(current_loss)

            if verbose:
                if res['initial_loss'] is None:
                    print(f"{step+1:2d}/{total_params:2d}  {old_val:10.4f}  → {new_val:10.4f}  (skipped, zero)")
                else:
                    print(f"{step+1:2d}/{total_params:2d}  {old_val:10.4f}  → {new_val:10.4f}  "
                          f"{res['initial_loss']:10.6f}  → {res['optimal_loss']:10.6f}")

        # End of epoch
        all_epoch_losses.append(current_loss)

        if verbose:
            # Plot 1: intra‑epoch progress (loss after each parameter)
            plt.figure(figsize=(4,3))
            plt.plot(range(len(intra_epoch_losses)), intra_epoch_losses)
            plt.xlabel('Step (parameter number)')
            plt.ylabel('Loss')
            plt.title(f'Epoch {epoch+1} – loss after each parameter')
            plt.grid(alpha=0.3)
            plt.show()

            # Plot 2: overall convergence (by epoch)
            plt.figure(figsize=(4,3))
            plt.plot(range(len(all_epoch_losses)), all_epoch_losses, 'o-')
            plt.xlabel('Epoch (0 = initial)')
            plt.ylabel('Loss')
            plt.title('Overall convergence')
            plt.grid(alpha=0.3)
            plt.show()

    return parsys_current, all_epoch_losses[1:]  # return losses after each epoch (excluding initial)

import os
import json
import copy
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional, Dict, Any


def coordinate_descent(
    parsys: list,
    indices: List[Tuple[int, int, int, float]],
    contributions: list,
    preloaded: dict,
    template_prmtop: str,
    temp_dir: str = 'temp_opt',
    n_epochs: int = 1,
    verbose: bool = True,
    contributions_val: Optional[list] = None,
    preloaded_val: Optional[dict] = None,
    plot_dir: Optional[str] = None,
    save_parsys_dir: Optional[str] = None,
) -> Tuple[list, List[float], List[float]]:
    """
    Coordinate descent with validation monitoring, plotting and checkpointing.

    Args:
        parsys: current parameter structure.
        indices: list of (i, j, k, bond_range) for each parameter to optimise.
        contributions, preloaded: training data.
        template_prmtop: path to combined prmtop template.
        temp_dir: directory for temporary files.
        n_epochs: number of complete passes.
        verbose: print details.
        contributions_val, preloaded_val: validation data (optional).
        plot_dir: if given, save loss history plots here (one per step).
        save_parsys_dir: if given, save parsys as JSON after each step.

    Returns:
        Updated parsys, list of training losses per step, list of validation losses per step.
    """
    os.makedirs(temp_dir, exist_ok=True)
    if plot_dir:
        os.makedirs(plot_dir, exist_ok=True)
    if save_parsys_dir:
        os.makedirs(save_parsys_dir, exist_ok=True)

    parsys_current = copy.deepcopy(parsys)

    # Combine all contributions for prmtop construction
    all_contributions = contributions
    if contributions_val is not None:
        all_contributions += contributions_val

    # Initial losses
    temp_combined = os.path.join(temp_dir, 'combined_initial.prmtop')
    parsys_to_prmtop(template_prmtop, temp_combined, parsys_current)
    split_combined_prmtop(temp_combined, all_contributions, temp_dir)
    loss_train = compute_loss(contributions, preloaded, temp_prmtop_dir=temp_dir)
    loss_val = None
    if contributions_val is not None:
        loss_val = compute_loss(contributions_val, preloaded_val, temp_prmtop_dir=temp_dir)
    if verbose:
        print(f"Initial loss: train = {loss_train:.6f}", end='')
        if loss_val is not None:
            print(f", val = {loss_val:.6f}")
        else:
            print()

    train_losses = [loss_train]
    val_losses = [loss_val] if loss_val is not None else []

    step = 0
    for epoch in range(n_epochs):
        if verbose:
            print(f"\nEpoch {epoch+1}/{n_epochs}")
            print(f"{'Step':<6} {'Value before':<12} {'Value after':<12} "
                  f"{'Loss train before':<16} {'Loss train after':<16}"
                  + (f"{'Loss val before':<16} {'Loss val after':<16}" if loss_val is not None else ""))

        total_params = len(indices)
        for param_idx in indices:
            i, j, k, bond_range = param_idx

            # Scan parameter on training data
            res = scan_parameter(
                indices=(i, j, k, bond_range),
                parsys=parsys_current,
                contributions=contributions,
                preloaded=preloaded,
                template_prmtop=template_prmtop,
                temp_dir=temp_dir,
                plot=False
            )

            old_val = res['initial_value']
            new_val = res['optimal_value']
            parsys_current[i][j][k] = new_val

            # Rebuild prmtop and compute new losses
            temp_combined = os.path.join(temp_dir, f'combined_step_{step}.prmtop')
            parsys_to_prmtop(template_prmtop, temp_combined, parsys_current)
            split_combined_prmtop(temp_combined, all_contributions, temp_dir)

            new_loss_train = compute_loss(contributions, preloaded, temp_prmtop_dir=temp_dir)
            new_loss_val = None
            if contributions_val is not None:
                new_loss_val = compute_loss(contributions_val, preloaded_val, temp_prmtop_dir=temp_dir)

            train_losses.append(new_loss_train)
            if new_loss_val is not None:
                val_losses.append(new_loss_val)

            if verbose:
                print(f"{step+1:2d}/{total_params:2d}  {old_val:10.4f} → {new_val:10.4f}  "
                      f"{res['initial_loss']:14.6f} → {new_loss_train:14.6f}", end='')
                if new_loss_val is not None:
                    old_val_loss = val_losses[-2] if len(val_losses) > 1 else loss_val
                    print(f"  {old_val_loss:14.6f} → {new_loss_val:14.6f}")
                else:
                    print()

            # Save plot
            if plot_dir:
                plt.figure(figsize=(8, 5))
                plt.plot(train_losses, label='Train loss')
                if val_losses:
                    plt.plot(val_losses, label='Validation loss')
                plt.xlabel('Step (parameter updates)')
                plt.ylabel('Loss')
                plt.title(f'Loss history after step {step+1}')
                plt.legend()
                plt.grid(alpha=0.3)
                plt.savefig(os.path.join(plot_dir, f'loss_step_{step+1:04d}.png'))
                plt.close()

            # Save parsys
            if save_parsys_dir:
                # Convert any numpy arrays to lists for JSON
                def convert(obj):
                    if isinstance(obj, np.ndarray):
                        return obj.tolist()
                    return obj
                parsys_serializable = json.loads(json.dumps(parsys_current, default=convert))
                with open(os.path.join(save_parsys_dir, f'parsys_step_{step+1:04d}.json'), 'w') as f:
                    json.dump(parsys_serializable, f, indent=2)

            step += 1

    return parsys_current, train_losses, val_losses