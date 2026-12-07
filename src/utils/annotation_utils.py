import random
import re
from typing import Dict, List, Tuple, Union

import numpy as np
from .constants import *


def parse_peptide(peptide: str) -> List[Tuple[str, float]]:
    """
    Tokenize a peptide sequence into (residue_unit, mass) tuples.

    Example:
        Input: 'M(ox)QANADQVER'
        Output: [('M(ox)', 147.0354), ('Q', 128.058578), ('A', 71.037114), ...]
    """
    pattern = re.compile(r'[A-Z](?:\([a-z]+\))?')
    
    # Handle N-terminal modification
    n_term_mod = None
    if peptide.startswith('('):
        # Match leading parenthesized modification (e.g., (acetyl))
        n_term_match = re.match(r'^\([a-z]+\)', peptide)
        if n_term_match:
            n_term_mod = n_term_match.group()
            # Strip N-terminal modification, retaining the amino acid sequence
            peptide = peptide[len(n_term_mod):]
    
    # Split into amino acid units
    aa_matches = pattern.findall(peptide)
    if not aa_matches:
        raise ValueError(f"No valid amino acid units found in peptide '{peptide}' (expected uppercase letter with optional parenthesized modification, e.g., M(ox), Q).")
    
    # Collect parsed residues
    parsed_list = []
    # Add N-terminal modification if recognized
    if n_term_mod and n_term_mod in RESIDUE_MASSES:
        parsed_list.append((n_term_mod, RESIDUE_MASSES[n_term_mod]))
    
    # Process each amino acid unit
    for unit in aa_matches:
        if unit in RESIDUE_MASSES:
            parsed_list.append((unit, RESIDUE_MASSES[unit]))
        else:
            # Unmodified amino acid
            base_aa = unit  
            if base_aa in PTM_RESIDUE:
                # Apply default modification (e.g., M -> M(ox), C -> C(carbamidomethyl))
                mod_type = PTM_RESIDUE[base_aa]
                # Construct modified unit matching keys in RESIDUE_MASSES
                if mod_type == "OX":
                    mod_unit = f"{base_aa}(ox)"
                elif mod_type == "CAM":
                    mod_unit = f"{base_aa}(carbamidomethyl)"
                elif mod_type == "PHOS":
                    mod_unit = f"{base_aa}(phos)"
                elif mod_type == "ACET":
                    mod_unit = f"{base_aa}(acet)"
                else:
                    mod_unit = base_aa 
                
                if mod_unit in RESIDUE_MASSES:
                    parsed_list.append((mod_unit, RESIDUE_MASSES[mod_unit]))
                else:
                    # Fall back to base amino acid if modified unit is absent in RESIDUE_MASSES
                    if base_aa in RESIDUE_MASSES:
                        parsed_list.append((base_aa, RESIDUE_MASSES[base_aa]))
                    else:
                        raise ValueError(f"Amino acid unit '{unit}' (default modification {mod_type}) is not defined in RESIDUE_MASSES.")
            else:
                # Look up base mass directly for residues without default modifications
                if base_aa in RESIDUE_MASSES:
                    parsed_list.append((base_aa, RESIDUE_MASSES[base_aa]))
                else:
                    raise ValueError(f"Amino acid unit '{unit}' is not defined in RESIDUE_MASSES.")
    
    return parsed_list

def calculate_b_y_ions(
    parsed_peptide: List[Tuple[str, float]],
    precursor_charge: int
) -> Dict[int, Tuple[List[float], List[float]]]:
    """
    Calculate theoretical b- and y-ion m/z values across charge states.

    Args:
        parsed_peptide: List of (residue_unit, mass) tuples returned by parse_peptide.
        precursor_charge: Precursor ion charge state.

    Returns:
        Dictionary mapping fragment charge to (b_ion_mz_list, y_ion_mz_list).
    """
    # Extract residue masses
    aa_masses = [mass for _, mass in parsed_peptide]

    # Candidate fragment charges: 1 to precursor_charge
    fragment_charges = list(range(1, precursor_charge + 1))
    ion_result = {}

    # Calculate singly charged b-ion masses
    b_charge1 = []
    b_total = 0.0
    for mass in aa_masses:
        b_total += mass
        b_ion_mass = b_total + PROTON  # Singly charged mass
        b_charge1.append(round(b_ion_mass, 6))  # Store singly charged mass prior to charge division

    # Calculate singly charged y-ion masses
    y_charge1 = []
    y_total = 0.0
    for mass in reversed(aa_masses):
        y_total += mass
        y_ion_mass = y_total + PROTON + H2O  # Singly charged mass
        y_charge1.append(round(y_ion_mass, 6))  # Store singly charged mass
    y_charge1 = y_charge1[::-1]  # Restore N-to-C ordering

    for charge in fragment_charges:
        # For charge 1, m/z equals singly charged mass
        if charge == 1:
            b_mz = [round(mass / 1, 6) for mass in b_charge1]
            y_mz = [round(mass / 1, 6) for mass in y_charge1]
        else:
            # For charge > 1, divide singly charged mass by charge state
            b_mz = [round(mass / charge, 6) for mass in b_charge1]
            y_mz = [round(mass / charge, 6) for mass in y_charge1]
        ion_result[charge] = (b_mz, y_mz)

    return ion_result


def calculate_neutral_losses(
    b_y_ions: Dict[int, Tuple[List[float], List[float]]],
    neutral_loss_types: List[str] = None
) -> Dict[int, Dict[str, Tuple[List[float], List[float]]]]:
    """
    Calculate theoretical b- and y-ion m/z values accounting for neutral losses.

    Args:
        b_y_ions: Dictionary of theoretical b/y ions returned by calculate_b_y_ions.
        neutral_loss_types: List of neutral loss types to evaluate (defaults to all keys in residue_mass).

    Returns:
        Dictionary mapping fragment charge to {loss_type: (b_loss_mz, y_loss_mz)},
        where loss-adjusted m/z = base_mz - (loss_mass / charge) using masses from residue_mass.
    """
    # Default to all neutral loss types defined in residue_mass
    if neutral_loss_types is None:
        neutral_loss_types = list(residue_mass.keys())
    # Prepend "none" only if no-loss is not already included, avoiding duplicate blocks per charge
    no_loss_aliases = {"none", "None"}
    if not no_loss_aliases.intersection(set(neutral_loss_types)):
        neutral_loss_types = ["none"] + neutral_loss_types

    loss_result = {}
    for charge, (b_base_mz, y_base_mz) in b_y_ions.items():
        loss_result[charge] = {}
        for loss_type in neutral_loss_types:
            # Look up neutral loss mass
            loss_mass = residue_mass.get(loss_type, 0.0) if loss_type != 'none' else 0.0
            
            # Compute neutral-loss m/z values for b ions
            b_loss_mz = []
            for mz in b_base_mz:
                mz_with_loss = round(mz - (loss_mass / charge), 6)
                b_loss_mz.append(mz_with_loss)
            
            # Compute neutral-loss m/z values for y ions
            y_loss_mz = []
            for mz in y_base_mz:
                mz_with_loss = round(mz - (loss_mass / charge), 6)
                y_loss_mz.append(mz_with_loss)
            
            loss_result[charge][loss_type] = (b_loss_mz, y_loss_mz)

    return loss_result


def enumerate_theoretical_by_ions(
    peptide: str,
    max_charge: int = 6,
    neutral_loss_types: List[str] = None
) -> dict:
    """
    Enumerate theoretical b/y fragment ions across charge states and neutral losses.

    Returns a dictionary containing theoretical m/z values and corresponding
    ion types, positions, charges, and neutral loss labels.
    """
    result = {
        "theo_mz_array": [],
        "theo_ion_type": [],
        "theo_ion_pos": [],
        "theo_ion_charge": [],
        "theo_neutral_loss": [],
    }
    if not peptide:
        return result

    parsed_pep = parse_peptide(peptide)
    if not parsed_pep:
        return result

    pep_len = len(parsed_pep)
    if pep_len <= 1:
        return result

    b_y_ions = calculate_b_y_ions(parsed_pep, max_charge)
    loss_ions = calculate_neutral_losses(b_y_ions, neutral_loss_types)

    # Standardize neutral loss label formatting
    def _format_loss(loss_type: str) -> str:
        return "None" if loss_type == "none" else loss_type

    for charge in sorted(loss_ions.keys()):
        loss_dict = loss_ions[charge]
        for loss_type in loss_dict.keys():
            b_loss_mz, y_loss_mz = loss_dict[loss_type]
            # Keep only b1..b(n-1) and y1..y(n-1)
            b_loss_mz = b_loss_mz[: pep_len - 1]
            y_loss_mz = y_loss_mz[: pep_len - 1]

            formatted_loss = _format_loss(loss_type)
            for idx, mz in enumerate(b_loss_mz, start=1):
                result["theo_mz_array"].append(mz)
                result["theo_ion_type"].append("b")
                result["theo_ion_pos"].append(idx)
                result["theo_ion_charge"].append(charge)
                result["theo_neutral_loss"].append(formatted_loss)
            for idx, mz in enumerate(y_loss_mz, start=1):
                result["theo_mz_array"].append(mz)
                result["theo_ion_type"].append("y")
                result["theo_ion_pos"].append(idx)
                result["theo_ion_charge"].append(charge)
                result["theo_neutral_loss"].append(formatted_loss)

    return result


def match_theoretical_intensities(
    exp_mz_array: List[float],
    exp_intensity_array: List[float],
    theo_mz_array: List[float],
    ppm_threshold: float = 10
) -> List[float]:
    """
    Match experimental peak intensities to theoretical m/z values using minimum ppm error within threshold.

    Unmatched theoretical ions are assigned an intensity of 0.0.
    """
    if len(theo_mz_array) == 0:
        return []

    exp_mz_np = np.asarray(exp_mz_array, dtype=np.float64)
    exp_int_np = np.asarray(exp_intensity_array, dtype=np.float64)
    theo_mz_np = np.asarray(theo_mz_array, dtype=np.float64)

    if exp_mz_np.size == 0 or exp_int_np.size == 0:
        return [0.0] * len(theo_mz_array)

    matched_intensity = []
    for theo_mz in theo_mz_np:
        ppm = np.abs(exp_mz_np - theo_mz) / theo_mz * 1e6
        min_idx = int(np.argmin(ppm))
        if ppm[min_idx] <= ppm_threshold:
            matched_intensity.append(float(exp_int_np[min_idx]))
        else:
            matched_intensity.append(0.0)

    return matched_intensity

def calculate_ppm(theo_mz: float, exp_mz: float) -> float:
    return float('inf') if theo_mz < 1e-6 else abs(theo_mz - exp_mz) / theo_mz * 1e6

def match_peaks(
    exp_mz_list: List[float],
    neutral_loss_result: Dict[int, Dict[str, Tuple[List[float], List[float]]]],
    ppm_threshold: float = 20
) -> Tuple[List[Union[int, int]], List[Union[str, None]], List[int]]:
    """
    Match experimental peaks against theoretical fragment ions by selecting the lowest-ppm hit.

    Args:
        exp_mz_list: List of experimental m/z values.
        neutral_loss_result: Nested dictionary of theoretical ion m/z values from calculate_neutral_losses.
        ppm_threshold: Maximum allowed mass error in ppm.

    Returns:
        Tuple of (ion_types, neutral_losses, charges), where 0 / 'None' / 0 denote unmatched peaks.
    """
    # Flatten theoretical peak arrays
    theo_mz_arr = []       # Theoretical m/z values
    ion_type_arr = []      # Signed ion indices (1 -> b1, -1 -> y1, ...)
    loss_type_arr = []     # Neutral loss types (e.g., 'H2O', 'none')
    charge_arr = []        # Fragment charge states

    # Traverse by charge -> loss type -> b ions -> y ions
    for charge in neutral_loss_result.keys():
        loss_dict = neutral_loss_result[charge]
        for loss_type in loss_dict.keys():
            b_loss_mz, y_loss_mz = loss_dict[loss_type]
            
            # Add b ions
            for idx, theo_mz in enumerate(b_loss_mz):
                theo_mz_arr.append(theo_mz)
                ion_type_arr.append(idx + 1)
                loss_type_arr.append(loss_type)
                charge_arr.append(charge)
            
            # Add y ions
            for idx, theo_mz in enumerate(y_loss_mz):
                theo_mz_arr.append(theo_mz)
                ion_type_arr.append(-(idx + 1))
                loss_type_arr.append(loss_type)
                charge_arr.append(charge)

    # Convert to NumPy arrays
    theo_mz_np = np.array(theo_mz_arr, dtype=np.float64)
    ion_type_np = np.array(ion_type_arr, dtype=np.int32)
    loss_type_np = np.array(loss_type_arr, dtype=str)
    charge_np = np.array(charge_arr, dtype=np.int32)
    exp_mz_np = np.array(exp_mz_list, dtype=np.float64)

    # Vectorized ppm error calculation
    ppm_matrix = np.abs(theo_mz_np - exp_mz_np[:, None]) / theo_mz_np * 1e6

    # Select best theoretical match per experimental peak
    num_exp_peaks = len(exp_mz_list)
    ion_types_result = [0] * num_exp_peaks  # 0 indicates no match
    loss_types_result = ['None'] * num_exp_peaks
    charge_result = [0] * num_exp_peaks

    for i in range(num_exp_peaks):
        # Retrieve ppm errors for current experimental peak
        ppm_i = ppm_matrix[i]
        
        # Filter theoretical peaks within ppm threshold
        valid_mask = ppm_i <= ppm_threshold
        if not np.any(valid_mask):
            continue  # No match; keep default values
        
        # Select theoretical peak with minimum ppm error
        valid_ppm = ppm_i[valid_mask]
        min_ppm = np.min(valid_ppm)  # Minimum ppm error
        min_ppm_mask = valid_mask & (ppm_i == min_ppm)
        best_theo_idx = np.where(min_ppm_mask)[0][0]  # First index achieving minimum ppm
        
        # Record matched annotations
        ion_types_result[i] = ion_type_np[best_theo_idx]
        loss_types_result[i] = loss_type_np[best_theo_idx] if loss_type_np[best_theo_idx] != 'none' else 'None'
        charge_result[i] = charge_np[best_theo_idx]

    return ion_types_result, loss_types_result, charge_result


def annotate_mass_spectrum(
    peptide: str,
    mz_array: list,
    precursor_charge: int,
    ppm_threshold: float = 20,
    neutral_loss_types: list[str] = None
) -> dict:
    """
    Annotate experimental MS/MS peaks for a given peptide sequence.

    Pipeline: parse peptide -> calculate b/y ions -> apply neutral losses -> match peaks.

    Args:
        peptide: Peptide sequence string.
        mz_array: List of experimental m/z values.
        precursor_charge: Precursor ion charge state.
        ppm_threshold: Mass matching tolerance in ppm.
        neutral_loss_types: List of neutral loss types to consider.

    Returns:
        Dictionary containing:
            - 'peak_type_values': List of ion type indices (1 -> b1, -1 -> y1, 0 -> unmatched).
            - 'neutral_loss_strings': List of neutral loss labels (e.g., 'H2O', 'NH3', 'None').
            - 'peak_charges': List of matched fragment charges (0 -> unmatched).
    """
    # Initialize output dictionary
    result = {
        'peak_type_values': [],
        'neutral_loss_strings': [],
    }
    
    try:
        
        # Parse peptide sequence
        parsed_pep = parse_peptide(peptide)
        
        # Calculate theoretical b/y ions
        b_y_ions = calculate_b_y_ions(parsed_pep, precursor_charge)
        
        # Calculate neutral-loss ion m/z values
        loss_ions = calculate_neutral_losses(b_y_ions, neutral_loss_types)
        
        # Match experimental peaks
        peak_types = []
        neutral_losses = []
        peak_types, neutral_losses, charges = match_peaks(
                exp_mz_list=mz_array, 
                neutral_loss_result=loss_ions,
                ppm_threshold=ppm_threshold
            )
        
        # Store annotation results
        result['peak_type_values'] = peak_types
        result['neutral_loss_strings'] = neutral_losses
        result['peak_charges'] = charges
        
    
    except Exception as e:
        # Catch annotation failures and fall back to unmatched defaults
        error_msg = f"Annotation failed: {str(e)[:100]}"  # Truncate error message length
        result['peak_type_values'] = [0] * len(mz_array)
        result['neutral_loss_strings'] = ['None'] * len(mz_array)
        result['peak_charges'] = [0] * len(mz_array)
        print(error_msg)
    
    return result


def filter_peaks_by_relative_intensity(
    mz_array: List[float],
    intensity_array: List[float],  # Pre-normalized relative intensities (0-1)
    rel_intensity_threshold: float = 0.01  # Retain peaks with relative intensity >= threshold
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Filter peaks by relative intensity, retaining peaks with intensity >= threshold.

    Args:
        mz_array: Experimental m/z values.
        intensity_array: Pre-normalized relative intensities in [0, 1] matching mz_array length.
        rel_intensity_threshold: Minimum relative intensity threshold in [0, 1] (e.g., 0.01 = 1%).

    Returns:
        Tuple of filtered (mz, intensity) NumPy arrays of equal length.
    """
    # Convert inputs to NumPy arrays
    mz_np = np.asarray(mz_array, dtype=np.float64)
    intensity_np = np.asarray(intensity_array, dtype=np.float64)

    # Handle edge cases
    if len(intensity_np) == 0 or len(mz_np) == 0:
        return np.array([]), np.array([])  # Return empty arrays directly
    if len(mz_np) != len(intensity_np):
        raise ValueError("mz_array and intensity_array must have the same length.")

    # Build boolean mask for peaks meeting the relative intensity threshold
    keep_mask = intensity_np >= rel_intensity_threshold

    # Filter arrays
    filtered_mz = mz_np[keep_mask]
    filtered_intensity = intensity_np[keep_mask]

    return filtered_mz, filtered_intensity