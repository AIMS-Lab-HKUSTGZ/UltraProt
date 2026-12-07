"""Compute spectral similarity metrics between predicted and experimental MGF files."""
import re
from pathlib import Path
import numpy as np
from pyteomics import mgf
from tqdm import tqdm
from typing import Dict, List, Tuple
from scipy.spatial.distance import cosine
from scipy.stats import pearsonr

# Mass offsets for b/y fragment ions: b = (m + H+) / z, y = (m + H2O + H+) / z
PROTON_MASS = 1.007276467
H2O_MASS = 18.01056
ION_OFFSET_B = PROTON_MASS
ION_OFFSET_Y = PROTON_MASS + H2O_MASS


def _parse_peptide_sequence(sequence: str) -> List[str]:
    """Parse a peptide string into residue tokens (e.g., M(ox), C(carbamidomethyl))."""
    # Match an uppercase amino acid optionally followed by a parenthesized modification
    pattern = re.compile(r'[A-Z](?:\([a-z]+\))?')
    return pattern.findall(sequence)


def _aa_mass(aa: str) -> float:
    """Return the monoisotopic residue mass consistent with constants."""
    from src.utils.constants import RESIDUE_MASSES
    m = RESIDUE_MASSES.get(aa, 0.0)
    if m > 0:
        return m
    if len(aa) >= 1:
        return RESIDUE_MASSES.get(aa[0], 0.0)
    return 0.0


def get_by_ion_mz_list(sequence: str, charge: int, max_charge: int = 3) -> List[float]:
    """
    Compute theoretical b- and y-ion m/z values for charge states 1 to max_charge.

    Formula: b-ion m/z = (mass + ION_OFFSET_B) / z, y-ion m/z = (mass + ION_OFFSET_Y) / z.
    Returns the unique list of theoretical b/y ion m/z values for peak filtering.
    """
    units = _parse_peptide_sequence(sequence)
    if not units:
        return []
    masses = [_aa_mass(u) for u in units]
    forward = []
    s = 0.0
    for m in masses:
        s += m
        forward.append(s)
    backward = []
    s = 0.0
    for m in reversed(masses):
        s += m
        backward.append(s)
    backward = backward[::-1]
    out = []
    z_max = min(charge, max_charge)
    for mass in forward[:-1]:
        for z in range(1, z_max + 1):
            out.append((mass + ION_OFFSET_B) / z)
    for mass in backward[:-1]:
        for z in range(1, z_max + 1):
            out.append((mass + ION_OFFSET_Y) / z)
    return list(set(out))


def filter_spectrum_to_by_ions(
    mz: np.ndarray,
    intensity: np.ndarray,
    by_mz_list: List[float],
    tolerance: float = 0.1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Retain only spectrum peaks within the m/z tolerance of theoretical b/y ions."""
    if len(by_mz_list) == 0 or len(mz) == 0:
        return np.array([], dtype=mz.dtype), np.array([], dtype=intensity.dtype)
    by_arr = np.array(by_mz_list, dtype=np.float64)
    keep = np.zeros(len(mz), dtype=bool)
    for i in range(len(mz)):
        d = np.abs(by_arr - mz[i])
        if np.min(d) <= tolerance:
            keep[i] = True
    return mz[keep], intensity[keep]


def load_mgf_spectra(mgf_path: str) -> Dict[str, Dict]:
    """
    Load all spectra from an MGF file.

    Args:
        mgf_path: Path to the MGF file.

    Returns:
        Dictionary mapping spectrum title to spectrum data.
    """
    spectra = {}
    
    reader = mgf.read(
        mgf_path,
        convert_arrays=1,
        read_charges=False,
        read_ions=False,
        use_header=False,
        use_index=False,
        dtype=np.float32
    )
    
    for idx, spectrum in enumerate(tqdm(reader, desc=f"Loading {Path(mgf_path).name}")):
        params = spectrum.get('params', {})
        
        # Use title as the unique spectrum identifier
        title = params.get('title', f'scan_{idx}')
        identifier = title
        
        mz_array = spectrum.get('m/z array', np.array([], dtype=np.float32))
        intensity_array = spectrum.get('intensity array', np.array([], dtype=np.float32))
        
        spectra[identifier] = {
            'mz': mz_array,
            'intensity': intensity_array,
            'title': title,
            'precursor_mz': float(params.get('pepmass', [0.0])[0] if isinstance(params.get('pepmass'), (list, tuple)) else params.get('pepmass', 0.0)),
            'charge': int(params.get('charge', [1])[0] if isinstance(params.get('charge'), (list, tuple)) else params.get('charge', 1)),
        }
    
    return spectra


def load_mgf_spectra_with_meta(mgf_path: str) -> Dict[str, Dict]:
    """Load spectra from an MGF file, including the peptide 'sequence' field (from SEQ/seq)."""
    spectra = {}
    reader = mgf.read(
        mgf_path,
        convert_arrays=1,
        read_charges=False,
        read_ions=False,
        use_header=False,
        use_index=False,
        dtype=np.float32,
    )
    for idx, spectrum in enumerate(tqdm(reader, desc=f"Loading {Path(mgf_path).name}")):
        params = spectrum.get('params', {})
        title = params.get('title', f'scan_{idx}')
        seq = params.get('seq', '') or params.get('SEQ', '')
        mz_array = spectrum.get('m/z array', np.array([], dtype=np.float32))
        intensity_array = spectrum.get('intensity array', np.array([], dtype=np.float32))
        pep = params.get('pepmass', [0.0])
        ch = params.get('charge', [1])
        spectra[title] = {
            'mz': mz_array,
            'intensity': intensity_array,
            'title': title,
            'precursor_mz': float(pep[0] if isinstance(pep, (list, tuple)) else pep),
            'charge': int(ch[0] if isinstance(ch, (list, tuple)) else ch),
            'sequence': str(seq).strip() if seq else '',
        }
    return spectra


def align_spectra(
    mz1: np.ndarray,
    intensity1: np.ndarray,
    mz2: np.ndarray,
    intensity2: np.ndarray,
    tolerance: float = 0.1
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Align two spectra onto a shared m/z grid within the specified tolerance.

    Args:
        mz1: m/z array of the first spectrum.
        intensity1: Intensity array of the first spectrum.
        mz2: m/z array of the second spectrum.
        intensity2: Intensity array of the second spectrum.
        tolerance: m/z matching tolerance in Daltons (Da).

    Returns:
        Tuple of aligned (mz1, intensity1, mz2, intensity2) arrays.
    """
    if len(mz1) == 0 or len(mz2) == 0:
        return mz1, intensity1, mz2, intensity2
    
    # Merge and sort all unique m/z values
    all_mz = np.unique(np.concatenate([mz1, mz2]))
    all_mz = np.sort(all_mz)
    
    # Project each spectrum onto the unified m/z grid
    aligned_int1 = np.zeros_like(all_mz)
    aligned_int2 = np.zeros_like(all_mz)
    
    # For each grid m/z, find the nearest peak within tolerance
    for i, target_mz in enumerate(all_mz):
        # Spectrum 1
        if len(mz1) > 0:
            idx1 = np.argmin(np.abs(mz1 - target_mz))
            if np.abs(mz1[idx1] - target_mz) <= tolerance:
                aligned_int1[i] = intensity1[idx1]
        
        # Spectrum 2
        if len(mz2) > 0:
            idx2 = np.argmin(np.abs(mz2 - target_mz))
            if np.abs(mz2[idx2] - target_mz) <= tolerance:
                aligned_int2[i] = intensity2[idx2]
    
    return all_mz, aligned_int1, all_mz, aligned_int2


def cosine_similarity(intensity1: np.ndarray, intensity2: np.ndarray) -> float:
    """Compute cosine similarity between two intensity vectors."""
    if len(intensity1) == 0 or len(intensity2) == 0:
        return 0.0
    
    # Check vector norms
    norm1 = np.linalg.norm(intensity1)
    norm2 = np.linalg.norm(intensity2)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    return 1.0 - cosine(intensity1, intensity2)


def spectral_angle(intensity1: np.ndarray, intensity2: np.ndarray) -> float:
    """Compute normalized spectral angle similarity between two intensity vectors."""
    if len(intensity1) == 0 or len(intensity2) == 0:
        return 0.0
    
    dot = np.dot(intensity1, intensity2)
    norm1 = np.linalg.norm(intensity1)
    norm2 = np.linalg.norm(intensity2)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    cos_angle = dot / (norm1 * norm2)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    angle = np.arccos(cos_angle)
    
    # Convert angle to similarity in [0, 1] (smaller angle indicates higher similarity)
    return 1.0 - (angle / np.pi)


def pearson_correlation(intensity1: np.ndarray, intensity2: np.ndarray) -> float:
    """Compute Pearson correlation coefficient between two intensity vectors."""
    if len(intensity1) == 0 or len(intensity2) == 0 or len(intensity1) != len(intensity2):
        return 0.0
    
    if np.std(intensity1) == 0 or np.std(intensity2) == 0:
        return 0.0
    
    corr, _ = pearsonr(intensity1, intensity2)
    return corr if not np.isnan(corr) else 0.0


def calculate_similarity(
    pred_mz: np.ndarray,
    pred_intensity: np.ndarray,
    true_mz: np.ndarray,
    true_intensity: np.ndarray,
    tolerance: float = 0.1
) -> Dict[str, float]:
    """
    Compute multiple spectral similarity metrics between predicted and true spectra.

    Args:
        pred_mz: Predicted spectrum m/z array.
        pred_intensity: Predicted spectrum intensity array.
        true_mz: Ground-truth spectrum m/z array.
        true_intensity: Ground-truth spectrum intensity array.
        tolerance: m/z alignment tolerance in Da.

    Returns:
        Dictionary of computed similarity metrics.
    """
    # Align spectra
    _, aligned_pred_int, _, aligned_true_int = align_spectra(
        pred_mz, pred_intensity, true_mz, true_intensity, tolerance
    )
    
    # Compute similarity metrics
    results = {
        'cosine_similarity': cosine_similarity(aligned_pred_int, aligned_true_int),
        'spectral_angle': spectral_angle(aligned_pred_int, aligned_true_int),
        'pearson_correlation': pearson_correlation(aligned_pred_int, aligned_true_int),
    }
    
    return results


def compare_mgf_files(
    pred_mgf_path: str,
    true_mgf_path: str,
    tolerance: float = 0.1
) -> None:
    """
    Compare spectra across two MGF files matched by TITLE.

    Args:
        pred_mgf_path: Path to the predicted MGF file.
        true_mgf_path: Path to the ground-truth MGF file.
        tolerance: m/z alignment tolerance in Da.
    """
    print("Loading MGF files...")
    pred_spectra = load_mgf_spectra(pred_mgf_path)
    true_spectra = load_mgf_spectra(true_mgf_path)
    
    print(f"Predicted spectra: {len(pred_spectra)}")
    print(f"Ground-truth spectra: {len(true_spectra)}")
    
    results = []
    
    # Match spectra by TITLE and compute similarity metrics
    print("Computing spectral similarities...")
    matched_count = 0
    for identifier, pred_data in tqdm(pred_spectra.items(), desc="Computing similarity"):
        if identifier not in true_spectra:
            continue
        
        matched_count += 1
        true_data = true_spectra[identifier]
        
        # Compute pairwise similarity
        similarity = calculate_similarity(
            pred_data['mz'],
            pred_data['intensity'],
            true_data['mz'],
            true_data['intensity'],
            tolerance
        )
        
        results.append(similarity)
    
    print(f"\nMatched spectra: {matched_count}")
    
    if len(results) > 0:
        # Aggregate summary statistics
        cosine_sims = [r['cosine_similarity'] for r in results]
        spectral_angles = [r['spectral_angle'] for r in results]
        pearson_corrs = [r['pearson_correlation'] for r in results]
        
        print("\nSimilarity statistics:")
        print(f"  Cosine similarity:   {np.mean(cosine_sims):.4f} ± {np.std(cosine_sims):.4f}")
        print(f"  Spectral angle:      {np.mean(spectral_angles):.4f} ± {np.std(spectral_angles):.4f}")
        print(f"  Pearson correlation: {np.mean(pearson_corrs):.4f} ± {np.std(pearson_corrs):.4f}")
    else:
        print("\nNo matched spectra found.")

