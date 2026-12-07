import torch
from itertools import combinations
from collections import OrderedDict
from typing import Dict

# Atomic elements
PROTON = 1.007276467
ELECTRON = 0.00054858
H = 1.007825035
C = 12.0
O = 15.99491463
N = 14.003074
P = 30.973762
S = 31.972071

# Common chemical groups 
N_TERMINUS = H
C_TERMINUS = O + H
CO = C + O
CHO = C + H + O
NH2 = N + H * 2
H2O = H * 2 + O
NH3 = N + H * 3
CO2 = C + O * 2

residue_mass = {
    'CO': CO,
    'CO2': CO2,
    'CHO': CHO,
    'NH2': NH2,
    'H2O': H2O,
    'NH3': NH3,
    'H2S': H*2 + S,
    'H': H,               # Single H+ loss: 1.0078 Da (deprotonation)
    'H2': H*2,            # Double H+ loss: 2.0157 Da
    'O': O,               # Oxygen atom loss: 15.9949 Da
    'OH': O + H,          # Hydroxyl loss: 17.0073 Da (distinct from NH3)
    'CH3': C + H*3,       # Methyl loss: 15.0235 Da
}

PTM = {
    "OX": 15.99491,  # Oxidation,
    "PHOS": 79.966331, # Phosphorylation,
    "ACET": 42.010565, # Nterm - Acetylation,
}
var_modification_id = {
1: 'OX', # Oxidation
2: 'PHOS', # Phosphorylation
3: 'ACET', # Nterm - Acetylation
}


PTM_RESIDUE = {
    "M": "OX",
    "S": "PHOS",
    "T": "PHOS",
    "Y": "PHOS",
    "X": "ACET"
}

RESIDUE_MASSES  = {
    "G": 57.021464,
    "A": 71.037114,
    "S": 87.032028,
    "P": 97.052764,
    "V": 99.068414,
    "T": 101.047670,
    "C(carbamidomethyl)":160.030649,
    "L": 113.084064,
    "I": 113.084064,
    "N": 114.042927,
    "D": 115.026943,
    "Q": 128.058578,
    "K": 128.094963,
    "E": 129.042593,
    "M": 131.040485,
    "H": 137.058912,
    "F": 147.068414,
    "R": 156.101111,
    "Y": 163.063329,
    "W": 186.079313,
####### Amino acid modifications.
    "M(ox)":147.035400,
    "N(deamide)": 115.026943,
    "Q(deamide)": 129.042594,
# N-terminal modifications.
    "(acetyl)": 42.010565,    
    "(carbamyl)": 43.005814,      
    "(-nh3)": -17.026549,      
    "(carbamyl)(-nh3)": 25.980265,
    }


AMINO_ACIDS = ["[PAD]"] + list(RESIDUE_MASSES.keys()) + ["[EOS]", "[CLS]", "[ENC]", "[DEC]", "[MASK]"]
ACT_TO_IDX = {"HCD" : 0, "CID" : 1, "ETD" : 2, "ETHCD" : 3, "ETCID" : 4, "UNK": 5}
IDX_TO_ACT = {idx: act for act, idx in ACT_TO_IDX.items()}
IDX_TO_AA = {i: aa for i, aa in enumerate(AMINO_ACIDS)}
AA_TO_IDX = {aa: i for i, aa in IDX_TO_AA.items()}
NL_TO_IDX = OrderedDict([
    ("None", 0),
    ("H2O", 1),
    ("NH3", 2),
])
IDX_TO_NL = {idx: nl_type for nl_type, idx in NL_TO_IDX.items()}
AA_TO_MOD = {
    AA_TO_IDX["M"]: AA_TO_IDX["M(ox)"],
    AA_TO_IDX["N"]: AA_TO_IDX["N(deamide)"],
    AA_TO_IDX["Q"]: AA_TO_IDX["Q(deamide)"],
}
N_MOD = [
    AA_TO_IDX["(acetyl)"],
    AA_TO_IDX["(carbamyl)"],
    AA_TO_IDX["(-nh3)"],
    AA_TO_IDX["(carbamyl)(-nh3)"],
]

SIDE_MOD_OFFSET: Dict[int, float] = {
    AA_TO_IDX["M"]: RESIDUE_MASSES["M(ox)"] - RESIDUE_MASSES["M"],
    AA_TO_IDX["N"]: RESIDUE_MASSES["N(deamide)"] - RESIDUE_MASSES["N"],
    AA_TO_IDX["Q"]: RESIDUE_MASSES["Q(deamide)"] - RESIDUE_MASSES["Q"],
}

N_TERM_OFFSET: Dict[int, float] = {
    AA_TO_IDX["(acetyl)"]: RESIDUE_MASSES["(acetyl)"],
    AA_TO_IDX["(carbamyl)"]: RESIDUE_MASSES["(carbamyl)"],
    AA_TO_IDX["(-nh3)"]: RESIDUE_MASSES["(-nh3)"],
    AA_TO_IDX["(carbamyl)(-nh3)"]: RESIDUE_MASSES["(carbamyl)(-nh3)"],
}

def calculate_pep_mass(peptide_input, residue_masses=None):
    """
    Calculate peptide residue mass (excluding H2O) from either a string or token sequence.

    Args:
        peptide_input: Either a peptide string (e.g., "PEPTIDE") or a sequence/tensor
            of integer token indices.
        residue_masses: Residue mass lookup dictionary (defaults to RESIDUE_MASSES).

    Returns:
        Total residue mass in Daltons (Da), excluding terminal H2O.
    """
    if residue_masses is None:
        residue_masses = RESIDUE_MASSES
    
    mass = 0.0
    
    # Dispatch based on input type: string vs. token sequence
    if isinstance(peptide_input, str):
        # String input: iterate over characters directly
        for aa in peptide_input:
            m = residue_masses.get(aa, 0.0)
            if m > 0:  # Accumulate positive amino acid masses only
                mass += m
    else:
        # Token input: handle tensors and integer indices
        max_idx = len(IDX_TO_AA) if not isinstance(IDX_TO_AA, torch.Tensor) else IDX_TO_AA.shape[0]
        
        for token in peptide_input:
            # Convert tensor element to Python int
            if isinstance(token, torch.Tensor):
                token = token.item()
            
            # Validate token index bounds
            if not isinstance(token, int) or token < 0 or token >= max_idx:
                continue  # Skip invalid tokens
            
            # Resolve amino acid symbol
            if isinstance(IDX_TO_AA, torch.Tensor):
                aa = IDX_TO_AA[token].item()  # Convert to Python string
            else:
                aa = IDX_TO_AA[token]
            
            # Accumulate residue mass
            m = residue_masses.get(aa, 0.0)
            if m > 0:  # Accumulate positive amino acid masses only
                mass += m
    
    return mass

def compute_optional_ptm(peptide, neutral_mass, pep_mass, mod: list = None, max_modification: int = 3, tolerance: float = 0.1):
    """
    Enumerate candidate PTM combinations bridging the mass gap between pep_mass and neutral_mass.

    Args:
        peptide: Unmodified peptide sequence string.
        neutral_mass: Target neutral peptide mass (Da).
        pep_mass: Unmodified peptide mass (Da).
        mod: List of allowed modification keys; if None, all keys in PTM are considered.
        max_modification: Maximum number of simultaneous modifications.
        tolerance: Mass matching tolerance in Daltons (default: 0.1).

    Yields:
        Candidate modification lists, each containing (position, ptm_type) tuples.
    """
    # Compute mass difference
    gap = neutral_mass - pep_mass
    
    # Return if gap is negative beyond tolerance
    if gap < -tolerance:
        return
    
    # Return if gap is already within tolerance (no modification needed)
    if abs(gap) <= tolerance:
        return
    aa_index = {
        'S': [],
        'T': [],
        'Y': [],
        'M': [],
    }
    
    if mod is None:
        mod = list(PTM.keys())  # Consider all PTMs if unspecified
    
    # Collect internal side-chain modification sites (excluding termini)
    for idx, aa in enumerate(peptide):
        if aa in aa_index:
            if idx == 0 or idx == len(peptide) - 1:
                continue  # Skip N- and C-terminal positions
            aa_index[aa].append(idx)
    
    # Build candidate modification pool
    mod_bags = []
    
    # Add side-chain modifications
    for aa in aa_index:
        ptm_type = PTM_RESIDUE.get(aa)
        if ptm_type and ptm_type in mod:
            for idx in aa_index[aa]:
                mod_bags.append((idx, ptm_type))
    
    # Add N-terminal acetylation if permitted
    if 'ACET' in mod and len(peptide) > 0:
        mod_bags.append((0, 'ACET'))  # Position 0 denotes the N-terminus
    
    # Return if no candidate sites exist
    if not mod_bags:
        return
    
    # Enumerate modification combinations matching the mass gap within tolerance
    for n_mods in range(1, min(max_modification + 1, len(mod_bags) + 1)):
        for mod_combination in combinations(mod_bags, n_mods):
            # Compute total mass shift for this combination
            total_mod_mass = sum(PTM[ptm_type] for _, ptm_type in mod_combination)
            
            # Check mass tolerance
            if abs(total_mod_mass - gap) <= tolerance:
                yield list(mod_combination)


def apply_modifications_to_peptide(peptide: str, mod_combination: list) -> str:
    """
    Apply a list of modifications to an unmodified peptide sequence string.

    Args:
        peptide: Unmodified peptide sequence string.
        mod_combination: List of (position, ptm_type) tuples.

    Returns:
        Modified peptide sequence string.
    """
    if not mod_combination:
        return peptide
    
    # Separate N-terminal and side-chain modifications
    n_term_mods = []
    side_chain_mods = []
    
    for pos, ptm_type in mod_combination:
        if ptm_type == 'ACET' and pos == 0:
            n_term_mods.append(ptm_type)
        else:
            side_chain_mods.append((pos, ptm_type))
    
    # Apply side-chain modifications in reverse positional order to preserve indices
    sorted_side_mods = sorted(side_chain_mods, key=lambda x: x[0], reverse=True)
    
    # Convert peptide string to list for in-place modification
    peptide_list = list(peptide)
    
    # Apply side-chain modifications
    for pos, ptm_type in sorted_side_mods:
        if ptm_type == 'OX':
            # Methionine oxidation
            if 0 < pos < len(peptide_list) and peptide_list[pos] == 'M':
                peptide_list[pos] = 'M(ox)'
        elif ptm_type == 'PHOS':
            # Serine/threonine/tyrosine phosphorylation
            if 0 < pos < len(peptide_list):
                aa = peptide_list[pos]
                if aa in ['S', 'T', 'Y']:
                    peptide_list[pos] = f'{aa}(phos)'
    
    # Reconstruct peptide string
    result = ''.join(peptide_list)
    
    # Prepend N-terminal modification
    if n_term_mods:
        result = '(acetyl)' + result
    
    return result