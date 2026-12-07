"""
Peptide sequence utilities for normalizing diverse post-translational modification formats.

Supported modification formats:
- Symbolic notation: <deam>, <ox>, <cmm>
- ProForma: M[Oxidation], C[Carbamidomethyl]
- Mass shifts: M(+15.99), C(+57.02), M(+15.995)
- Simplified notation: M(ox), C(carbamidomethyl)
- Unimod: M[UNIMOD:35]
- N-terminal modifications: pyro-, pyro-C<cmm>
"""

import re
from typing import Tuple, Optional
import torch
from src.utils.constants import RESIDUE_MASSES, AA_TO_IDX


class UnsupportedModificationError(Exception):
    """Raised when an unsupported peptide modification format is encountered."""
    pass


def normalize_modification(peptide: str) -> str:
    """
    Normalize diverse modification notations into keys matching RESIDUE_MASSES.

    Supported input formats:
    - Symbolic notation: <deam>, <ox>, <cmm>
    - ProForma: M[Oxidation], C[Carbamidomethyl]
    - Mass shifts: M(+15.99), C(+57.02), M(+15.995)
    - Simplified notation: M(ox), C(carbamidomethyl)
    - Unimod: M[UNIMOD:35]
    - N-terminal modifications: pyro-, pyro-C<cmm>

    Output format examples: M(ox), C(carbamidomethyl), N(deamide), Q(deamide).
    """
    if not peptide:
        return ''
    
    normalized = peptide
    
    # 1. Symbolic notation
    normalized = re.sub(r'pyro-', r'(-nh3)', normalized)
    normalized = re.sub(r'<cmm>', r'(carbamidomethyl)', normalized)
    normalized = re.sub(r'<ox>', r'(ox)', normalized)
    normalized = re.sub(r'<deam>', r'(deamide)', normalized)
    
    # 2. ProForma notation
    modification_map = {
        r'\[Oxidation\]': '(ox)',
        r'\[oxidation\]': '(ox)',
        r'\[Carbamidomethyl\]': '(carbamidomethyl)',
        r'\[carbamidomethyl\]': '(carbamidomethyl)',
        r'\[Deamidated\]': '(deamide)',
        r'\[deamidated\]': '(deamide)',
        r'\[Acetyl\]': '(acetyl)',
        r'\[acetyl\]': '(acetyl)',
        r'\[Phospho\]': '(phos)',
        r'\[phospho\]': '(phos)',
    }
    for pattern, replacement in modification_map.items():
        normalized = re.sub(pattern, replacement, normalized, flags=re.IGNORECASE)
    
    # 3. Unimod notation
    unimod_map = {
        r'\[UNIMOD:35\]': '(ox)',  # Oxidation
        r'\[UNIMOD:4\]': '(carbamidomethyl)',  # Carbamidomethyl
        r'\[UNIMOD:7\]': '(deamide)',  # Deamidated
        r'\[UNIMOD:1\]': '(acetyl)',  # Acetyl
    }
    for pattern, replacement in unimod_map.items():
        normalized = re.sub(pattern, replacement, normalized, flags=re.IGNORECASE)
    
    # 4. Mass shift notation
    mass_offset_map = {
        r'\(\+15\.99\d*\)': '(ox)',
        r'\(\+15\.995\)': '(ox)',
        r'\(\+57\.02\d*\)': '(carbamidomethyl)',
        r'\(\+57\.021\)': '(carbamidomethyl)',
        r'\(\+0\.98\d*\)': '(deamide)',
        r'\(\+\.98\d*\)': '(deamide)',
        r'\(\+42\.01\d*\)': '(acetyl)',
    }
    for pattern, replacement in mass_offset_map.items():
        normalized = re.sub(pattern, replacement, normalized, flags=re.IGNORECASE)
    
    # 5. Convert bracketed mass shifts (e.g., M[+15.995] -> M(+15.995))
    normalized = re.sub(r'\[(\+[\d.]+)\]', r'(\1)', normalized)
    
    # 6. Normalize N-terminal modifications
    n_term_patterns = [
        (r'^\(acetyl\)', '(acetyl)'),
        (r'^\(carbamyl\)', '(carbamyl)'),
        (r'^\(carbamoyl\)', '(carbamyl)'),
    ]
    for pattern, replacement in n_term_patterns:
        normalized = re.sub(pattern, replacement, normalized, flags=re.IGNORECASE)
    
    return normalized


def convert_proforma_mod(mod_name: str) -> str:
    """Convert a ProForma modification name to standard parenthesized format."""
    mod_lower = mod_name.lower()
    
    if 'oxidation' in mod_lower or 'ox' in mod_lower:
        return '(ox)'
    elif 'carbamidomethyl' in mod_lower or 'cmm' in mod_lower:
        return '(carbamidomethyl)'
    elif 'deamidat' in mod_lower or 'deam' in mod_lower:
        return '(deamide)'
    elif 'acetyl' in mod_lower or 'acet' in mod_lower:
        return '(acetyl)'
    elif 'phospho' in mod_lower or 'phos' in mod_lower:
        return '(phos)'
    else:
        # Return original format if unrecognized (may fail downstream validation)
        return f'({mod_name})'


def process_peptide_with_modifications(
    peptide: str,
    max_len: int = 50,
    skip_unsupported: bool = True
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """
    Parse, normalize, and tokenize a peptide sequence with modifications.

    Args:
        peptide: Peptide sequence string.
        max_len: Maximum token sequence length (padded or truncated to this length).
        skip_unsupported: If True, return None on unsupported modifications; if False, raise an error.

    Returns:
        Tuple of (peptide_tokens, peptide_mask), or None if unsupported and skip_unsupported=True.

    Raises:
        UnsupportedModificationError: If an unsupported modification is encountered and skip_unsupported=False.
    """
    if not peptide:
        peptide = ""
    
    try:
        # Normalize modification syntax
        peptide = normalize_modification(peptide)
        
        # Replace isoleucine with leucine (I -> L)
        peptide = peptide.replace("I", "L")
        
        # Extract leading N-terminal modification (e.g., (acetyl))
        n_term_mod = None
        if peptide.startswith('('):
            n_term_match = re.match(r'^\([^)]+\)', peptide)
            if n_term_match:
                n_term_mod = n_term_match.group()
                peptide = peptide[len(n_term_mod):]
        
        # Split into amino acid units (uppercase letter with optional parenthesized modification)
        pattern = re.compile(r'[A-Z](?:\([^)]+\))?')
        aa_matches = pattern.findall(peptide)
        
        if not aa_matches:
            # Fall back to character-level splitting if regex finds no matches
            aa_matches = list(peptide)
        
        # Build sequence token list
        peptide_list = []
        
        # Prepend N-terminal modification if present and supported
        if n_term_mod:
            if n_term_mod not in RESIDUE_MASSES:
                if skip_unsupported:
                    return None
                raise UnsupportedModificationError(f"Unsupported N-terminal modification: {n_term_mod}")
            peptide_list.append(n_term_mod)
        
        # Process each amino acid unit
        for unit in aa_matches:
            if unit in RESIDUE_MASSES:
                peptide_list.append(unit)
            else:
                # Fall back to extracting the base amino acid
                base_aa = unit[0] if unit else ''
                if base_aa:
                    # Default treatment: C -> C(carbamidomethyl)
                    if base_aa == 'C':
                        mod_unit = 'C(carbamidomethyl)'
                        if mod_unit in RESIDUE_MASSES:
                            peptide_list.append(mod_unit)
                        elif base_aa in RESIDUE_MASSES:
                            peptide_list.append(base_aa)
                        else:
                            if skip_unsupported:
                                return None
                            raise UnsupportedModificationError(f"Unsupported amino acid unit: {unit}")
                    elif base_aa in RESIDUE_MASSES:
                        peptide_list.append(base_aa)
                    else:
                        if skip_unsupported:
                            return None
                        raise UnsupportedModificationError(f"Unsupported amino acid unit: {unit}")
                else:
                    if skip_unsupported:
                        return None
                    raise UnsupportedModificationError(f"Unable to parse amino acid unit: {unit}")
        
        peptide_list.append("[EOS]")
        
        # Tokenization
        pep_tokens = []
        for aa in peptide_list:
            if aa in AA_TO_IDX:
                pep_tokens.append(AA_TO_IDX[aa])
            else:
                if skip_unsupported:
                    return None
                raise UnsupportedModificationError(f"Amino acid unit '{aa}' is not in AA_TO_IDX.")
        
        # Pad or truncate to max_len
        if len(pep_tokens) < max_len:
            mask = [True] * len(pep_tokens) + [False] * (max_len - len(pep_tokens))
            pep_tokens += [AA_TO_IDX['[PAD]']] * (max_len - len(pep_tokens))
        else:
            pep_tokens = pep_tokens[:max_len]
            mask = [True] * max_len
        
        return (
            torch.tensor(pep_tokens),
            torch.tensor(mask, dtype=torch.bool)
        )
    
    except UnsupportedModificationError:
        if skip_unsupported:
            return None
        raise
    except Exception as e:
        if skip_unsupported:
            return None
        raise UnsupportedModificationError(f"Error processing peptide: {e}") from e

