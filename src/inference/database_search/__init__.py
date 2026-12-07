"""
Database search module.

Provides:
- DatabaseSearcher: Database search and management (indexing, searching, FDR control, and result export)
- build_database: Streaming peptide embedding database builder
- compute_spectrum_embeddings / compute_peptide_embeddings: Spectrum and peptide embedding utilities
"""

from src.inference.database_search.database_searcher import DatabaseSearcher
from src.inference.database_search.database_builder import build_database
from src.inference.database_search.embedding_computer import (
    compute_spectrum_embeddings,
    compute_peptide_embeddings
)

__all__ = [
    'DatabaseSearcher',
    'build_database',
    'compute_spectrum_embeddings',
    'compute_peptide_embeddings',
]
