"""Database construction and serialization module."""
import pickle
import gc
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
try:
    import faiss
except ImportError:
    faiss = None
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.inference.database_search.embedding_computer import compute_peptide_embeddings


def _create_faiss_index(embedding_dim: int) -> Any:
    """Create an in-memory FAISS index (IndexFlatIP)."""
    if faiss is None:
        raise ImportError(
            "faiss is required when use_faiss=True. Install with `pip install faiss-cpu` "
            "or pass `use_faiss=False`."
        )
    index = faiss.IndexFlatIP(embedding_dim)
    return index


def _cleanup_memory(device: torch.device):
    """Release host and GPU memory."""
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    gc.collect()


def build_database(
    model,
    peptide_loader: DataLoader,
    device: torch.device,
    database_dir: Path,
    use_fp16: bool = True,
    use_faiss: bool = True,
) -> None:
    """
    Build and save a peptide embedding database using streaming to avoid OOM.

    Args:
        model: Encoding model.
        peptide_loader: Peptide DataLoader (entries pre-sorted by mass).
        device: Target computation device.
        database_dir: Output directory for database files.
        use_fp16: Whether to use FP16 mixed precision.
        use_faiss: Whether to build a FAISS index (if False, only embeddings and metadata are saved).
    """
    if use_faiss and faiss is None:
        raise ImportError(
            "faiss is required when use_faiss=True. Install with `pip install faiss-cpu` "
            "or set `datasets.use_faiss=false`."
        )

    database_dir = Path(database_dir)
    database_dir.mkdir(parents=True, exist_ok=True)
    
    total_samples = peptide_loader.dataset.total_samples
    use_fp16 = use_fp16 and device.type == 'cuda' and torch.cuda.is_available()
    
    print(f"Total samples: {total_samples}")
    if use_fp16:
        print("Using FP16 mixed precision")
    
    model.eval()
    
    # Initialize variables
    index: Optional[Any] = None
    embedding_dim: Optional[int] = None
    embeddings_memmap: Optional[np.memmap] = None
    embeddings_file = database_dir / 'embeddings.npy'
    
    all_peptides: List[str] = []
    all_decoys: List[bool] = []
    all_masses: List[float] = []
    
    total_count = 0
    
    for batch_idx, batch in enumerate(tqdm(peptide_loader, desc="Processing batches")):
        batch_embeddings, batch_metadata = compute_peptide_embeddings(
            model, batch, device, use_fp16=use_fp16
        )
        
        batch_size = batch_embeddings.shape[0]
        batch_embeddings_fp32 = batch_embeddings.astype(np.float32)
        
        # Initialize embedding dimension and .npy memmap storage (writes valid .npy header while streaming)
        if embedding_dim is None:
            embedding_dim = batch_embeddings.shape[1]
            dtype = np.float16 if use_fp16 else np.float32
            embeddings_memmap = np.lib.format.open_memmap(
                embeddings_file, mode='w+', dtype=dtype, shape=(total_samples, embedding_dim)
            )
            
            # Initialize FAISS index if enabled
            if use_faiss:
                index = _create_faiss_index(embedding_dim)
        
        # Add batch embeddings to FAISS index if enabled
        if use_faiss and index is not None:
            index.add(batch_embeddings_fp32)
        
        # Write to memmap in batches to reduce flush overhead
        embeddings_memmap[total_count:total_count + batch_size] = batch_embeddings
        
        # Collect metadata
        all_peptides.extend(batch_metadata['peptides'])
        all_decoys.extend(batch_metadata['decoys'])
        all_masses.extend(batch_metadata['masses'])
        total_count += batch_size
        
        del batch_embeddings, batch_embeddings_fp32
        if (batch_idx + 1) % 1000 == 0:
            embeddings_memmap.flush()
            _cleanup_memory(device)
    
    # Finalize memmap write
    if embeddings_memmap is not None:
        embeddings_memmap.flush()
        del embeddings_memmap

    # Guarantee deterministic global mass ordering across embeddings, metadata, masses, and optional FAISS index
    # (multi-worker IterableDataset DataLoaders interleave worker shards out of global order)
    masses_arr = np.array(all_masses, dtype=np.float32)
    peptides_arr = np.array(all_peptides, dtype=object)
    decoys_arr = np.array(all_decoys, dtype=bool)
    order = np.lexsort((decoys_arr.astype(np.int8), peptides_arr, masses_arr))
    already_ordered = bool(len(order) <= 1 or np.array_equal(order, np.arange(len(order))))
    if not already_ordered and embedding_dim is not None:
        print("Reordering database entries by global mass order...")
        src_mm = np.load(embeddings_file, mmap_mode='r')
        tmp_emb = database_dir / 'embeddings.sorted.tmp.npy'
        dst_mm = np.lib.format.open_memmap(
            tmp_emb, mode='w+', dtype=src_mm.dtype, shape=(total_count, embedding_dim)
        )
        chunk = 65536
        for start in range(0, total_count, chunk):
            end = min(start + chunk, total_count)
            dst_mm[start:end] = src_mm[order[start:end]]
        dst_mm.flush()
        del dst_mm, src_mm
        tmp_emb.replace(embeddings_file)
        masses_arr = masses_arr[order]
        all_peptides = [all_peptides[int(i)] for i in order]
        all_decoys = [bool(all_decoys[int(i)]) for i in order]
        all_masses = [float(m) for m in masses_arr]
        if use_faiss and index is not None:
            # Rebuild FAISS index in exact sorted order so FAISS IDs stay aligned with metadata/masses
            del index
            index = _create_faiss_index(embedding_dim)
            sorted_mm = np.load(embeddings_file, mmap_mode='r')
            for start in range(0, total_count, chunk):
                end = min(start + chunk, total_count)
                index.add(np.asarray(sorted_mm[start:end], dtype=np.float32))
            del sorted_mm

    # Save FAISS index if enabled
    if use_faiss and index is not None:
        print("Saving FAISS index...")
        faiss_index_file = database_dir / 'faiss_index.bin'
        faiss.write_index(index, str(faiss_index_file))
        print(f"  Index type: {type(index).__name__}")
        print(f"  Index size: {faiss_index_file.stat().st_size / 1024 / 1024 / 1024:.2f} GB")
        del index
    else:
        print("Skipping FAISS index (use_faiss=False)")
    
    # Save metadata
    metadata = {
        'peptides': all_peptides,
        'decoys': all_decoys,
        'masses': all_masses,
        'embedding_dim': embedding_dim,
        'embedding_dtype': str(np.dtype(dtype)) if embedding_dim is not None else None,
    }
    with open(database_dir / 'metadata.pkl', 'wb') as f:
        pickle.dump(metadata, f)
    np.save(database_dir / 'masses.npy', masses_arr)
    
    _cleanup_memory(device)
    
    print(f"\nDatabase completed: {database_dir.absolute()}")
    print(f"  Total: {total_count}, Target: {sum(1 - np.array(all_decoys, dtype=int))}, Decoy: {sum(all_decoys)}")

