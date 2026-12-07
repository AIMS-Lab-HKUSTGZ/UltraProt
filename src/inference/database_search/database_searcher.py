"""Database search and management module."""
import csv
import pickle
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
try:
    import faiss
except ImportError:
    faiss = None
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import os   

from src.utils.constants import H2O, PROTON, calculate_pep_mass

class DatabaseSearcher:
    """FAISS-backed database search engine and manager for indexing, search, FDR control, and result export."""
    
    def __init__(
        self,
        database_dir: Optional[Path] = None,
        use_gpu: bool = True,
        gpu_id: int = 0
    ):
        """
        Initialize the database searcher.

        Args:
            database_dir: Path to the database directory (required for search; optional when building).
            use_gpu: Whether to enable GPU acceleration for FAISS.
            gpu_id: GPU device ID when ``use_gpu=True``.
        """
        self.database_dir = Path(database_dir) if database_dir else None
        self.use_gpu = bool(use_gpu and faiss is not None and faiss.get_num_gpus() > 0)
        self.gpu_id = gpu_id
        
        
        # Database assets (loaded prior to search)
        self.index = None
        self.embeddings = None
        self.metadata = None
        self.masses = None
        self.peptides = None
        self.decoys = None
        
        # Load database if a directory is provided (FAISS index is optional)
        if self.database_dir:
            self.load_database()
    
    
    def load_database(self, database_dir: Optional[Path] = None) -> None:
        """
        Load database files from disk.

        Args:
            database_dir: Path to the database directory (defaults to the path provided at initialization).
        """
        if database_dir:
            self.database_dir = Path(database_dir)
        elif not self.database_dir:
            raise ValueError("database_dir must be provided")
        
        # Load embedding matrix via memmap to avoid OOM on large databases (supports FP16 and FP32)
        embeddings_file = self.database_dir / 'embeddings.npy'
        if not embeddings_file.exists():
            raise FileNotFoundError(f"Embeddings file not found: {embeddings_file}")
        
        # Load metadata first to determine sample count for shape inference
        metadata_file = self.database_dir / 'metadata.pkl'
        if not metadata_file.exists():
            raise FileNotFoundError(f"Metadata file not found: {metadata_file}")
        
        with open(metadata_file, 'rb') as f:
            self.metadata = pickle.load(f)
            num_samples = len(self.metadata['peptides'])
        
        # Read the NumPy header to determine dtype and shape; fall back to file-size inference on failure
        file_size = embeddings_file.stat().st_size
        dtype = None
        shape = None
        
        try:
            with open(embeddings_file, 'rb') as f:
                version = np.lib.format.read_magic(f)
                shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(f)
                print(f"Embeddings shape: {shape}, dtype: {dtype}")
        except Exception as e:
            # Header read failed; infer shape and dtype from file size
            print(f"Warning: Failed to read file header ({e}), inferring from file size")
            # Try FP16 (2 bytes/element) and FP32 (4 bytes/element)
            elements_fp16 = file_size // 2
            elements_fp32 = file_size // 4

            # Check which element width divides evenly by the number of samples
            if elements_fp16 % num_samples == 0:
                embedding_dim = elements_fp16 // num_samples
                dtype = np.float16
                shape = (num_samples, embedding_dim)
                print(f"Inferred shape: {shape}, dtype: float16")
            elif elements_fp32 % num_samples == 0:
                embedding_dim = elements_fp32 // num_samples
                dtype = np.float32
                shape = (num_samples, embedding_dim)
                print(f"Inferred shape: {shape}, dtype: float32")
            else:
                raise ValueError(f"Cannot infer embeddings format. "
                               f"File size: {file_size}, samples: {num_samples}")
        
        # Memory-map directly while preserving original dtype (FP16 or FP32)
        self.embeddings = np.memmap(embeddings_file, dtype=dtype, mode='r', shape=shape)
        print(f"Loaded embeddings: shape={self.embeddings.shape}, dtype={self.embeddings.dtype}")
        
        # Load peptide mass array
        masses_file = self.database_dir / 'masses.npy'
        if not masses_file.exists():
            raise FileNotFoundError(f"Masses file not found: {masses_file}")
        
        self.masses = np.load(masses_file).astype(np.float32)
        
        # Extract metadata arrays for fast indexing
        self.peptides = self.metadata['peptides']
        self.decoys = np.array(self.metadata['decoys'], dtype=bool)
        
        # Load optional FAISS index (without it, only mass-filtered search is available)
        faiss_index_file = self.database_dir / 'faiss_index.bin'
        if faiss_index_file.exists():
            if faiss is None:
                self.index = None
                print(
                    "Warning: faiss is not installed; skipping FAISS index and falling back "
                    "to mass-filtered search (install with `pip install faiss-cpu`)."
                )
            else:
                index = faiss.read_index(str(faiss_index_file))
                # Move index to GPU if requested
                if self.use_gpu:
                    res = faiss.StandardGpuResources()
                    self.index = faiss.index_cpu_to_gpu(res, self.gpu_id, index)
                else:
                    self.index = index
                print(f"FAISS index loaded: {type(self.index).__name__}")
        else:
            self.index = None
            print("Warning: FAISS index not found. Only mass-filtered search will be available.")
    
    def search(
        self,
        spectrum_embeddings: np.ndarray,
        spectrum_metadata: List[Dict],
        top_k: int = 10,
        use_mass_filter: bool = False,
        ppm_tolerance: float = 10.0
    ) -> List[Dict]:
        """
        Search query spectrum embeddings against the peptide database.

        Filters candidates by precursor mass window using O(log N) binary search, then
        performs batched inner-product scoring on candidate subsets to select top-k hits,
        reducing computation by 100-1000x compared with exhaustive search.
        """
        if self.embeddings is None:
            raise ValueError("Database not loaded. Call load_database() first.")

        return self._search_mass_filter_batch(
            spectrum_embeddings, spectrum_metadata, top_k,
            use_mass_filter, ppm_tolerance,
        )


    def _search_mass_filter_batch(
        self,
        spectrum_embeddings: np.ndarray,
        spectrum_metadata: List[Dict],
        top_k: int,
        use_mass_filter: bool,
        ppm_tolerance: float,
    ) -> List[Dict]:
        """
        All-GPU pipeline: mass windows on GPU -> gather -> matmul -> topk.
        Falls back to CPU numpy if GPU unavailable or OOM.
        """
        n_spec = spectrum_embeddings.shape[0]
        if spectrum_embeddings.dtype != np.float32:
            spectrum_embeddings = spectrum_embeddings.astype(np.float32)

        # Compute precursor neutral masses (CPU, tiny)
        neutral_masses = np.zeros(n_spec, dtype=np.float32)
        for i, meta in enumerate(spectrum_metadata):
            pmz = float(meta.get("precursor_mz", 0))
            ch = float(meta.get("charge", 1))
            neutral_masses[i] = ch * pmz - PROTON * ch - H2O

        # Try GPU path
        import torch
        if torch.cuda.is_available():
            try:
                return self._search_gpu_full(
                    spectrum_embeddings, neutral_masses, spectrum_metadata,
                    top_k, use_mass_filter, ppm_tolerance,
                )
            except RuntimeError as e:
                print(f"  GPU OOM ({e}), falling back to CPU")

        return self._search_cpu_full(
            spectrum_embeddings, neutral_masses, spectrum_metadata,
            top_k, use_mass_filter, ppm_tolerance,
        )

    def _search_gpu_full(
        self,
        spec_emb: np.ndarray,
        neutral_masses: np.ndarray,
        metadata: List[Dict],
        top_k: int,
        use_mass_filter: bool,
        ppm_tolerance: float,
        search_batch: int = 4096,
    ) -> List[Dict]:
        """ALL on GPU. Adaptive batch + capped max_cand to avoid OOM."""
        import torch

        n_spec = spec_emb.shape[0]

        # Release cached memory from encoding step
        torch.cuda.empty_cache()

        # Load DB + masses to GPU (float16: ~5.5 GB + 23 MB)
        db_np = np.array(self.embeddings, dtype=np.float16)             if self.embeddings.dtype == np.float16 else self.embeddings.astype(np.float16)
        db_gpu = torch.from_numpy(db_np.copy()).cuda()
        masses_gpu = torch.from_numpy(self.masses.copy()).cuda()

        hits = []

        for b_start in range(0, n_spec, search_batch):
            # Adaptive batch size based on free VRAM
            free_gb = torch.cuda.mem_get_info()[0] / 1024**3
            eff_batch = min(search_batch, max(256, int(free_gb * 200)))
            b_end = min(b_start + eff_batch, n_spec)
            b_size = b_end - b_start

            spec_batch = torch.from_numpy(spec_emb[b_start:b_end]).cuda().half()
            mass_batch = torch.from_numpy(neutral_masses[b_start:b_end]).cuda()

            if use_mass_filter and ppm_tolerance > 0:
                delta = mass_batch * (ppm_tolerance / 1e6)
                lo = torch.searchsorted(masses_gpu, mass_batch - delta)
                hi = torch.searchsorted(masses_gpu, mass_batch + delta)
                widths = hi - lo
                b_max = int(widths.max().item())
                if b_max <= 0:
                    continue

                # Cap intermediate tensor: [b_size, max_cand, 512] * 2 bytes < 8 GB
                max_bytes = 6 * 1024**3  # 6 GB limit
                max_allowed = int(max_bytes / (b_size * 512 * 2))
                if b_max > max_allowed:
                    b_max = max_allowed
                    widths = torch.clamp(widths, max=b_max)
                    hi = lo + widths

                idx_gpu = torch.full((b_size, b_max), -1, dtype=torch.int64, device="cuda")
                for j in range(b_size):
                    nc = widths[j].item()
                    if nc > 0:
                        idx_gpu[j, :nc] = torch.arange(lo[j], hi[j], device="cuda")
            else:
                del db_gpu, masses_gpu
                torch.cuda.empty_cache()
                return self._search_cpu_full(
                    spec_emb, neutral_masses, metadata,
                    top_k, use_mass_filter, ppm_tolerance,
                )

            valid = idx_gpu >= 0
            cand_gpu = db_gpu[idx_gpu.clamp(min=0)]
            scores = (spec_batch.unsqueeze(1) * cand_gpu).sum(dim=-1).float()
            scores[~valid] = float("-inf")

            k = min(top_k, b_max)
            topk_scores, topk_local = torch.topk(scores, k, dim=1)

            idx_cpu = idx_gpu.cpu().numpy()
            for j in range(b_size):
                gi = b_start + j
                meta = metadata[gi]
                nc = int(widths[j].item()) if (use_mass_filter and ppm_tolerance > 0) else b_max
                k_eff = min(top_k, nc)
                for rank in range(k_eff):
                    score = topk_scores[j, rank].item()
                    local = topk_local[j, rank].item()
                    pep_idx = int(idx_cpu[j, local])
                    if pep_idx < 0 or pep_idx >= len(self.peptides):
                        continue
                    hits.append({
                        "rank": rank,
                        "score": score,
                        "predicted_peptide": self.peptides[pep_idx],
                        "spectrum_peptide": meta.get("peptide", ""),
                        "decoy": bool(self.decoys[pep_idx]),
                        "file": meta.get("file", ""),
                        "spectrum_file_index": meta.get("spectrum_file_index", gi),
                    })

            del spec_batch, cand_gpu, scores, idx_gpu

        del db_gpu, masses_gpu
        torch.cuda.empty_cache()
        return hits
    def _search_cpu_full(
        self,
        spec_emb: np.ndarray,
        neutral_masses: np.ndarray,
        metadata: List[Dict],
        top_k: int,
        use_mass_filter: bool,
        ppm_tolerance: float,
    ) -> List[Dict]:
        """CPU fallback with vectorized dot products."""
        n_spec = spec_emb.shape[0]
        db = np.array(self.embeddings, dtype=np.float32, copy=False) \
            if self.embeddings.dtype == np.float32 else self.embeddings.astype(np.float32)

        ppm_delta = ppm_tolerance / 1e6 if use_mass_filter else None
        hits = []

        for i in range(n_spec):
            mass = neutral_masses[i]
            if use_mass_filter and ppm_delta:
                d = mass * ppm_delta
                lo = int(np.searchsorted(self.masses, mass - d, side="left"))
                hi = int(np.searchsorted(self.masses, mass + d, side="right"))
            else:
                lo, hi = 0, len(self.masses)

            if hi <= lo:
                continue
            cand = np.arange(lo, hi, dtype=np.int64)
            scores = np.dot(db[cand], spec_emb[i:i + 1].T).squeeze(1)
            k = min(top_k, len(scores))
            if k <= 0:
                continue
            if k < len(scores):
                tk = np.argpartition(-scores, k - 1)[:k]
                tk = tk[np.argsort(-scores[tk])]
            else:
                tk = np.argsort(scores)[::-1]

            meta = metadata[i]
            for rank, cl in enumerate(tk):
                pep_idx = int(cand[cl])
                hits.append({
                    "rank": rank,
                    "score": float(scores[cl]),
                    "predicted_peptide": self.peptides[pep_idx],
                    "spectrum_peptide": meta.get("peptide", ""),
                    "decoy": bool(self.decoys[pep_idx]),
                    "file": meta.get("file", ""),
                    "spectrum_file_index": meta.get("spectrum_file_index", i),
                })
        return hits

    def apply_fdr(self, hits: List[Dict], fdr_threshold: float) -> List[Dict]:
        """
        Apply Target-Decoy Approach (TDA) FDR control.

        Args:
            hits: List of search result dictionaries.
            fdr_threshold: FDR threshold (e.g., 0.01 for 1% FDR).

        Returns:
            Filtered rank-1 hits sorted by descending score with ``q_value <= fdr_threshold``.
        """
        if not hits or fdr_threshold <= 0:
            return hits
        import pandas as pd
        df = pd.DataFrame(hits)
        if "rank" in df.columns and "spectrum_file_index" in df.columns:
            df_rank1 = df[df["rank"] == 0].copy()
            if len(df_rank1) == 0:
                df_rank1 = df.copy()
        else:
            df_rank1 = df.copy()
        df_rank1 = df_rank1.sort_values("score", ascending=False).reset_index(drop=True)
        is_decoy = df_rank1["decoy"].astype(bool).values
        n = len(df_rank1)
        q_values = np.zeros(n)
        t, d = 0, 0
        for i in range(n):
            if is_decoy[i]: d += 1
            else: t += 1
            q_values[i] = d / max(t, 1)
        for i in range(n - 2, -1, -1):
            q_values[i] = min(q_values[i], q_values[i + 1])
        df_rank1["q_value"] = q_values
        filtered = df_rank1[df_rank1["q_value"] <= fdr_threshold].copy()
        return filtered.to_dict(orient="records")

    def save_results(
        self,
        hits: List[Dict],
        output_path: Path,
        apply_fdr_filter: bool = False,
        fdr_threshold: float = 0.01
    ) -> Path:
        """Save search results, exporting unfiltered hits and optionally FDR-filtered hits."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        original_hits = hits.copy() if hits else []
        original_hits_count = len(original_hits)
        
        # Save unfiltered search results
        unfiltered_path = output_path.parent / f"{output_path.stem}_unfiltered{output_path.suffix}"
        if not original_hits:
            print(f"Warning: No search results found; writing empty file: {unfiltered_path}")
            with open(unfiltered_path, 'w', newline='', encoding='utf-8') as f:
                f.write("# No search results found\n")
        else:
            with open(unfiltered_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=original_hits[0].keys())
                writer.writeheader()
                writer.writerows(original_hits)
            print(f"Saved unfiltered results: {unfiltered_path} ({original_hits_count} hits)")
        
        # Apply FDR filtering and save filtered results if enabled
        if apply_fdr_filter and fdr_threshold > 0:
            filtered_hits = self.apply_fdr(original_hits, fdr_threshold)
            filtered_path = output_path.parent / f"{output_path.stem}_fdr_{fdr_threshold}{output_path.suffix}"
            
            if not filtered_hits:
                print(f"Warning: No search results remained after FDR filtering; writing empty file: {filtered_path}")
                with open(filtered_path, 'w', newline='', encoding='utf-8') as f:
                    f.write("# No search results found after FDR filtering\n")
            else:
                with open(filtered_path, 'w', newline='', encoding='utf-8') as f:
                    writer = csv.DictWriter(f, fieldnames=filtered_hits[0].keys())
                    writer.writeheader()
                    writer.writerows(filtered_hits)
                print(f"Saved FDR-filtered results: {filtered_path} ({len(filtered_hits)} hits)")
            
            print(f"FDR filtering summary: {original_hits_count} raw hits -> {len(filtered_hits) if filtered_hits else 0} filtered hits (FDR threshold={fdr_threshold})")
            return filtered_path
        else:
            # Return unfiltered file path when FDR filtering is disabled
            return unfiltered_path
    
    def get_database_info(self) -> Dict:
        """Return summary statistics for the loaded database."""
        if self.embeddings is None:
            return {}
        
        info = {
            'num_peptides': len(self.peptides) if self.peptides is not None else 0,
            'embedding_dim': self.embeddings.shape[1] if self.embeddings is not None else 0,
            'num_targets': np.sum(~self.decoys) if self.decoys is not None else 0,
            'num_decoys': np.sum(self.decoys) if self.decoys is not None else 0,
            'has_faiss_index': self.index is not None,
            'using_gpu': self.use_gpu if self.index is not None else False,
        }
        return info
