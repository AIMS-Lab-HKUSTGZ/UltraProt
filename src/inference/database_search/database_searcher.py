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
        
        # Load embeddings: use mmap-backed np.load for standard .npy files, with fallback for legacy raw memmaps
        with open(embeddings_file, 'rb') as f:
            magic = f.read(6)
        if magic == b'\x93NUMPY':
            self.embeddings = np.load(embeddings_file, mmap_mode='r')
            print(f"Loaded embeddings (.npy mmap): shape={self.embeddings.shape}, dtype={self.embeddings.dtype}")
        else:
            file_size = embeddings_file.stat().st_size
            meta_dim = self.metadata.get('embedding_dim')
            meta_dtype = self.metadata.get('embedding_dtype')
            if meta_dim and meta_dtype:
                dtype = np.dtype(meta_dtype)
                shape = (num_samples, int(meta_dim))
            else:
                elements_fp32 = file_size // 4
                elements_fp16 = file_size // 2
                if num_samples > 0 and elements_fp32 % num_samples == 0 and (elements_fp32 // num_samples) == 512:
                    dtype = np.float32
                    shape = (num_samples, 512)
                elif num_samples > 0 and elements_fp16 % num_samples == 0:
                    dtype = np.float16
                    shape = (num_samples, elements_fp16 // num_samples)
                elif num_samples > 0 and elements_fp32 % num_samples == 0:
                    dtype = np.float32
                    shape = (num_samples, elements_fp32 // num_samples)
                else:
                    raise ValueError(
                        f"Cannot infer legacy raw embeddings format. "
                        f"File size: {file_size}, samples: {num_samples}"
                    )
                print(f"Warning: Legacy headerless embeddings file; inferred shape={shape}, dtype={dtype}")
            self.embeddings = np.memmap(embeddings_file, dtype=dtype, mode='r', shape=shape)
            print(f"Loaded embeddings (raw memmap): shape={self.embeddings.shape}, dtype={self.embeddings.dtype}")
        
        # Load peptide mass array
        masses_file = self.database_dir / 'masses.npy'
        if not masses_file.exists():
            raise FileNotFoundError(f"Masses file not found: {masses_file}")
        
        self.masses = np.load(masses_file).astype(np.float32)
        self._masses_sorted = bool(len(self.masses) <= 1 or np.all(self.masses[:-1] <= self.masses[1:]))
        if not self._masses_sorted:
            print(
                "Warning: masses.npy is not globally sorted; mass-filtered search will use "
                "exact linear window masking instead of binary search."
            )
        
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
            print("Info: FAISS index not found; using direct NumPy/PyTorch scoring on embeddings.npy.")
    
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

        # Try GPU path (only when masses are sorted or mass filtering is off)
        import torch
        if torch.cuda.is_available() and (not use_mass_filter or getattr(self, "_masses_sorted", True)):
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
        b_start = 0

        while b_start < n_spec:
            # Adaptive batch size based on free VRAM (advance cursor by actual b_end so no spectra are skipped)
            free_gb = torch.cuda.mem_get_info()[0] / 1024**3
            eff_batch = min(search_batch, max(1, int(free_gb * 200)))
            b_end = min(b_start + eff_batch, n_spec)
            b_size = b_end - b_start

            spec_batch = torch.from_numpy(spec_emb[b_start:b_end]).cuda().half()
            mass_batch = torch.from_numpy(neutral_masses[b_start:b_end]).cuda()

            if use_mass_filter and ppm_tolerance > 0:
                delta = mass_batch * (ppm_tolerance / 1e6)
                lo = torch.searchsorted(masses_gpu, mass_batch - delta, right=False)
                hi = torch.searchsorted(masses_gpu, mass_batch + delta, right=True)
                widths = hi - lo
                b_max = int(widths.max().item())
                if b_max <= 0:
                    del spec_batch, mass_batch
                    b_start = b_end
                    continue

                # Chunk along candidate width instead of truncating tail candidates
                max_bytes = 6 * 1024**3  # 6 GB limit
                max_chunk = max(top_k, int(max_bytes / max(1, b_size * 512 * 2)))
                running_scores = torch.full((b_size, top_k), float("-inf"), dtype=torch.float32, device="cuda")
                running_idx = torch.full((b_size, top_k), -1, dtype=torch.int64, device="cuda")

                for c_offset in range(0, b_max, max_chunk):
                    c_len = min(max_chunk, b_max - c_offset)
                    offsets = torch.arange(c_offset, c_offset + c_len, device="cuda", dtype=torch.int64).unsqueeze(0)
                    valid = offsets < widths.unsqueeze(1)
                    cand_idx = (lo.unsqueeze(1) + offsets).clamp(min=0, max=len(self.peptides) - 1)
                    cand_gpu = db_gpu[cand_idx]
                    chunk_scores = (spec_batch.unsqueeze(1) * cand_gpu).sum(dim=-1).float()
                    chunk_scores[~valid] = float("-inf")
                    cand_idx = torch.where(valid, cand_idx, torch.full_like(cand_idx, -1))

                    merged_scores = torch.cat([running_scores, chunk_scores], dim=1)
                    merged_idx = torch.cat([running_idx, cand_idx], dim=1)
                    k_keep = min(top_k, merged_scores.shape[1])
                    top_s, top_pos = torch.topk(merged_scores, k_keep, dim=1)
                    running_scores[:, :k_keep] = top_s
                    running_idx[:, :k_keep] = torch.gather(merged_idx, 1, top_pos)
                    del cand_gpu, chunk_scores, merged_scores, merged_idx
            else:
                del db_gpu, masses_gpu, spec_batch, mass_batch
                torch.cuda.empty_cache()
                return self._search_cpu_full(
                    spec_emb, neutral_masses, metadata,
                    top_k, use_mass_filter, ppm_tolerance,
                )

            topk_scores_cpu = running_scores.cpu().numpy()
            idx_cpu = running_idx.cpu().numpy()
            for j in range(b_size):
                gi = b_start + j
                meta = metadata[gi]
                nc = int(widths[j].item())
                k_eff = min(top_k, nc)
                # Deterministic tie-breaking: descending score, decoy-first on exact tie, then peptide
                cand_rows = []
                for pos in range(k_eff):
                    pep_idx = int(idx_cpu[j, pos])
                    score = float(topk_scores_cpu[j, pos])
                    if pep_idx < 0 or pep_idx >= len(self.peptides) or not np.isfinite(score):
                        continue
                    cand_rows.append((pep_idx, score))
                cand_rows.sort(key=lambda item: (-item[1], -int(self.decoys[item[0]]), self.peptides[item[0]]))
                for rank, (pep_idx, score) in enumerate(cand_rows):
                    hits.append({
                        "rank": rank,
                        "score": score,
                        "predicted_peptide": self.peptides[pep_idx],
                        "spectrum_peptide": meta.get("peptide", ""),
                        "decoy": bool(self.decoys[pep_idx]),
                        "file": meta.get("file", ""),
                        "spectrum_file_index": meta.get("spectrum_file_index", gi),
                    })

            del spec_batch, mass_batch, running_scores, running_idx
            b_start = b_end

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
                if getattr(self, "_masses_sorted", True):
                    lo = int(np.searchsorted(self.masses, mass - d, side="left"))
                    hi = int(np.searchsorted(self.masses, mass + d, side="right"))
                    cand = np.arange(lo, hi, dtype=np.int64)
                else:
                    cand = np.flatnonzero(np.abs(self.masses - mass) <= d).astype(np.int64)
            else:
                cand = np.arange(0, len(self.masses), dtype=np.int64)

            if len(cand) == 0:
                continue
            scores = np.dot(db[cand], spec_emb[i:i + 1].T).squeeze(1)
            k = min(top_k, len(scores))
            if k <= 0:
                continue
            # Deterministic ordering: descending score, decoy-first on exact ties, then peptide
            order = sorted(
                range(len(scores)),
                key=lambda cl: (-float(scores[cl]), -int(self.decoys[int(cand[cl])]), self.peptides[int(cand[cl])]),
            )[:k]

            meta = metadata[i]
            for rank, cl in enumerate(order):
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

    def compute_tdc_table(self, hits: List[Dict]) -> List[Dict]:
        """Compute equal-score-block TDC q-values (min(1, (D+1)/T)) on top-1 PSMs per spectrum."""
        if not hits:
            return []
        from src.inference.ultraprot_plus.rescoring import compute_tdc_qvalues, select_top_psm_per_spectrum

        df = pd.DataFrame(hits)
        if {"file", "spectrum_file_index"}.issubset(df.columns):
            df = df.copy()
            df["_spectrum_key"] = df["file"].astype(str) + "::" + df["spectrum_file_index"].astype(str)
            spec_col = "_spectrum_key"
        elif "spectrum_file_index" in df.columns:
            spec_col = "spectrum_file_index"
        else:
            df = df.copy()
            df["_spectrum_key"] = np.arange(len(df))
            spec_col = "_spectrum_key"

        winners = select_top_psm_per_spectrum(df, score_col="score", spectrum_col=spec_col, decoy_col="decoy")
        if "_spectrum_key" in winners.columns:
            winners = winners.drop(columns=["_spectrum_key"])
        if winners.empty:
            return []

        winners["q_value"] = compute_tdc_qvalues(
            winners["score"].to_numpy(dtype=np.float64),
            winners["decoy"].astype(bool).to_numpy(),
        )
        winners = winners.sort_values(
            by=["score", "decoy", "predicted_peptide"],
            ascending=[False, False, True],
            kind="mergesort",
        ).reset_index(drop=True)
        return winners.to_dict(orient="records")

    def apply_fdr(self, hits: List[Dict], fdr_threshold: float, *, include_decoys: bool = False) -> List[Dict]:
        """
        Apply Target-Decoy Competition (TDC) FDR control using ``min(1, (D + 1) / T)``
        over complete equal-score blocks (Methods / Supplementary Note 3).

        Returns target-only rank-1 hits with ``q_value <= fdr_threshold`` unless
        ``include_decoys=True``.
        """
        if not hits or fdr_threshold <= 0:
            return hits
        tdc_rows = self.compute_tdc_table(hits)
        if not tdc_rows:
            return []
        if include_decoys:
            return [r for r in tdc_rows if float(r["q_value"]) <= fdr_threshold]
        return [r for r in tdc_rows if (not bool(r["decoy"])) and float(r["q_value"]) <= fdr_threshold]

    def save_results(
        self,
        hits: List[Dict],
        output_path: Path,
        apply_fdr_filter: bool = False,
        fdr_threshold: float = 0.01
    ) -> Path:
        """Save unfiltered hits, full rank-1 TDC audit table (with decoys), and target-only FDR-filtered hits."""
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
        
        # Apply TDC FDR filtering and save both full rank-1 audit table (targets + decoys) and target-only table
        if apply_fdr_filter and fdr_threshold > 0:
            tdc_all = self.compute_tdc_table(original_hits)
            tdc_audit_path = output_path.parent / f"{output_path.stem}_tdc_all{output_path.suffix}"
            if tdc_all:
                with open(tdc_audit_path, 'w', newline='', encoding='utf-8') as f:
                    writer = csv.DictWriter(f, fieldnames=tdc_all[0].keys())
                    writer.writeheader()
                    writer.writerows(tdc_all)
                print(f"Saved rank-1 TDC audit table (targets + decoys): {tdc_audit_path} ({len(tdc_all)} PSMs)")

            filtered_hits = [r for r in tdc_all if (not bool(r["decoy"])) and float(r["q_value"]) <= fdr_threshold]
            filtered_path = output_path.parent / f"{output_path.stem}_fdr_{fdr_threshold}{output_path.suffix}"
            
            if not filtered_hits:
                print(f"Warning: No target hits passed TDC q <= {fdr_threshold}; writing empty file: {filtered_path}")
                with open(filtered_path, 'w', newline='', encoding='utf-8') as f:
                    f.write(f"# No target hits passed TDC q <= {fdr_threshold}\n")
            else:
                with open(filtered_path, 'w', newline='', encoding='utf-8') as f:
                    writer = csv.DictWriter(f, fieldnames=filtered_hits[0].keys())
                    writer.writeheader()
                    writer.writerows(filtered_hits)
                print(f"Saved target-only FDR-filtered results: {filtered_path} ({len(filtered_hits)} target hits)")
            
            print(f"TDC FDR summary: {original_hits_count} raw hits -> {len(tdc_all)} rank-1 PSMs -> {len(filtered_hits)} target hits (q <= {fdr_threshold})")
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
