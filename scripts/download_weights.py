#!/usr/bin/env python3
"""Download and SHA-256 verify official slim pi-UltraProt weights from Hugging Face Hub."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

EXPECTED_SHA256 = {
    "ultraprot_pretrain.pt": "5256ca459e2ea9b45bc82faddfa73eb7374c1e63452dd1522f11329e0c2a846e",
    "ultraprot_intensity.pt": "9703fa2638342e47b957341d87dfea2c947815d778fd2014ab38034826ec2a3d",
    "ultraprot_rt.pt": "4183d78f9a20b14881491c9ffb785961201c1c58e4f4b2f1a4e118f7a4f86c86",
    "ultraprot_ccs.pt": "cbc7312ef17788732f47a3b26372623b0d7fa90726f7675a848b64ff27daf3f8",
}

OPTIONAL_RECEIPTS = [
    "checksums.sha256",
    "manifest.json",
    "ultraprot_pretrain.json",
    "ultraprot_intensity.json",
    "ultraprot_rt.json",
    "ultraprot_ccs.json",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-id",
        default="PanLiu/UltraProt",
        help="Hugging Face Hub model repository ID (default: PanLiu/UltraProt)",
    )
    parser.add_argument(
        "--revision",
        default="main",
        help="Branch, tag, or commit revision on Hugging Face Hub",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("weights"),
        help="Local destination directory (default: weights/)",
    )
    parser.add_argument(
        "--files",
        nargs="+",
        choices=list(EXPECTED_SHA256.keys()),
        default=list(EXPECTED_SHA256.keys()),
        help="Subset of weight files to download (default: all four)",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip SHA-256 verification after download",
    )
    args = parser.parse_args()

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("Error: huggingface-hub is required. Run: pip install huggingface-hub", file=sys.stderr)
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for fname in args.files:
        target = args.output_dir / fname
        if target.exists() and not args.skip_verify:
            digest = sha256_file(target)
            if digest == EXPECTED_SHA256[fname]:
                print(f"[OK] {fname} already present and verified ({digest[:12]}...)")
                continue
        print(f"[DL] Downloading {fname} from {args.repo_id}@{args.revision} ...")
        hf_hub_download(
            repo_id=args.repo_id,
            filename=fname,
            revision=args.revision,
            local_dir=str(args.output_dir),
        )
        if not args.skip_verify:
            digest = sha256_file(target)
            expected = EXPECTED_SHA256[fname]
            if digest != expected:
                print(
                    f"[FAIL] SHA-256 mismatch for {fname}: got {digest}, expected {expected}",
                    file=sys.stderr,
                )
                return 2
            print(f"[OK] Verified {fname} ({target.stat().st_size / 1e6:.1f} MB, sha256={digest[:12]}...)")

    for meta_name in OPTIONAL_RECEIPTS:
        try:
            hf_hub_download(
                repo_id=args.repo_id,
                filename=meta_name,
                revision=args.revision,
                local_dir=str(args.output_dir),
            )
        except Exception:
            pass

    print(f"All requested checkpoints are ready in {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
