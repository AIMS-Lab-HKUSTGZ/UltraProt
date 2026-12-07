"""CLI script for computing spectral similarity between predicted and ground-truth MGF files."""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))

from pathlib import Path
import argparse
from src.inference.spectrum_simulation.spectrum_similarity import compare_mgf_files


def main():
    parser = argparse.ArgumentParser(
        description='Compute spectral similarity between predicted and ground-truth MGF files'
    )
    parser.add_argument('pred_mgf', type=str, help='Path to the predicted MGF file')
    parser.add_argument('true_mgf', type=str, help='Path to the ground-truth MGF file')
    parser.add_argument('--tolerance', '-t', type=float, default=0.1, help='m/z alignment tolerance in Da')
    
    args = parser.parse_args()
    
    pred_path = Path(args.pred_mgf)
    true_path = Path(args.true_mgf)
    
    if not pred_path.exists():
        print(f"Error: File not found: {pred_path}")
        return
    
    if not true_path.exists():
        print(f"Error: File not found: {true_path}")
        return
    
    # Compute spectral similarity
    compare_mgf_files(
        str(pred_path),
        str(true_path),
        tolerance=args.tolerance,
    )

if __name__ == "__main__":
    main()

