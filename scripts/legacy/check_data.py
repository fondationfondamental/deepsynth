"""scripts/check_data.py

Intent:
    Quick sanity checks for a prepared TabDDPM dataset directory.

What it checks:
    - Presence of `info.json` and expected `.npy` files.
    - Shapes/dtypes.
    - NaN/Inf counts in numeric arrays.

Typical usage:
    python scripts/check_data.py data/my_dataset
    python scripts/check_data.py data/real_dataset exp/my_synth_run
"""

import numpy as np
import json
from pathlib import Path
import sys

def check_data(data_dir: str) -> None:
    """Print basic integrity statistics for a prepared dataset folder.

    Args:
        data_dir: Path to a folder containing `info.json` and `*_train/val/test.npy`.

    Returns:
        None.
    """
    data_path = Path(data_dir)
    
    print(f"Checking data in: {data_path}")
    print("=" * 60)
    
    # Check info.json
    info_path = data_path / "info.json"
    if info_path.exists():
        info = json.loads(info_path.read_text())
        print(f"info.json: {info}")
    else:
        print("ERROR: info.json not found!")
        return
    
    print("\n" + "=" * 60)
    
    for split in ['train', 'val', 'test']:
        print(f"\n{split.upper()} split:")
        print("-" * 40)
        
        # Check y
        # Target array (classification labels or regression values).
        y_path = data_path / f"y_{split}.npy"
        if y_path.exists():
            y = np.load(y_path, allow_pickle=True)
            print(f"  y_{split}.npy: shape={y.shape}, dtype={y.dtype}")
            print(f"    min={np.min(y)}, max={np.max(y)}, mean={np.mean(y)}")
            print(f"    has NaN: {np.any(np.isnan(y))}")
            print(f"    has Inf: {np.any(np.isinf(y))}")
            print(f"    unique values: {len(np.unique(y))}")
        else:
            print(f"  y_{split}.npy: NOT FOUND")
        
        # Check X_num
        # Numeric feature matrix; NaNs/Infs here often break training/eval.
        xnum_path = data_path / f"X_num_{split}.npy"
        if xnum_path.exists():
            xnum = np.load(xnum_path, allow_pickle=True)
            print(f"  X_num_{split}.npy: shape={xnum.shape}, dtype={xnum.dtype}")
            print(f"    min={np.nanmin(xnum)}, max={np.nanmax(xnum)}, mean={np.nanmean(xnum)}")
            print(f"    has NaN: {np.any(np.isnan(xnum))} (count: {np.sum(np.isnan(xnum))})")
            print(f"    has Inf: {np.any(np.isinf(xnum))} (count: {np.sum(np.isinf(xnum))})")
            if np.any(np.isnan(xnum)):
                nan_cols = np.where(np.any(np.isnan(xnum), axis=0))[0]
                print(f"    NaN in columns: {nan_cols[:10]}... (showing first 10)")
            if np.any(np.isinf(xnum)):
                inf_cols = np.where(np.any(np.isinf(xnum), axis=0))[0]
                print(f"    Inf in columns: {inf_cols[:10]}... (showing first 10)")
        else:
            print(f"  X_num_{split}.npy: NOT FOUND")
        
        # Check X_cat
        xcat_path = data_path / f"X_cat_{split}.npy"
        if xcat_path.exists():
            xcat = np.load(xcat_path, allow_pickle=True)
            print(f"  X_cat_{split}.npy: shape={xcat.shape}, dtype={xcat.dtype}")
            print(f"    sample values: {xcat[0, :5] if len(xcat) > 0 else 'empty'}")
            # Check for problematic values
            flat = xcat.flatten()
            print("    unique values (first 10): " + str(np.unique(flat)[:10]))
        else:
            print("  X_cat_{split}.npy: NOT FOUND")

def compare_real_vs_synth(real_dir: str, synth_dir: str) -> None:
    """Compare basic real-vs-synthetic distribution stats for quick debugging.

    Args:
        real_dir: Path to the real dataset folder.
        synth_dir: Path to the synthetic dataset folder.

    Returns:
        None.
    """
    print("\n" + "=" * 60)
    print("COMPARISON: Real vs Synthetic")
    print("=" * 60)
    
    real_path = Path(real_dir)
    synth_path = Path(synth_dir)
    
    # Compare y
    real_y_test = np.load(real_path / "y_test.npy", allow_pickle=True)
    synth_y_train = np.load(synth_path / "y_train.npy", allow_pickle=True)
    
    print("\nTarget (y) comparison:")
    print(f"  Real test:  min={np.min(real_y_test):.4f}, max={np.max(real_y_test):.4f}, mean={np.mean(real_y_test):.4f}")
    print(f"  Synth train: min={np.min(synth_y_train):.4f}, max={np.max(synth_y_train):.4f}, mean={np.mean(synth_y_train):.4f}")
    
    if np.std(real_y_test) == 0 and np.std(synth_y_train) > 0:
        print("  WARNING: Real y is constant but synthetic y varies! This will cause R² to explode.")
    
    # Compare X_num shapes
    real_xnum = np.load(real_path / "X_num_test.npy", allow_pickle=True)
    synth_xnum = np.load(synth_path / "X_num_train.npy", allow_pickle=True)
    
    print("\nNumeric features (X_num) comparison:")
    print(f"  Real test shape: {real_xnum.shape}")
    print(f"  Synth train shape: {synth_xnum.shape}")
    
    if real_xnum.shape[1] != synth_xnum.shape[1]:
        print("  ERROR: Column count mismatch!")
    else:
        print("\n  Per-column stats (first 5 columns):")
        print("  Col      Real Mean      Synth Mean      Real Std      Synth Std")
        for i in range(min(5, real_xnum.shape[1])):
            r_mean = np.nanmean(real_xnum[:, i])
            s_mean = np.nanmean(synth_xnum[:, i])
            r_std = np.nanstd(real_xnum[:, i])
            s_std = np.nanstd(synth_xnum[:, i])
            print(f"  {i:<5} {r_mean:<12.4f} {s_mean:<12.4f} {r_std:<12.4f} {s_std:<12.4f}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python scripts/check_data.py <data_dir> [synth_dir]")
        print("Example: python scripts/check_data.py _data/29-10-2025-BP-Small/processed exp/ff_bp_small-29-10-2025")
        sys.exit(1)
    
    check_data(sys.argv[1])
    
    if len(sys.argv) > 2:
        check_data(sys.argv[2])
        compare_real_vs_synth(sys.argv[1], sys.argv[2])
