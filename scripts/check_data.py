import numpy as np
import json
from pathlib import Path
import sys

def check_data(data_dir):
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
            print(f"    unique values (first 10): {np.unique(flat)[:10]}")
        else:
            print(f"  X_cat_{split}.npy: NOT FOUND")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python scripts/check_data.py <data_dir>")
        sys.exit(1)
    
    check_data(sys.argv[1])
