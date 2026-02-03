"""scripts/test_normalization.py

Intent:
    Ad-hoc debugging utility to inspect numeric feature arrays for NaN/Inf and
    zero-variance columns, and to verify that sklearn normalization does not
    introduce NaNs.

Typical usage:
    python scripts/test_normalization.py <prepared_data_dir>
"""

import numpy as np
import sys
from pathlib import Path
from sklearn.preprocessing import StandardScaler

# Load processed data
data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("_data/29-10-2025-BP-Small/processed")

X_num_train = np.load(data_dir / "X_num_train.npy", allow_pickle=True)

print(f"X_num_train shape: {X_num_train.shape}")
print(f"Has NaN before normalization: {np.any(np.isnan(X_num_train))}")
print(f"Has Inf before normalization: {np.any(np.isinf(X_num_train))}")

# Check for zero-variance columns
stds = np.std(X_num_train, axis=0)
zero_var_cols = np.where(stds == 0)[0]
print(f"\nZero-variance columns: {zero_var_cols}")
if len(zero_var_cols) > 0:
    print(f"  Values in zero-var columns: {X_num_train[0, zero_var_cols]}")

# Check for constant columns
for i in range(X_num_train.shape[1]):
    if len(np.unique(X_num_train[:, i])) == 1:
        print(f"  Column {i} is constant: {X_num_train[0, i]}")

# Try StandardScaler
scaler = StandardScaler()
try:
    X_scaled = scaler.fit_transform(X_num_train)
    print(f"\nAfter StandardScaler:")
    print(f"  Has NaN: {np.any(np.isnan(X_scaled))}")
    print(f"  Has Inf: {np.any(np.isinf(X_scaled))}")
    if np.any(np.isnan(X_scaled)):
        nan_cols = np.where(np.any(np.isnan(X_scaled), axis=0))[0]
        print(f"  NaN in columns: {nan_cols}")
        print(f"  Original std of NaN columns: {stds[nan_cols]}")
except Exception as e:
    print(f"StandardScaler failed: {e}")
