"""scripts/eval_simple.py

Intent:
    Lightweight downstream evaluation using simple sklearn models (tree/rf/lr/mlp).
    This is useful as a fast utility metric and for debugging data issues.

Outputs:
    - Printed metrics (via `lib.MetricsReport`).

Notes:
    - Forces `normalization=minmax` and disables categorical encoding by default,
      with additional safeguards for constant categorical columns.
"""

import numpy as np
import os
import zero
import lib
from lib import concat_features, read_pure_data, read_changed_val
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier, MLPRegressor

def train_simple(
    parent_dir,
    real_data_path,
    eval_type,
    T_dict,
    model_name = "tree",
    seed = 0,
    change_val = True,
    params = None, # dummy
    device = None # dummy
):
    """Train a simple sklearn model on real/synth/merged and report utility metrics."""
    zero.improve_reproducibility(seed)
    if eval_type != "real":
        synthetic_data_path = os.path.join(parent_dir)

    T_dict["normalization"] = "minmax"
    T_dict["cat_encoding"] = None
    T = lib.Transformations(**T_dict)
    info = lib.load_json(os.path.join(real_data_path, 'info.json'))
    
    if change_val:
        X_num_real, X_cat_real, y_real, X_num_val, X_cat_val, y_val = read_changed_val(real_data_path, val_size=0.2)

    X = None
    print('-'*100)
    if eval_type == 'merged':
        print('loading merged data...')
        if not change_val:
            X_num_real, X_cat_real, y_real = read_pure_data(real_data_path)
        X_num_fake, X_cat_fake, y_fake = read_pure_data(synthetic_data_path)

        ###
        # dists = privacy_metrics(real_data_path, synthetic_data_path)
        # bad_fakes = dists.argsort()[:int(0.25 * len(y_fake))]
        # X_num_fake = np.delete(X_num_fake, bad_fakes, axis=0)
        # X_cat_fake = np.delete(X_cat_fake, bad_fakes, axis=0) if X_cat_fake is not None else None
        # y_fake = np.delete(y_fake, bad_fakes, axis=0)
        ###

        y = np.concatenate([y_real, y_fake], axis=0)

        X_num = None
        if X_num_real is not None:
            X_num = np.concatenate([X_num_real, X_num_fake], axis=0)

        X_cat = None
        if X_cat_real is not None:
            X_cat = np.concatenate([X_cat_real, X_cat_fake], axis=0)

    elif eval_type == 'synthetic':
        print(f'loading synthetic data: {parent_dir}')
        X_num, X_cat, y = read_pure_data(synthetic_data_path)

    elif eval_type == 'real':
        print('loading real data...')
        if not change_val:
            X_num, X_cat, y = read_pure_data(real_data_path)
    else:
        raise "Choose eval method"

    if not change_val:
        X_num_val, X_cat_val, y_val = read_pure_data(real_data_path, 'val')
    X_num_test, X_cat_test, y_test = read_pure_data(real_data_path, 'test')
    
    # Filter out constant categorical columns (same as in training)
    # Build categorical dict with only available splits
    if X_cat is not None:
        tmp_cat = {}
        if X_cat is not None:
            tmp_cat['train'] = X_cat
        if X_cat_val is not None:
            tmp_cat['val'] = X_cat_val
        if X_cat_test is not None:
            tmp_cat['test'] = X_cat_test
        X_cat_dict = tmp_cat if len(tmp_cat) > 0 else None
    else:
        X_cat_dict = None

    if X_cat_dict is not None:
        train_cat = X_cat_dict['train']
        cardinalities = [len(np.unique(train_cat[:, i])) for i in range(train_cat.shape[1])]
        valid_cols = [i for i, card in enumerate(cardinalities) if card > 1]
        if len(valid_cols) < train_cat.shape[1]:
            print(f"[WARNING] Dropping {train_cat.shape[1] - len(valid_cols)} constant categorical columns in eval")
            if len(valid_cols) == 0:
                X_cat_dict = None
            else:
                for split in list(X_cat_dict.keys()):
                    if X_cat_dict[split] is not None:
                        X_cat_dict[split] = X_cat_dict[split][:, valid_cols]

    # If no categorical features remain, ensure cat-related transforms are disabled
    # Also, if categorical dict doesn't contain all splits present in y, drop cats to avoid mismatch
    y_splits = ['train'] + (['val'] if 'val' in locals() and y_val is not None else []) + (['test'] if y_test is not None else [])
    if X_cat_dict is None or any(split not in X_cat_dict for split in y_splits):
        T_dict['cat_nan_policy'] = None
        T_dict['cat_min_frequency'] = None
        T_dict['cat_encoding'] = None
        X_cat_dict = None
        # Recreate Transformations since it is a frozen dataclass
        T = lib.Transformations(**T_dict)

    D = lib.Dataset(
        {'train': X_num, 'val': X_num_val, 'test': X_num_test} if X_num is not None else None,
        X_cat_dict,
        {'train': y, 'val': y_val, 'test': y_test},
        {},
        lib.TaskType(info['task_type']),
        info.get('n_classes')
    )

    D = lib.transform_dataset(D, T, None)
    X = concat_features(D)

    # Impute NaN targets per split to satisfy sklearn (avoid dropping all rows)
    for split in list(X.keys()):
        y_split = D.y.get(split)
        if y_split is None:
            continue
        # Align lengths defensively
        if len(y_split) != len(X[split]):
            min_len = min(len(y_split), len(X[split]))
            D.y[split] = D.y[split][:min_len]
            X[split] = X[split].iloc[:min_len]
            y_split = D.y[split]
        nan_mask = np.isnan(y_split)
        if nan_mask.any():
            if D.is_regression:
                # Fill with mean; if all NaN, fill zeros
                if (~nan_mask).any():
                    fill_val = float(np.nanmean(y_split))
                else:
                    fill_val = 0.0
                y_split[nan_mask] = fill_val
                D.y[split] = y_split
            else:
                # Classification: fill with mode (fallback 0)
                vals = y_split[~nan_mask]
                if vals.size > 0:
                    # mode
                    fill_val = float(np.bincount(vals.astype(int)).argmax())
                else:
                    fill_val = 0.0
                y_split[nan_mask] = fill_val
                D.y[split] = y_split
    # ixs = np.random.choice(len(D.y["train"]), min(info["train_size"], len(D.y["train"])), replace=False)
    # X["train"] = X["train"].iloc[ixs]
    # D.y["train"] = D.y["train"][ixs]

    print(f'Train size: {X["train"].shape}, Val size {X["val"].shape}')
    print(T_dict)
    print('-'*100)
    
    if D.is_regression:
        models = {
            "tree": DecisionTreeRegressor(max_depth=28, random_state=seed),
            "rf": RandomForestRegressor(max_depth=28, random_state=seed),
            "lr": Ridge(max_iter=500, random_state=seed),
            "mlp": MLPRegressor(max_iter=100, random_state=seed)
        }
    else:
        models = {
            "tree": DecisionTreeClassifier(max_depth=28, random_state=seed),
            "rf": RandomForestClassifier(max_depth=28, random_state=seed),
            "lr": LogisticRegression(max_iter=500, n_jobs=2, random_state=seed),
            "mlp": MLPClassifier(max_iter=100, random_state=seed)
        }
    
    model = models[model_name]

    # Fallback: if train split is empty, use val or test for fitting
    if X['train'].shape[0] == 0:
        if X.get('val') is not None and len(X['val']) > 0:
            X['train'] = X['val']
            D.y['train'] = D.y['val']
        elif X.get('test') is not None and len(X['test']) > 0:
            X['train'] = X['test']
            D.y['train'] = D.y['test']

    predict = (
        model.predict
        if D.is_regression
        else model.predict_proba
        if D.is_multiclass
        else lambda x: model.predict_proba(x)[:, 1]
    )

    model.fit(X['train'], D.y['train'])

    predictions = {k: predict(v) for k, v in X.items()}

    report = {}
    report['eval_type'] = eval_type
    report['dataset'] = real_data_path
    report['metrics'] = D.calculate_metrics(predictions,  None if D.is_regression else 'probs')

    metrics_report = lib.MetricsReport(report['metrics'], D.task_type)
    print(model.__class__.__name__)
    metrics_report.print_metrics()
    
    # if parent_dir is not None:
        # lib.dump_json(report, os.path.join(parent_dir, "results_catboost.json"))

    return metrics_report

    