# 📚 Documentation for preprocessing folder `scripts/preprocessing`

## 🎯 Overview

This folder turns the raw CSV data into the encoded and normalized dataset used for VAE training, and back.

---

## 📂 Structure of files

```
scripts/preprocessing/
├── build_dataset.py           # processed dataset from a single CSV or a folder of tables (pipeline stage prepare_processed)
└── decode_dataset.py          # processed (encoded) data back to the original units and labels
```

---

## 📄 Detailed script descriptions

### **`build_dataset.py`**

**Goal** : Build the processed dataset. This is the script the pipeline runs (stage `prepare_processed`); in the pipeline its arguments come from the `input:` and `preprocessing:` sections of the run config.

**Usage** (normally through `python run_pipeline.py --config ...`):
```bash
# one merged CSV
python scripts/preprocessing/build_dataset.py --mode single --input_csv data.csv --patient_id_prefix usubjid ...
# a folder of per-table CSVs
python scripts/preprocessing/build_dataset.py --mode tables --data_dir tables/ --patient_id_prefix usubjid \
    --visit_table visits.csv --visit_column id_visit --visit_value 2 --visit_key_prefix visitnum ...
```
Run it with `--help` for the full list (thresholds, clipping, quantile transformer, outputs).

**Input** : every CSV has row 1 = names, row 2 = types (`cat`, `ord`, `continue`, `heure`), then the patients.
- `single`: one merged CSV, one row per patient.
- `tables`: every `*.csv` of the folder. One visit per patient is kept using the visit table, then the tables are inner-joined on the patient id (patients missing from a table are dropped). Tables with no typed column are skipped.

**Process** : keep typed columns, drop columns above `--max_missing`, clip and quantile-transform continuous columns, drop cat/ord columns above `--max_dominance` and integer-encode the rest, encode `heure` as sin/cos.

**Output** : the processed CSV (row 1 = types), a JSON legend and the fitted quantile transformers.

---

### **`decode_dataset.py`**

**Goal** : Turn an encoded table (integer category codes, quantile-normalized continuous values) back into the original units and labels, using the JSON legend and the quantile transformers written by `build_dataset.py`. The pipeline runs it at the end of the decoding of the synthetic data (`synthetic_data_decoded.csv`).

**Usage** : run it with `--help` for its arguments (input CSV, output CSV, metadata JSON, quantile transformers).
