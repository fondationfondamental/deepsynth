# 📚 Documentation for preprocessing folder `scripts/preprocessing`

## 🎯 Overview

This folder contains all preprocessing scripts for the synthetic data generation project. The scripts transform raw CSV data into encoded and normalized datasets ready for VAE training.

---

## 📂 Structure of files

```
scripts/preprocessing/
├── prepa_traitements.py       # Preparation of treatments dataset
├── prepa_dataset.py           # Preparation of individual datasets
├── prepare_processed.py       # Creation of complete dataset
├── build_dataset.py           # CURRENT: processed dataset from a single CSV or a folder of tables
└── test_normalization.py      # Normalization tests
```

---

## 🔄 Preprocessing pipeline

### **Execution order**

```
1. prepa_traitements.py      → Treat specifically medical treatments
2. prepa_dataset.py          → Prepare each raw dataset individually
3. prepare_processed.py      → Merge all datasets
   OR
   build_dataset.py          → CURRENT script used by the pipeline (single CSV or folder of tables)
```

---

## 📄 Detailed script descriptions

### **1️⃣ `prepa_traitements.py`**

**Goal** : Process the medical treatments dataset (list format)

**Usage** :
```bash
python scripts/preprocessing/prepa_traitements.py
```

**Process** :
1. **Parsing** : Convert lists of treatments `['med1', 'med2']` to columns
2. **Normalization** :
   - Lowercase
   - Remove accents
   - Remove dosages (mg, comprimé, etc.)
   - Extract main name
3. **Binary encoding** :
   - 1 column per treatment unique
   - Value 1 if present, 0 otherwise
4. **Filtering** :
   - Remove perfect inclusion relations
   - Keep treatments with frequency ≥ 5
5. **Export** : `BP_traitements_new.csv`

**Example** :
```
Input:  concat_med_psy_cmtrt = "['Lithium 400mg', 'Quetiapine LP']"
Output: traitement_lithium = 1, traitement_quetiapine = 1
```

---

### **2️⃣ `prepa_dataset.py`**

**Goal** : Transform a raw dataset into an encoded dataset with metadata

**Usage** :
```python
# Configure paths
INPUT_CSV = "data/Data_new/BP_biologique_new.csv"
OUTPUT_CSV = "data/Training_VAE/BP_biologique_vae.csv"
OUTPUT_META = "data/Training_VAE/BP_biologique_metadata.json"

# Execute
python scripts/preprocessing/prepa_dataset.py
```

**Process** :
1. **Reading** : Load the raw CSV with metadata (line 1 = columns, line 2 = types)
2. **Identification types** :
   - `continue` : Continuous variables (numerical)
   - `ord` : Ordinal variables (order important)
   - `cat` : Categorical variables (no order)
   - `heure` : Temporal variables (HH:MM)
3. **Encoding** :
   - **Continuous** : Cleaning (`<5` → `3`, `>100` → `102`) + numerical conversion
   - **Ordinal** : Convert to integers (0, 1, 2, ...)
   - **Categorical** : Ordinal encoding with mapping
   - **Temporal** : Convert format HH:MM
4. **Export** :
   - CSV with metadata in line 1
   - JSON with cardinalities and mappings

**Outputs** :
- `BP_biologique_vae.csv` : Encoded dataset
- `BP_biologique_metadata.json` : Structured metadata

---

### **3️⃣ `prepare_processed.py`** 

**Goal** : Create the complete dataset for VAE training (all datasets)

**Usage** :
```bash
PYTHONPATH=. python scripts/preprocessing/prepare_processed.py
```

**Datasets** (14 in total) :
- BP_patient_vae.csv
- BP_antecedents_vae.csv
- BP_traitements_vae.csv
- BP_constantes_vae.csv
- BP_hetero_vae.csv
- BP_neuro_vae.csv
- BP_perinatalite_vae.csv
- BP_social_vae.csv
- BP_evalmedicale_vae.csv
- BP_soins_suivi_vae.csv
- BP_substances_vae.csv
- BP_suicide_vae.csv
- BP_autoquestionnaires_vae.csv
- BP_biologique_vae.csv

**Process** :
1. **Loading** : Read all datasets with metadata
2. **Merging** : Merge on `usubjid` + `visitnum` (if available)
3. **V0 filtering** : Keep only first visit per patient
4. **Duplicate removal** : Remove duplicate columns
5. **Continuous processing** :
   - Clipping outliers (percentiles 2-98)
   - Normalisation Z-score (mean=0, std=1)
6. **Temporal encoding** : HH:MM → sin/cos (cyclical 24h)
7. **Dominance filtering** : Remove categories >90%
8. **Categorical/ordinal encoding** : Convert to integers
9. **Export** : `data/AllSZ_processed.csv`

**Output** :
```
data/AllSZ_processed.csv
├── Line 1: Metadata (column types)
├── Line 2-4933: Encoded patient data
└── ~827 columns (after dominance filtering)
```

---

### **4️⃣ `build_dataset.py`** (current)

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

### **5️⃣ `test_normalization.py`**

**Goal** : Test different normalization methods

**Usage** :
```bash
python scripts/preprocessing/test_normalization.py
```

**Tests** :
- StandardScaler (Z-score)
- MinMaxScaler (0-1)
- RobustScaler (médiane/IQR)


**Dernière mise à jour** : 2 avril 2026  
