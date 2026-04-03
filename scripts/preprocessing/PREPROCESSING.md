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
├── test_dataset.py            # Creation of test dataset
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
   test_dataset.py           → Merge selected datasets (TEST)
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

### **4️⃣ `test_dataset.py`**

**Goal** : Create a test dataset with selected datasets

**Usage** :
```bash
PYTHONPATH=. python scripts/preprocessing/test_dataset.py
```

**Datasets** (6 selected) :
- BP_social_vae.csv
- BP_biologique_vae.csv
- BP_autoquestionnaires_vae.csv (filtered columns)
- BP_evalmedicale_vae.csv (filtered columns)
- BP_substances_vae.csv (filtered columns)
- BP_hetero_vae.csv (filtered columns)

**Differences with `prepare_processed.py`** :
- ✅ Manual selection of specific columns
- ✅ Faster for tests
- ✅ Smaller dataset
- ✅ Same processing pipeline

**Process** : Same as `prepare_processed.py`

**Output** : `data/AllSZ_processed_test2.csv`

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
