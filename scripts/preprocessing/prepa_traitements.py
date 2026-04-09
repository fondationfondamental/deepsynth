"""
scripts/preprocessing/prepa_traitements.py

Intent:
    For the treatment dataset (with treatments encoded as lists), prepare it for training.
"""

import pandas as pd
import ast
import re
import unicodedata
import itertools


df = pd.read_csv("data/BP_traitements.csv", low_memory=False)
print("Shape initiale :", df.shape)


def parse_list(x):
    if pd.isna(x) or x == "":
        return None
    if isinstance(x, str) and x.startswith("[") and x.endswith("]"):
        try:
            parsed = ast.literal_eval(x)
            return parsed if parsed else None
        except:
            return None
    return None


df["concat_med_psy_cmtrt"] = df["concat_med_psy_cmtrt"].apply(parse_list)


# normalize treatments' names
def normalize_treatment(name):
    """
    Normalize treatment names, removing special characters,
    and extracting the base treatment name.

    Args:
        name: str, treatment name to normalize

    Returns:
        str, normalized treatment name
    """
    if not isinstance(name, str):
        return None

    name = name.lower()
    name = unicodedata.normalize("NFKD", name)
    name = "".join(c for c in name if not unicodedata.combining(c))
    name = name.split(",")[0]
    name = re.sub(r"\b\d+\s*mg\b", "", name)
    name = re.sub(
        r"\b(comprime|gelule|capsule|solution|sirop|lp|xr|oro dispersible|orodispersible|pellicule|sécable|prolongee|gastro resistant)\b",
        "",
        name,
    )
    name = name.strip().split()[0]
    name = re.sub(r"[^\w]", "_", name)

    return name.strip("_")


def normalize_list(lst):
    if lst is None:
        return None
    normalized = [normalize_treatment(x) for x in lst]
    normalized = [x for x in normalized if x]
    return normalized if normalized else None


df["concat_med_psy_cmtrt"] = df["concat_med_psy_cmtrt"].apply(normalize_list)

# construction unique list
treatment_set = set()
for sublist in df["concat_med_psy_cmtrt"]:
    if sublist is not None:
        treatment_set.update(sublist)

treatment_list = sorted(list(treatment_set))

treatment_cols = [f"traitement_{t}" for t in treatment_list]


# encode
def encode_row(row):
    """
    Encode a row of categorical variables into numerical format.

    Args:
        row: pd.Series or dictionary containing categorical values

    Returns:
        List of encoded numerical values (1 if treatment present, 0 otherwise)
    """
    if row is None:
        return [None] * len(treatment_list)
    return [1 if t in row else 0 for t in treatment_list]


treatment_matrix = df["concat_med_psy_cmtrt"].apply(encode_row)

treatment_df = pd.DataFrame(treatment_matrix.tolist(), columns=treatment_cols)

# fusion
df = pd.concat([df.drop(columns=["concat_med_psy_cmtrt"]), treatment_df], axis=1)

# analyses
treatment_cols = treatment_df.columns.tolist()

# perfect inclusion
inclusion_pairs = []

for col1, col2 in itertools.combinations(treatment_cols, 2):
    mask = df[[col1, col2]].dropna()
    if len(mask) == 0:
        continue
    if ((mask[col1] == 1) & (mask[col2] == 0)).sum() == 0:
        if mask[col1].sum() != mask[col2].sum():
            inclusion_pairs.append((col1, col2))

print("\nNumber of perfect inclusion relations :", len(inclusion_pairs))

# frequency ≥ 5
treatment_counts = df[treatment_cols].sum()
frequent_treatments = treatment_counts[treatment_counts >= 5].index.tolist()

unique_treatments = df[frequent_treatments].T.drop_duplicates().T

print("\nTotal number of unique treatments :", len(unique_treatments.columns))

# final cleanup
df = pd.concat([df.drop(columns=treatment_cols), unique_treatments], axis=1)

df.to_csv("data/Data_new/BP_traitements_new.csv", index=False, na_rep="")

print("Final shape :", df.shape)
