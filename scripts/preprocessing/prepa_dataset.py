"""
scripts/preprocessing/prepa_dataset.py

Intent:
    From a raw dataset (with ordinal data encoded as integers), prepare it for training and create a .csv
    containing the encoded data and a .json metadata file.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import OrdinalEncoder
import json

# name of the input and output files
INPUT_CSV = "data/Data_new/BP_biologique_new.csv"
OUTPUT_CSV = "data/Training_VAE/BP_biologique_vae.csv"
OUTPUT_META = "data/Training_VAE/BP_biologique_metadata.json"


raw = pd.read_csv(INPUT_CSV, sep=";", header=None, low_memory=False)
columns = raw.iloc[0]
metadata = raw.iloc[1].str.lower().str.strip()
metadata.index = columns
df = raw.iloc[2:].copy()
df.columns = columns
df.reset_index(drop=True, inplace=True)

# column types
id_cols = df.columns[:1].tolist()

continuous_cols = metadata[metadata == "continue"].index.tolist()
ordinal_cols = metadata[metadata == "ord"].index.tolist()
cat_cols = metadata[metadata == "cat"].index.tolist()
heure_cols = metadata[metadata == "heure"].index.tolist()


# continuous variables
def clean_continuous(series):
    """
    Clean continuous variables by replacing "Ne sais pas" with NaN and converting special characters.

    Args:
        series: pd.Series containing continuous data

    Returns:
        pd.Series with cleaned data
    """
    series = series.replace("Ne sais pas", np.nan)

    def convert_special(val):
        if isinstance(val, str):
            val = val.strip()
            if val.startswith("<"):
                return float(val[1:]) - 2
            if val.startswith(">"):
                return float(val[1:]) + 2
        return val

    series = series.apply(convert_special)
    return pd.to_numeric(series, errors="coerce")


continuous_df = pd.DataFrame()

for col in continuous_cols:
    continuous_df[col] = clean_continuous(df[col])

# ordinal variables
ordinal_df = df[ordinal_cols].apply(pd.to_numeric, errors="coerce")
ordinal_cardinalities = {}

for col in ordinal_cols:
    ordinal_cardinalities[col] = int(ordinal_df[col].max(skipna=True))

ordinal_df = ordinal_df.fillna(-1).astype(int)

# hourly variables (keep HH:MM as is)
heure_df = (
    df[heure_cols].copy() if len(heure_cols) > 0 else pd.DataFrame(index=df.index)
)


# categorical variables
cat_mapping = {}
cat_cardinalities = {}

if len(cat_cols) > 0:

    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)

    encoded = encoder.fit_transform(df[cat_cols])
    cat_df = pd.DataFrame(encoded, columns=cat_cols, index=df.index)

    for col, cats in zip(cat_cols, encoder.categories_):

        cat_mapping[col] = list(map(str, cats))
        cat_cardinalities[col] = len(cats)

    cat_df = cat_df.fillna(-1).astype(int)

else:
    cat_df = pd.DataFrame(index=df.index)

# merge different variable types

final_df = pd.concat([df[id_cols], continuous_df, ordinal_df, cat_df, heure_df], axis=1)


# export CSV
metadata_final = {}

for col in id_cols:
    metadata_final[col] = "id"

for col in continuous_df.columns:
    metadata_final[col] = "continue"

for col in ordinal_df.columns:
    metadata_final[col] = "ord"

for col in cat_df.columns:
    metadata_final[col] = "cat"

for col in heure_df.columns:
    metadata_final[col] = "heure"

metadata_final = pd.DataFrame([metadata_final])
metadata_final = metadata_final.reindex(columns=final_df.columns)
export_df = pd.concat([metadata_final, final_df], ignore_index=True)
export_df.to_csv(OUTPUT_CSV, index=False)

# export JSON
categorical_struct = {}
for col, cats in cat_mapping.items():

    code_to_value = {str(i): str(v) for i, v in enumerate(cats)}
    value_to_code = {str(v): i for i, v in enumerate(cats)}

    categorical_struct[col] = {
        "cardinality": cat_cardinalities[col],
        "code_to_value": code_to_value,
        "value_to_code": value_to_code,
    }

meta = {
    "continuous_cols": continuous_cols,
    "ordinal_cols": ordinal_cols,
    "cat_cols": cat_cols,
    "heure_cols": heure_cols,
    "ordinal_cardinalities": ordinal_cardinalities,
    "categorical": categorical_struct,
}
with open(OUTPUT_META, "w") as f:
    json.dump(meta, f, indent=4)
