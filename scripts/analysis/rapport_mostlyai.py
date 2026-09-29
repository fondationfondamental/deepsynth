import pandas as pd
from pandas.api.types import is_numeric_dtype
import mostlyai.qa._common as qa_common

qa_common.CHARTS_COLORS["synthetic"] = "#3366cc"   # e.g. blue instead
qa_common.CHARTS_COLORS["original"] = "#666666"    # grey, unchanged, shown for reference
qa_common.CHARTS_COLORS["difference"] = "#ff3300"  # red, used in delta plots
qa_common.CHARTS_COLORS["gap"] = "#ffeded"          # light fill between original/synthetic lines
qa_common.CHARTS_COLORS["background"] = "rgba(0,0,0,0)"

from mostlyai.qa.reporting import report
trn = pd.read_csv("data/BP_processed_lou.csv")
type_row = trn.iloc[0].astype(str).str.lower()
ord_cat_cols = [col for col in trn.columns if type_row[col] in {"ord", "cat"}]
cont_cols = [
    col
    for col in trn.columns
    if type_row[col] in {"continue", "cont", "num", "real", "float", "int"}
]
trn.loc[:, ord_cat_cols] = trn.loc[:, ord_cat_cols].replace({-1: pd.NA, "-1": pd.NA})
trn = trn.iloc[1:, 1:].reset_index(drop=True)

# syn = pd.read_csv("~/Desktop/deepsynth/exp/joint_latents/reconstructed_joint.csv")
# syn = pd.read_csv("~/Desktop/deepsynth/exp/joint_latents_nocross/reconstructed_nocross.csv")
# syn = pd.read_csv("~/Desktop/deepsynth/exp/vae_cat/reconstructed_cat.csv")
# syn = pd.read_csv("~/Desktop/deepsynth/exp/joint_latents_noattn/oracle_full.csv")
# syn = pd.read_csv("~/Desktop/deepsynth/exp/joint_latents/reconstructed_withattn.csv")
# syn = pd.read_csv("~/Desktop/deepsynth/exp/vae_continue/reconstructed_cont.csv")
# syn = pd.read_csv("~/Desktop/deepsynth/exp/joint_latents/reconstructed_data.csv")
# syn = pd.read_csv("~/Desktop/deepsynth/exp/vae_unified/synth_decoded.csv")
# syn = pd.read_csv("~/Desktop/deepsynth/exp/vae_unified/diffusion/synth_diffusion.csv")
syn = pd.read_csv("exp_lou/diffusion/synthetic_data_full.csv")


# syn only contains continuous variables, so filter ord_cat_cols
syn_ord_cat_cols = [col for col in ord_cat_cols if col in syn.columns]
if syn_ord_cat_cols:
    syn[syn_ord_cat_cols] = (
        syn[syn_ord_cat_cols]
        .apply(pd.to_numeric, errors="coerce")
        .replace({-1: pd.NA})
        .astype("Float64")
    )

common_cols = [col for col in trn.columns if col in syn.columns]
trn = trn[common_cols]
syn = syn[common_cols]

ord_cat_cols = [col for col in ord_cat_cols if col in trn.columns]
for col in ord_cat_cols:
    trn[col] = pd.to_numeric(trn[col], errors="coerce").astype("float64")
    syn[col] = pd.to_numeric(syn[col], errors="coerce").astype("float64")

cont_cols = [col for col in cont_cols if col in trn.columns]
for col in cont_cols:
    trn[col] = pd.to_numeric(trn[col], errors="coerce").astype("float64")
    syn[col] = pd.to_numeric(syn[col], errors="coerce").astype("float64")

for col in common_cols:
    if is_numeric_dtype(trn[col]):
        trn[col] = trn[col].astype("float64")
        syn[col] = syn[col].astype("float64")

# 10% holdout
holdout = trn.sample(frac=0.1, random_state=42)
train = trn.drop(holdout.index)

# sauvegarder
train.to_csv("reel_train.csv", index=False)
holdout.to_csv("reel_holdout.csv", index=False)

hol = pd.read_csv("reel_holdout.csv")

other_cols = [col for col in common_cols if col not in set(ord_cat_cols + cont_cols)]


def harmonize_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    for col in ord_cat_cols + cont_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    for col in other_cols:
        if col in df.columns:
            df[col] = df[col].astype("string")
    return df


train = harmonize_dtypes(train)
hol = harmonize_dtypes(hol)
syn = harmonize_dtypes(syn)


def coerce_categorical_to_string(df, cat_columns):
    for col in cat_columns:
        if col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce")
            # NaN → pd.NA, valeurs → "0", "1", "2"... (pas "nan")
            df[col] = s.apply(
                lambda x: str(int(x)) if pd.notna(x) else pd.NA
            ).astype("category")
    return df


train = coerce_categorical_to_string(train, ord_cat_cols)
hol = coerce_categorical_to_string(hol, ord_cat_cols)
syn = coerce_categorical_to_string(syn, ord_cat_cols)
report_path, metrics = report(
    syn_tgt_data=syn,
    trn_tgt_data=train,
    hol_tgt_data=hol,
    report_path="model-report-diff-conditionne-full-full2.html",
)
