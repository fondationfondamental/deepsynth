import pandas as pd
import plotly.express as px

# --- Lecture du CSV ---
raw = pd.read_csv("data/AllSZ_processed.csv", sep=",", encoding="utf-8-sig", low_memory=False)

columns = raw.columns.astype(str).str.strip().str.lower()
raw.columns = columns
metadata_row = raw.iloc[0].astype(str).str.lower().str.strip()
metadata = pd.Series(metadata_row.values, index=columns)
df_processed = raw.iloc[1:].copy()
df_processed.reset_index(drop=True, inplace=True)
print(metadata.unique())


numeric_cols = df_processed.columns[metadata.isin(["continue", "ord", "cat"])]
df_numeric = df_processed[numeric_cols].apply(pd.to_numeric, errors="coerce")


# Filtrage : minimum de 10 valeurs et au moins 2 différentes
df_numeric = df_numeric.loc[:, df_numeric.count() > 10]
df_numeric = df_numeric.loc[:, df_numeric.nunique() > 1]

# --- Corrélation Spearman ---
df_numeric.columns = df_numeric.columns.astype(str)
corr_matrix = df_numeric.corr(method="spearman")

fig = px.imshow(
    corr_matrix,
    color_continuous_scale="RdBu_r",
    aspect="auto",
)
fig.update_layout(title="Correlation heatmap", width=1000, height=900)
fig.show()


