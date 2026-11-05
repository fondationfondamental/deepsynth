import pandas as pd
import numpy as np
import plotly.express as px

# --- Read the CSV ---
raw = pd.read_csv("data/AllSZ_processed.csv", sep=",", encoding="utf-8-sig", low_memory=False)

columns = raw.columns.astype(str).str.strip().str.lower()
raw.columns = columns
metadata_row = raw.iloc[0].astype(str).str.lower().str.strip()
metadata = pd.Series(metadata_row.values, index=columns)

df_processed = raw.iloc[1:].copy()
df_processed.reset_index(drop=True, inplace=True)

numeric_cols = df_processed.columns[metadata.isin(["continue", "ord", "cat"])]
df_numeric = df_processed[numeric_cols].apply(pd.to_numeric, errors="coerce")

df_numeric = df_numeric.loc[:, df_numeric.count() > 10]
df_numeric = df_numeric.loc[:, df_numeric.nunique() > 1]

corr_real = df_numeric.corr(method="spearman")

fig1 = px.imshow(
    corr_real,
    color_continuous_scale="RdBu_r",
    aspect="auto"
)
fig1.update_layout(title="Correlation heatmap (real)", width=1000, height=900)
fig1.show()

# Load the latent space
Z = np.load("data/AllSZ_latents_run4.npy")
df_latent = pd.DataFrame(Z, columns=[f"z{i}" for i in range(Z.shape[1])])

corr_latent = df_latent.corr(method="spearman")

fig2 = px.imshow(
    corr_latent,
    color_continuous_scale="RdBu_r",
    aspect="auto"
)
fig2.update_layout(title="Correlation heatmap (latent space)", width=1000, height=900)
fig2.show()

# Correlation between the real variables and the latent dimensions
df_combined = pd.DataFrame(
    np.concatenate([df_numeric.to_numpy(), Z], axis=1),
    columns=list(df_numeric.columns) + [f"z{i}" for i in range(Z.shape[1])]
)

corr_input_latent = df_combined.corr(method="spearman").loc[df_numeric.columns, [f"z{i}" for i in range(Z.shape[1])]]

fig3 = px.imshow(
    corr_input_latent,
    color_continuous_scale="RdBu_r",
    aspect="auto"
)
fig3.update_layout(title="Correlation heatmap (input variables vs latent dimensions)", width=1200, height=900)
fig3.show()
