import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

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
corr_matrix.index.name = "var1"
corr_matrix.columns.name = "var2"


# --- Paires fortement corrélées ---
threshold = 0.8
mask = np.triu(np.ones(corr_matrix.shape, dtype=bool), k=1)
strong_corr = corr_matrix.where((np.abs(corr_matrix) > threshold) & mask, other=np.nan)
strong_corr_series = strong_corr.stack().dropna().rename("corr")
strong_corr_df = strong_corr_series.reset_index()
strong_corr_df = strong_corr_df[strong_corr_df["var1"] != strong_corr_df["var2"]]
print(f"Nombre de paires fortement corrélées (>0.8) : {len(strong_corr_df)}")
print(strong_corr_df.head(10))

# --- Graphe NetworkX ---
G = nx.Graph()
for _, row in strong_corr_df.iterrows():
    G.add_edge(row["var1"], row["var2"], weight=row["corr"])

# Détection des clusters
clusters = list(nx.connected_components(G))
clusters = [c for c in nx.connected_components(G) if len(c) > 10] # minimum de 10 variables par cluster
print(f"Nombre de clusters : {len(clusters)}\n")
for i, cluster in enumerate(clusters, 1):
    print(f"Cluster {i} ({len(cluster)} variables) : {sorted(cluster)}")


# --- Visualisation ---
plt.figure(figsize=(12, 8))
pos = nx.spring_layout(G, seed=42)
nx.draw(G, pos, with_labels=True, node_size=500, node_color="skyblue", edge_color="gray")
plt.title("Clusters de variables corrélées |corr| > 0.8")
plt.show()