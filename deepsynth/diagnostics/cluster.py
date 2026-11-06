import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

# --- Read the CSV ---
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


# at least 10 values, and at least 2 different ones
df_numeric = df_numeric.loc[:, df_numeric.count() > 10]
df_numeric = df_numeric.loc[:, df_numeric.nunique() > 1]

# Spearman correlation
df_numeric.columns = df_numeric.columns.astype(str)
corr_matrix = df_numeric.corr(method="spearman")
corr_matrix.index.name = "var1"
corr_matrix.columns.name = "var2"


# Strongly correlated pairs
threshold = 0.8
mask = np.triu(np.ones(corr_matrix.shape, dtype=bool), k=1)
strong_corr = corr_matrix.where((np.abs(corr_matrix) > threshold) & mask, other=np.nan)
strong_corr_series = strong_corr.stack().dropna().rename("corr")
strong_corr_df = strong_corr_series.reset_index()
strong_corr_df = strong_corr_df[strong_corr_df["var1"] != strong_corr_df["var2"]]
print(f"Number of strongly correlated pairs (>0.8): {len(strong_corr_df)}")
print(strong_corr_df.head(10))

# NetworkX graph
G = nx.Graph()
for _, row in strong_corr_df.iterrows():
    G.add_edge(row["var1"], row["var2"], weight=row["corr"])

# Cluster detection
clusters = list(nx.connected_components(G))
clusters = [c for c in nx.connected_components(G) if len(c) > 10] # minimum de 10 variables par cluster
print(f"Number of clusters: {len(clusters)}\n")
for i, cluster in enumerate(clusters, 1):
    print(f"Cluster {i} ({len(cluster)} variables): {sorted(cluster)}")


# Visualisation
plt.figure(figsize=(12, 8))
pos = nx.spring_layout(G, seed=42)
nx.draw(G, pos, with_labels=True, node_size=500, node_color="skyblue", edge_color="gray")
plt.title("Clusters of correlated variables |corr| > 0.8")
plt.show()