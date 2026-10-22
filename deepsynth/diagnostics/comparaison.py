# ===============================
# 1. Import des librairies
# ===============================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

sns.set(style="whitegrid")

output_dir = "exp/Face_BP/comparaison_report"
os.makedirs(output_dir, exist_ok=True)
report_title = "Synthetic Data Comparison Report"
stats_section = ""
tests_section = ""
histogram_sections = []
correlation_sections = []
pca_section = ""
summary_section = ""

# ===============================
# 2. Charger les données
# ===============================

real_path = "data/AllSZ_processed_test.csv" 
synthetic_path = "exp/Face_BP/synth_run3_petit_encoded.csv"

real = pd.read_csv(real_path)
synthetic = pd.read_csv(synthetic_path)

print("Real shape:", real.shape)
print("Synthetic shape:", synthetic.shape)

# garder seulement les colonnes communes
common_cols = list(set(real.columns).intersection(set(synthetic.columns)))

real = real[common_cols]
synthetic = synthetic[common_cols]
real = real.replace(-1, np.nan)

# ===============================
# 3. Séparer variables numériques
# ===============================

real_num = real.apply(pd.to_numeric, errors="coerce")
synthetic_num = synthetic.apply(pd.to_numeric, errors="coerce")
num_cols = [c for c in real_num.columns if real_num[c].notna().any() or synthetic_num[c].notna().any()]
real_num = real_num[num_cols]
synthetic_num = synthetic_num[num_cols]

print("Variables numériques:", len(num_cols))


# ===============================
# 4. Statistiques descriptives
# ===============================

stats_real = real_num.apply(lambda s: s.dropna()).describe().T
stats_syn = synthetic_num.apply(lambda s: s.dropna()).describe().T

comparison = pd.DataFrame({
    "real_mean": stats_real["mean"],
    "syn_mean": stats_syn["mean"],
    "real_std": stats_real["std"],
    "syn_std": stats_syn["std"]
})

print(comparison)
stats_section = (
    "<h2>Descriptive statistics</h2>"
    + comparison.to_html(float_format="{:.6f}".format, classes="table table-striped")
)


# ===============================
# 5. Histogrammes comparés
# ===============================

for col in num_cols:
    
    plt.figure(figsize=(6,4))
    
    sns.histplot(real_num[col].dropna(), color="blue", label="Real", stat="density", bins=30)
    sns.histplot(synthetic_num[col].dropna(), color="red", label="Synthetic", stat="density", bins=30)
    
    plt.title(f"Distribution comparison: {col}")
    plt.legend()
    fig_path = os.path.join(output_dir, f"hist_{col}.png")
    plt.tight_layout()
    plt.savefig(fig_path, dpi=150)
    plt.close()
    histogram_sections.append(
        f"<div class='col-md-6 mb-4'><h5>{col}</h5><img src='{fig_path}' class='img-fluid'></div>"
    )


# ===============================
# 6. Tests statistiques
# ===============================

results = []

for col in num_cols:
    
    real_vals = real_num[col].dropna()
    synth_vals = synthetic_num[col].dropna()
    ks_stat, ks_p = ks_2samp(real_vals, synth_vals)

    wass = wasserstein_distance(real_vals, synth_vals)
    
    results.append({
        "variable": col,
        "KS_stat": ks_stat,
        "KS_pvalue": ks_p,
        "Wasserstein": wass
    })

results_df = pd.DataFrame(results)

print(results_df.sort_values("KS_stat", ascending=False))
tests_section = (
    "<h2>Statistical tests</h2>"
    + results_df.sort_values("KS_stat", ascending=False).to_html(
        float_format="{:.6f}".format, index=False, classes="table table-striped"
    )
)


# ===============================
# 7. Corrélations
# ===============================

plt.figure(figsize=(10,8))
sns.heatmap(real_num.dropna().corr(), cmap="coolwarm", center=0)
plt.title("Correlation matrix - Real")
real_corr_path = os.path.join(output_dir, "corr_real.png")
plt.tight_layout()
plt.savefig(real_corr_path, dpi=150)
plt.close()
correlation_sections.append(
    f"<div class='col-md-6 mb-4'><h5>Real</h5><img src='{real_corr_path}' class='img-fluid'></div>"
)

plt.figure(figsize=(10,8))
sns.heatmap(synthetic_num.dropna().corr(), cmap="coolwarm", center=0)
plt.title("Correlation matrix - Synthetic")
synthetic_corr_path = os.path.join(output_dir, "corr_synth.png")
plt.tight_layout()
plt.savefig(synthetic_corr_path, dpi=150)
plt.close()
correlation_sections.append(
    f"<div class='col-md-6 mb-4'><h5>Synthetic</h5><img src='{synthetic_corr_path}' class='img-fluid'></div>"
)


# ===============================
# 8. PCA projection
# ===============================

combined = pd.concat([
    real_num.assign(dataset="real"),
    synthetic_num.assign(dataset="synthetic")
])

labels = combined["dataset"]
X = combined.drop(columns="dataset")
mask = X.notna().all(axis=1)
X = X[mask]
labels = labels[mask]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

pca_df = pd.DataFrame(X_pca, columns=["PC1", "PC2"])
pca_df["dataset"] = labels.values


plt.figure(figsize=(8,6))
sns.scatterplot(
    data=pca_df,
    x="PC1",
    y="PC2",
    hue="dataset",
    alpha=0.5
)

plt.title("PCA comparison: Real vs Synthetic")
pca_path = os.path.join(output_dir, "pca.png")
plt.tight_layout()
plt.savefig(pca_path, dpi=150)
plt.close()
pca_section = f"<h2>PCA</h2><img src='{pca_path}' class='img-fluid'>"


# ===============================
# 9. Résumé global
# ===============================

avg_ks = results_df["KS_stat"].mean()
avg_wass = results_df["Wasserstein"].mean()
print("Average KS statistic:", avg_ks)
print("Average Wasserstein distance:", avg_wass)
summary_section = (
    "<h2>Summary</h2>"
    f"<p>Average KS statistic: {avg_ks:.6f}</p>"
    f"<p>Average Wasserstein distance: {avg_wass:.6f}</p>"
)

html_path = os.path.join(output_dir, "comparaison_report.html")
hist_html = "".join(histogram_sections) or "<p>No numeric columns.</p>"
corr_html = "".join(correlation_sections) or "<p>No correlation plots.</p>"

template_path = "data-tabular.html"
with open(template_path, "r", encoding="utf-8") as f:
    template_html = f.read()

head_start = template_html.find("<head>")
head_end = template_html.find("</head>")
head_html = template_html[head_start:head_end + len("</head>")]

nav_start = template_html.find("<nav")
nav_end = template_html.find("</nav>")
nav_html = template_html[nav_start:nav_end + len("</nav>")]

main_open = "<main class=\"container\">"
content_html = f"""
  <div class=\"p-4\">
    <h1 id=\"summary\"><span>{report_title}</span></h1>
    <p class=\"lead generation-date\">
      Generated report &nbsp;&nbsp;●&nbsp;&nbsp;
      Real: {real.shape[0]} rows, Synthetic: {synthetic.shape[0]} rows
    </p>
    <div class=\"white-box p-3\">{summary_section}</div>
  </div>

  <div class=\"p-4\">
    <h2 id=\"stats\" class=\"anchor charts-section-title\">Descriptive statistics</h2>
    <div class=\"white-box p-3\">{stats_section}</div>
  </div>

  <div class=\"p-4\">
    <h2 id=\"histograms\" class=\"anchor charts-section-title\">Histograms</h2>
    <div class=\"white-box p-3\">
      <div class=\"row p-3\">{hist_html}</div>
    </div>
  </div>

  <div class=\"p-4\">
    <h2 id=\"tests\" class=\"anchor charts-section-title\">Statistical tests</h2>
    <div class=\"white-box p-3\">{tests_section}</div>
  </div>

  <div class=\"p-4\">
    <h2 id=\"correlations\" class=\"anchor charts-section-title\">Correlations</h2>
    <div class=\"white-box p-3\">
      <div class=\"row p-3\">{corr_html}</div>
    </div>
  </div>

  <div class=\"p-4\">
    <h2 id=\"pca\" class=\"anchor charts-section-title\">PCA</h2>
    <div class=\"white-box p-3\">{pca_section}</div>
  </div>
"""

html_body = f"""
<!doctype html>
<html lang=\"en\">
{head_html}
<body>
{nav_html}
{main_open}
{content_html}
</main>
</body>
</html>
"""

with open(html_path, "w", encoding="utf-8") as f:
    f.write(html_body)

print(f"HTML report saved to: {html_path}")