"""
Reproduction de la methode statistique de :
Etain B, Godin O, Boudebesse C, et al. "Sleep quality and emotional
reactivity cluster in bipolar disorders and impact on functioning."
European Psychiatry 2017;45:190-197.

Ce script ne contient PAS de donnees : il fournit le pipeline d'analyse tel
que decrit dans la section "2.3 Statistics" de l'article, a brancher sur un
DataFrame pandas contenant une ligne par patient.

Etapes reproduites :
1. Classification ascendante hierarchique (methode de Ward, distance
   euclidienne au carre) sur 2 variables : le score de reactivite
   emotionnelle du MAThyS (mathys_er) et le score total du PSQI
   (psqi_total).
2. Determination du nombre optimal de clusters par inspection du
   dendrogramme et par des criteres statistiques : pseudo-F
   (equivalent au Calinski-Harabasz index), pseudo-T2 (statistique de
   Duda-Hart calculee au moment de chaque fusion) et score de silhouette.
   NB : le "cubic clustering criterion" (CCC) est une statistique
   proprietaire de SAS (PROC CLUSTER) fondee sur une approximation de
   Sarle (1983) qui n'a pas d'equivalent direct dans les librairies
   Python open-source ; pseudo-F et pseudo-T2 (qui sont eux aussi calcules
   par SAS et sont dans le domaine public) sont reproduits fidelement et
   remplissent le meme role de guide pour le choix de k.
3. Description des clusters (moyenne/DS/mediane des variables de
   clustering par cluster), reproduisant la logique du Tableau 1 /
   paragraphe 3.2 (cluster 1 = ER et PSQI normaux, cluster 2 = hypo-ER et
   sommeil perturbe, cluster 3 = hyper-ER et sommeil perturbe).
4. Comparaisons globales entre les 3 clusters :
     - variables categorielles -> test du Chi2
     - variables continues -> test de Kruskal-Wallis (equivalent a un test
       de Wilcoxon/rang generalise a k > 2 groupes, comme utilise par
       PROC NPAR1WAY en SAS)
   avec un seuil de signification fixe a P < 0.0001 (methode utilisee dans
   l'article plutot qu'une division explicite du seuil, du fait du grand
   nombre de tests).
5. Comparaisons post-hoc deux-a-deux (en particulier cluster 2 vs cluster 3,
   comme dans les Tableaux 1 et 2) :
     - variables categorielles -> test du Chi2
     - variables continues -> test de Mann-Whitney (Wilcoxon rank-sum) +
       taille d'effet de Cohen's d avec IC95%
   Une taille d'effet eta-carre (one-way ANOVA / PROC GLM) est egalement
   calculee pour la comparaison globale a 3 groupes, comme precise dans
   l'article ("... eta squared when comparing three groups obtained using
   the Effect Size option of the SAS GLM procedure").

------------------------------------------------------------------------------
ADAPTATION AUX VARIABLES DISPONIBLES DANS L'EXTRACTION BP (FACE-BD)
------------------------------------------------------------------------------
Le score MAThyS de reactivite emotionnelle (VAS 0-40, tel qu'utilise dans
l'article original) n'existe PAS comme variable unique dans l'extraction BP
("face-common-vars.xlsx"). Seuls des items ordinaux MAThyS par tonalite
emotionnelle sont disponibles (0=jamais ... 4=constamment), nommes
mathys21..mathys27 dans BP_processed.csv (ordre suppose, non verifie contre
un codebook) :
    mathys21 (tristesse), mathys22 (joie),
    mathys23 (irritabilite), mathys24 (panique),
    mathys25 (anxiete), mathys26 (colere),
    mathys27 (exaltation)
La fonction prepare_bp_dataframe() ci-dessous construit un score PROXY de
reactivite emotionnelle ("mathys_er_proxy") en sommant ces 7 items
(intervalle 0-28). Ce proxy capture l'intensite/frequence globale des
reactions emotionnelles, ce qui est conceptuellement proche de la
dimension "reactivite emotionnelle" du MAThyS, mais ce n'est PAS le meme
instrument psychometrique que le score VAS original (0-40) :
    - l'echelle et la distribution ne sont pas comparables terme a terme ;
    - les moyennes de clusters rapportees dans l'article (cluster 1 ~20.4,
      cluster 2 ~16.5, cluster 3 ~27.6 sur 0-40) ne peuvent donc PAS etre
      utilisees comme reference pour valider les clusters obtenus ici ;
    - le pipeline (Ward, criteres de choix de k, comparaisons) reste
      neanmoins entierement applicable a ce proxy.
Egalement absentes de l'extraction BP (retirees des listes de comparaison,
documentees ici pour tracabilite) : statut marital, nombre d'episodes a
vie, nombre de traitements, et les flags d'usage de traitement
(antipsychotiques atypiques, lithium, anxiolytiques/hypnotiques,
anticonvulsivants, antidepresseurs).

Dependances : pandas, numpy, scipy, scikit-learn
    pip install pandas numpy scipy scikit-learn --break-system-packages
"""

from __future__ import annotations

import itertools
import time
import warnings
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.metrics import silhouette_score

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------- #
# 0. Configuration : noms de colonnes attendus dans le DataFrame
# --------------------------------------------------------------------------- #

# Variables utilisees pour la classification hierarchique (Section 2.3 / 3.2)
# NB : "mathys_er_proxy" remplace le score MAThyS-ER original (absent de
# l'extraction BP) - voir le bloc "ADAPTATION" en tete de fichier.
CLUSTER_VARS = ["mathys_er_proxy", "psqi_total"]

N_CLUSTERS_FINAL = 3          # nombre de clusters retenu par les auteurs
K_RANGE = range(2, 8)         # plage explorée pour les criteres de choix de k

# Variables sociodemographiques/cliniques categorielles (Table 1)
# NB : marital_status et les flags de traitement (antipsychotic_atypical_use,
# lithium_use, anxiolytic_hypnotic_use, anticonvulsant_use,
# antidepressant_use) sont absents de l'extraction BP -> retires.
CATEGORICAL_VARS = [
    "sex", "high_education_level", "bd_diagnosis",
    "suicide_attempt_history",
]

# Variables sociodemographiques/cliniques continues (Table 1)
# NB : n_lifetime_episodes et n_medications sont absents de l'extraction BP
# -> retires.
CONTINUOUS_VARS = [
    "age", "madrs_total", "ymrs_total",
    "age_at_onset", "n_lifetime_hospitalizations", "bmi",
]

# Sous-composantes du PSQI (Fig. 1 / Supplementary Table 2)
PSQI_COMPONENTS = [
    "psqi_subjective_quality", "psqi_latency", "psqi_duration",
    "psqi_disturbances", "psqi_efficiency", "psqi_medication_use",
    "psqi_daytime_dysfunction",
]

# Sous-composantes du FAST (Table 2)
FAST_COMPONENTS = [
    "fast_autonomy", "fast_occupational", "fast_cognitive",
    "fast_financial", "fast_interpersonal", "fast_leisure", "fast_total",
]

CLUSTER_COL = "cluster"
ALPHA_BONFERRONI = 0.0001     # seuil de significativite retenu dans l'article
PAIR_FOR_POSTHOC = (2, 3)     # comparaison post-hoc mise en avant (Tables 1-2)

# Seuil (en annees d'etudes) utilise pour deriver high_education_level a
# partir de edulevel (continu). Le baccalaureat correspondant a ~13 annees
# de scolarite en France, on retient ce seuil par defaut (a ajuster si besoin).
HIGH_EDUCATION_YEARS_THRESHOLD = 13


# --------------------------------------------------------------------------- #
# 0bis. Preparation des donnees brutes BP -> noms canoniques
# --------------------------------------------------------------------------- #

# Mapping colonne brute BP (voir face-common-vars.xlsx, colonne
# "BP column in CSV") -> nom canonique utilise dans le reste du script.
BP_RAW_TO_CANONICAL = {
    "sex": "sex",
    "age": "age",
    "arm": "bd_diagnosis",
    "bmi": "bmi",
    "madrs_": "madrs_total",
    "ymrs_": "ymrs_total",
    "agedebutpremier_episode": "age_at_onset",
    "nboccur_hospitalisation": "n_lifetime_hospitalizations",
    "psqi_": "psqi_total",
    "psqi15": "psqi_subjective_quality",
    "psqi14": "psqi_latency",
    "psqi12": "psqi_duration",
    "psqi13": "psqi_disturbances",
    "psqi11": "psqi_efficiency",
    "psqi16": "psqi_medication_use",
    "psqi17": "psqi_daytime_dysfunction",
    "fast25": "fast_autonomy",
    "fast26": "fast_occupational",
    "fast27": "fast_cognitive",
    "fast28": "fast_financial",
    "fast29": "fast_interpersonal",
    "fast30": "fast_leisure",
    "fast_": "fast_total",
}

# Items MAThyS ordinaux (0-4) utilises pour construire le proxy de
# reactivite emotionnelle (somme -> 0-28).
# NB : dans BP_processed.csv, ces items sont nommes mathys21..mathys27
# (numerotes) plutot que par tonalite emotionnelle (rad_mathys_*). L'ordre
# ci-dessous (tristesse, joie, irritabilite, panique, anxiete, colere,
# exaltation -> mathys21..27) suit l'ordre documente plus haut dans ce
# fichier, MAIS n'a pas ete verifie contre un codebook FACE-BD : a confirmer
# avant d'interpreter le proxy resultant.
MATHYS_ITEMS = [
    "mathys21", "mathys22", "mathys23", "mathys24",
    "mathys25", "mathys26", "mathys27",
]


def _isf_label(series: "pd.Series | None", code_to_label: dict) -> pd.Series:
    """Normalize an isf05/isf09-style column to lowercase text labels
    ("non"/"oui"/"ne sais pas"), regardless of whether `series` holds
    BP_processed.csv-style integer codes (encoded file) or the original text
    labels (BP_processed_raw.csv / decoded file). Returns NaN where missing.
    """
    if series is None:
        return pd.Series(dtype=object)
    non_null = series.dropna()
    is_numeric_coded = len(non_null) > 0 and pd.to_numeric(non_null, errors="coerce").notna().all()
    if is_numeric_coded:
        codes = pd.to_numeric(series, errors="coerce")
        return codes.map(code_to_label)
    return series.astype(str).str.strip().str.lower().where(series.notna())


def prepare_bp_dataframe(raw: pd.DataFrame) -> pd.DataFrame:
    """
    Prend un export brut de la cohorte BP (colonnes nommees comme dans
    face-common-vars.xlsx, colonne "BP column in CSV" + items MAThyS bruts)
    et retourne un DataFrame avec les colonnes canoniques attendues par ce
    script.

    Derive notamment :
      - mathys_er_proxy : somme des 7 items MAThyS ordinaux (voir bloc
        "ADAPTATION" en tete de fichier pour les limites de ce proxy).
      - high_education_level : edulevel >= HIGH_EDUCATION_YEARS_THRESHOLD.
      - suicide_attempt_history : a partir de isf05 (tentative de suicide,
        0/1) et isf09 (tentative grave / reanimation, 0/1) -> 1 si l'un des
        deux est positif.
    """
    df = raw.rename(columns=BP_RAW_TO_CANONICAL).copy()

    # --- Proxy MAThyS-ER (somme des items ordinaux disponibles) ---
    # NB : dans BP_processed.csv (encode), ces items ordinaux utilisent -1
    # comme sentinelle de manquant - a exclure de la somme (min_count=1 gere
    # deja le cas "toutes valeurs manquantes", mais un -1 non converti en NaN
    # serait additionne comme une vraie valeur et fausserait le proxy).
    # BP_processed_raw.csv n'a pas ce -1 (NaN directement), donc ce remplacement
    # est un no-op sans effet sur ce fichier.
    mathys_cols = [c for c in MATHYS_ITEMS if c in raw.columns]
    if mathys_cols:
        mathys_num = raw[mathys_cols].apply(pd.to_numeric, errors="coerce")
        mathys_num = mathys_num.where(mathys_num != -1, np.nan)
        df["mathys_er_proxy"] = mathys_num.sum(axis=1, min_count=1)
    else:
        df["mathys_er_proxy"] = np.nan

    # --- Niveau d'education haut/bas ---
    # edulevel est ordinal dans BP_processed.csv (code -1 = manquant, PAS un
    # vrai NaN) ; convertit d'abord pour ne pas compter les manquants comme
    # "edulevel = -1 < seuil -> bas niveau". No-op sur BP_processed_raw.csv,
    # deja en vrai NaN.
    if "edulevel" in raw.columns:
        edu = pd.to_numeric(raw["edulevel"], errors="coerce")
        edu = edu.where(edu != -1, np.nan)
        df["high_education_level"] = (edu >= HIGH_EDUCATION_YEARS_THRESHOLD).astype("Int64")

    # --- Antecedent de tentative de suicide (tout type) ---
    # isf05/isf09 se presentent sous deux formes selon le fichier d'entree :
    #   - BP_processed.csv (encode) : codes entiers
    #       isf05 : 0=Non, 1=Oui
    #       isf09 : 0=Ne sais pas, 1=Non, 2=Oui  (PAS binaire !)
    #   - BP_processed_raw.csv (brut) : libelles texte "Non"/"Oui"/"Ne sais pas"
    # _isf_label() normalise les deux representations vers les memes
    # libelles ("non"/"oui"/"ne sais pas"), quel que soit le fichier utilise.
    isf05 = _isf_label(raw.get("isf05"), {0: "non", 1: "oui"})
    isf09 = _isf_label(raw.get("isf09"), {0: "ne sais pas", 1: "non", 2: "oui"})
    df["suicide_attempt_history"] = ((isf05 == "oui") | (isf09 == "oui")).astype("Int64")

    return df


# --------------------------------------------------------------------------- #
# 1. Classification hierarchique (Ward, distance euclidienne)
# --------------------------------------------------------------------------- #

def standardize(df: pd.DataFrame, variables: Sequence[str]) -> np.ndarray:
    """Standardise (z-score) les variables de clustering (moyenne 0, DS 1)."""
    x = df[list(variables)].to_numpy(dtype=float)
    return (x - x.mean(axis=0)) / x.std(axis=0, ddof=1)


def build_linkage(df: pd.DataFrame, variables: Sequence[str] = CLUSTER_VARS,
                   standardize_vars: bool = True) -> tuple[np.ndarray, np.ndarray, pd.Index]:
    """
    Construit la matrice de liaison hierarchique (Ward, distance
    euclidienne au carre), qui reproduit PROC CLUSTER METHOD=WARD en SAS.

    Gestion des valeurs manquantes : scipy.cluster.hierarchy.linkage ne
    tolere aucun NaN (il produirait des distances invalides / une erreur).
    Les patients avec une valeur manquante sur au moins une des variables
    de clustering (mathys_er_proxy ou psqi_total) sont donc exclus du
    clustering lui-meme (suppression casewise, uniquement sur ces 2
    variables) ; ils ne recevront pas de cluster (NaN dans la colonne
    CLUSTER_COL) et seront automatiquement ignores des comparaisons
    ulterieures (qui font elles-memes un dropna par variable comparee).

    Retourne (X, Z, kept_index) : les donnees utilisees (eventuellement
    standardisees), la matrice de liaison scipy, et l'index des patients
    effectivement inclus dans le clustering (utilise par assign_clusters
    pour reporter les labels sur le DataFrame complet).
    """
    complete = df[list(variables)].dropna()
    kept_index = complete.index
    n_excluded = len(df) - len(complete)
    if n_excluded > 0:
        warnings.warn(
            f"{n_excluded} patient(s) exclu(s) du clustering pour valeur(s) "
            f"manquante(s) sur {list(variables)}.",
            stacklevel=2,
        )
    X = (
        (complete.to_numpy(dtype=float) - complete.to_numpy(dtype=float).mean(axis=0))
        / complete.to_numpy(dtype=float).std(axis=0, ddof=1)
        if standardize_vars else complete.to_numpy(dtype=float)
    )
    Z = linkage(X, method="ward", metric="euclidean")
    return X, Z, kept_index


def plot_dendrogram(Z: np.ndarray, out_path: Optional[str] = None, **kwargs):
    """Trace le dendrogramme (equivalent visuel a la figure disponible sur
    demande dans l'article, section 3.2)."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5))
    dendrogram(Z, ax=ax, truncate_mode=kwargs.pop("truncate_mode", "lastp"),
               p=kwargs.pop("p", 30), **kwargs)
    ax.set_xlabel("Patients (ou clusters fusionnes)")
    ax.set_ylabel("Distance de Ward")
    ax.set_title("Dendrogramme - classification hierarchique (Ward)")
    if out_path:
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    return fig


# --------------------------------------------------------------------------- #
# 2. Criteres de choix du nombre de clusters : pseudo-F, pseudo-T2, silhouette
# --------------------------------------------------------------------------- #

def _sse(X: np.ndarray, labels: np.ndarray) -> float:
    """Somme des carres des ecarts intra-cluster (Error Sum of Squares)."""
    sse = 0.0
    for lab in np.unique(labels):
        members = X[labels == lab]
        centroid = members.mean(axis=0)
        sse += ((members - centroid) ** 2).sum()
    return sse


def pseudo_f(X: np.ndarray, labels: np.ndarray) -> float:
    """
    Pseudo-F (equivalent a l'indice de Calinski-Harabasz), tel que calcule
    par PROC CLUSTER en SAS pour guider le choix du nombre de clusters.
    """
    n, k = X.shape[0], len(np.unique(labels))
    if k <= 1 or k >= n:
        return np.nan
    grand_mean = X.mean(axis=0)
    sst = ((X - grand_mean) ** 2).sum()
    sse_k = _sse(X, labels)
    ssb = sst - sse_k
    return (ssb / (k - 1)) / (sse_k / (n - k))


def pseudo_t2(X: np.ndarray, labels_k: np.ndarray, labels_k_minus_1: np.ndarray) -> float:
    """
    Pseudo-T2 de Duda-Hart, calcule pour la fusion qui fait passer d'une
    partition a k clusters (labels_k) a une partition a k-1 clusters
    (labels_k_minus_1). Reproduit la statistique fournie par PROC CLUSTER.

    Un pseudo-T2 eleve pour la fusion k -> k-1 indique que cette fusion
    regroupe deux clusters tres distincts : combine a une chute du
    pseudo-F, cela signale que k (avant la fusion) est un bon choix.
    """
    # Identifier les deux clusters (dans labels_k) qui fusionnent dans
    # labels_k_minus_1 : ce sont deux labels de labels_k qui se retrouvent
    # associes au meme label dans labels_k_minus_1, alors qu'ils etaient
    # distincts avant.
    merged_pairs = set()
    for new_lab in np.unique(labels_k_minus_1):
        old_labels_in_new = set(labels_k[labels_k_minus_1 == new_lab])
        if len(old_labels_in_new) > 1:
            merged_pairs.update(itertools.combinations(sorted(old_labels_in_new), 2))
    if not merged_pairs:
        return np.nan
    # En cas de fusion multiple simultanee (rare avec Ward), on ne traite
    # que la premiere paire trouvee.
    lab1, lab2 = next(iter(merged_pairs))

    members1 = X[labels_k == lab1]
    members2 = X[labels_k == lab2]
    n1, n2 = len(members1), len(members2)
    if n1 < 1 or n2 < 1 or (n1 + n2) <= 2:
        return np.nan

    merged = np.vstack([members1, members2])
    sse_merged = ((merged - merged.mean(axis=0)) ** 2).sum()
    sse1 = ((members1 - members1.mean(axis=0)) ** 2).sum()
    sse2 = ((members2 - members2.mean(axis=0)) ** 2).sum()

    denom = (sse1 + sse2) / (n1 + n2 - 2)
    if denom == 0:
        return np.nan
    return (sse_merged - sse1 - sse2) / denom


def cluster_selection_criteria(X: np.ndarray, Z: np.ndarray, k_range: Iterable[int] = K_RANGE) -> pd.DataFrame:
    """
    Calcule, pour chaque k de k_range, le pseudo-F, le score de silhouette
    et le pseudo-T2 associe a la fusion k -> k-1, afin de guider le choix
    du nombre optimal de clusters (a examiner conjointement avec le
    dendrogramme, comme dans l'article).
    """
    k_list = sorted(set(k_range))
    labels_by_k = {k: fcluster(Z, k, criterion="maxclust") for k in k_list}

    rows = []
    for k in k_list:
        labels_k = labels_by_k[k]
        pf = pseudo_f(X, labels_k)
        sil = silhouette_score(X, labels_k) if 1 < k < len(X) else np.nan
        if (k - 1) in labels_by_k:
            pt2 = pseudo_t2(X, labels_k, labels_by_k[k - 1])
        else:
            pt2 = np.nan
        rows.append({"k": k, "pseudo_F": pf, "silhouette": sil, "pseudo_T2_(k->k-1)": pt2})
    return pd.DataFrame(rows)


def assign_clusters(df: pd.DataFrame, Z: np.ndarray, kept_index: pd.Index,
                     n_clusters: int = N_CLUSTERS_FINAL) -> pd.DataFrame:
    """
    Ajoute au DataFrame la colonne CLUSTER_COL (1..n_clusters).

    Les patients absents de kept_index (exclus du clustering pour valeur
    manquante sur les variables de clustering, cf. build_linkage) recoivent
    CLUSTER_COL = NaN plutot qu'un label errone.
    """
    out = df.copy()
    out[CLUSTER_COL] = np.nan
    out.loc[kept_index, CLUSTER_COL] = fcluster(Z, n_clusters, criterion="maxclust")
    return out


def describe_clusters(df: pd.DataFrame, variables: Sequence[str] = CLUSTER_VARS) -> pd.DataFrame:
    """
    Moyenne, DS, mediane, min-max des variables de clustering par cluster
    (reproduit la description des clusters au paragraphe 3.2 / Table 1).
    """
    agg = df.groupby(CLUSTER_COL)[list(variables)].agg(["mean", "std", "median", "min", "max", "count"])
    return agg


# --------------------------------------------------------------------------- #
# 3. Comparaisons globales entre les 3 clusters (Tables 1 et 2)
# --------------------------------------------------------------------------- #

def eta_squared_oneway(df: pd.DataFrame, variable: str, cluster_col: str = CLUSTER_COL) -> float:
    """
    Eta-carre issu d'une ANOVA a un facteur (equivalent a l'option
    "Effect Size" de PROC GLM en SAS), utilise dans l'article pour
    quantifier l'ampleur des differences a 3 groupes.
    """
    sub = df[[variable, cluster_col]].dropna()
    grand_mean = sub[variable].mean()
    ss_total = ((sub[variable] - grand_mean) ** 2).sum()
    ss_between = sub.groupby(cluster_col)[variable].apply(
        lambda g: len(g) * (g.mean() - grand_mean) ** 2
    ).sum()
    return ss_between / ss_total if ss_total > 0 else np.nan


def compare_continuous_global(df: pd.DataFrame, variables: Iterable[str],
                               cluster_col: str = CLUSTER_COL) -> pd.DataFrame:
    """
    Comparaison a 3 groupes des variables continues :
      - test de Kruskal-Wallis (equivalent Wilcoxon generalise a k groupes,
        comme utilise dans l'article via PROC NPAR1WAY) -> p-value
      - eta-carre (PROC GLM Effect Size) -> ampleur de l'effet
    """
    rows = []
    variables = list(variables)
    for i, var in enumerate(variables, 1):
        t0 = time.time()
        sub = df[[var, cluster_col]].dropna()
        groups = [g[var].to_numpy() for _, g in sub.groupby(cluster_col)]
        if len(groups) < 2 or any(len(g) < 1 for g in groups):
            rows.append({"variable": var, "kruskal_p": np.nan, "eta_sq": np.nan})
            print(f"    [{i}/{len(variables)}] {var} : groupe(s) vide(s), ignoré ({time.time()-t0:.1f}s)")
            continue
        stat, p = stats.kruskal(*groups)
        eta2 = eta_squared_oneway(df, var, cluster_col)
        rows.append({
            "variable": var,
            "kruskal_p": p,
            "eta_sq": eta2,
            "significant_bonferroni": p < ALPHA_BONFERRONI,
        })
        print(f"    [{i}/{len(variables)}] {var} : p={p:.4g}, eta²={eta2:.3g} ({time.time()-t0:.1f}s)")
    return pd.DataFrame(rows)


def compare_categorical_global(df: pd.DataFrame, variables: Iterable[str],
                                cluster_col: str = CLUSTER_COL) -> pd.DataFrame:
    """
    Comparaison a 3 groupes des variables categorielles par test du Chi2
    d'independance (Table 1, colonnes categorielles : sexe, statut marital,
    diagnostic, traitements, etc.).
    """
    rows = []
    variables = list(variables)
    for i, var in enumerate(variables, 1):
        t0 = time.time()
        sub = df[[var, cluster_col]].dropna()
        table = pd.crosstab(sub[var], sub[cluster_col])
        try:
            chi2, p, dof, _ = stats.chi2_contingency(table) if hasattr(stats, "chi2_contingency") else stats.chi2_contingency(table)
        except Exception as exc:
            chi2, p, dof = np.nan, np.nan, np.nan
            print(f"    [{i}/{len(variables)}] {var} : NON ESTIMABLE ({exc}) ({time.time()-t0:.1f}s)")
        else:
            print(f"    [{i}/{len(variables)}] {var} : p={p:.4g} ({time.time()-t0:.1f}s)")
        rows.append({
            "variable": var,
            "chi2": chi2,
            "dof": dof,
            "p_value": p,
            "significant_bonferroni": (p < ALPHA_BONFERRONI) if p == p else False,
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 4. Comparaisons post-hoc deux-a-deux (ex. cluster 2 vs cluster 3)
# --------------------------------------------------------------------------- #

def cohens_d(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """
    Cohen's d (difference standardisee des moyennes) avec IC95%
    (approximation de Hedges & Olkin), comme rapporte dans le texte
    (ex. "sleep efficiency (ES: 0.39; 95% CI: 0.14-0.64)").
    """
    n1, n2 = len(x), len(y)
    m1, m2 = np.mean(x), np.mean(y)
    s1, s2 = np.std(x, ddof=1), np.std(y, ddof=1)
    pooled_sd = np.sqrt(((n1 - 1) * s1 ** 2 + (n2 - 1) * s2 ** 2) / (n1 + n2 - 2))
    d = (m1 - m2) / pooled_sd if pooled_sd > 0 else np.nan

    se_d = np.sqrt((n1 + n2) / (n1 * n2) + (d ** 2) / (2 * (n1 + n2 - 2)))
    ci_low, ci_high = d - 1.96 * se_d, d + 1.96 * se_d
    return d, ci_low, ci_high


def pairwise_continuous(df: pd.DataFrame, variables: Iterable[str],
                         pair: tuple[int, int] = PAIR_FOR_POSTHOC,
                         cluster_col: str = CLUSTER_COL) -> pd.DataFrame:
    """
    Comparaisons post-hoc deux-a-deux (par defaut cluster 2 vs cluster 3,
    comme dans les Tableaux 1 et 2) pour les variables continues :
    test de Mann-Whitney (Wilcoxon rank-sum) + Cohen's d et IC95%.
    """
    g1, g2 = pair
    rows = []
    variables = list(variables)
    for i, var in enumerate(variables, 1):
        t0 = time.time()
        sub = df[[var, cluster_col]].dropna()
        x = sub.loc[sub[cluster_col] == g1, var].to_numpy()
        y = sub.loc[sub[cluster_col] == g2, var].to_numpy()
        if len(x) < 2 or len(y) < 2:
            rows.append({"variable": var, "mannwhitney_p": np.nan, "cohens_d": np.nan})
            print(f"    [{i}/{len(variables)}] {var} : effectif insuffisant, ignoré ({time.time()-t0:.1f}s)")
            continue
        stat, p = stats.mannwhitneyu(x, y, alternative="two-sided")
        d, ci_lo, ci_hi = cohens_d(x, y)
        rows.append({
            "variable": var,
            "mannwhitney_p": p,
            "cohens_d": d,
            "d_CI_low": ci_lo,
            "d_CI_high": ci_hi,
            "significant_bonferroni": p < ALPHA_BONFERRONI,
        })
        print(f"    [{i}/{len(variables)}] {var} : p={p:.4g}, d={d:.3g} ({time.time()-t0:.1f}s)")
    return pd.DataFrame(rows)


def pairwise_categorical(df: pd.DataFrame, variables: Iterable[str],
                          pair: tuple[int, int] = PAIR_FOR_POSTHOC,
                          cluster_col: str = CLUSTER_COL) -> pd.DataFrame:
    """Comparaisons post-hoc deux-a-deux pour les variables categorielles (Chi2)."""
    g1, g2 = pair
    rows = []
    variables = list(variables)
    for i, var in enumerate(variables, 1):
        t0 = time.time()
        sub = df[df[cluster_col].isin([g1, g2])][[var, cluster_col]].dropna()
        table = pd.crosstab(sub[var], sub[cluster_col])
        try:
            chi2, p, dof, _ = stats.chi2_contingency(table)
        except Exception as exc:
            chi2, p, dof = np.nan, np.nan, np.nan
            print(f"    [{i}/{len(variables)}] {var} : NON ESTIMABLE ({exc}) ({time.time()-t0:.1f}s)")
        else:
            print(f"    [{i}/{len(variables)}] {var} : p={p:.4g} ({time.time()-t0:.1f}s)")
        rows.append({
            "variable": var,
            "chi2": chi2,
            "dof": dof,
            "p_value": p,
            "significant_bonferroni": (p < ALPHA_BONFERRONI) if p == p else False,
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 5. Pipeline complet
# --------------------------------------------------------------------------- #

@dataclass
class ClusterAnalysisResults:
    criteria: pd.DataFrame
    cluster_description: pd.DataFrame
    demo_categorical_global: pd.DataFrame
    demo_continuous_global: pd.DataFrame
    psqi_global: pd.DataFrame
    fast_global: pd.DataFrame
    demo_categorical_pairwise: pd.DataFrame
    demo_continuous_pairwise: pd.DataFrame
    psqi_pairwise: pd.DataFrame
    fast_pairwise: pd.DataFrame
    df_with_clusters: pd.DataFrame = field(repr=False)


def run_full_analysis(df: pd.DataFrame, n_clusters: int = N_CLUSTERS_FINAL) -> ClusterAnalysisResults:
    """Enchaine toutes les etapes decrites dans l'article."""
    t_start = time.time()

    def _step(msg):
        print(f"\n[{time.time()-t_start:6.1f}s] {msg}")

    _step("1/6 Classification ascendante hierarchique (Ward)...")
    X, Z, kept_index = build_linkage(df, CLUSTER_VARS, standardize_vars=True)

    _step(f"2/6 Criteres de choix du nombre de clusters (k={list(K_RANGE)})...")
    criteria = cluster_selection_criteria(X, Z, K_RANGE)

    _step(f"3/6 Assignation des {n_clusters} clusters + description...")
    df_c = assign_clusters(df, Z, kept_index, n_clusters=n_clusters)
    desc = describe_clusters(df_c, CLUSTER_VARS)

    _step(f"4/6 Comparaisons globales (3 clusters) - categorielles ({len(CATEGORICAL_VARS)} var.)...")
    demo_cat_global = compare_categorical_global(df_c, CATEGORICAL_VARS)
    _step(f"4b/6 Comparaisons globales - continues socio-demo ({len(CONTINUOUS_VARS)} var.)...")
    demo_cont_global = compare_continuous_global(df_c, CONTINUOUS_VARS)
    _step(f"4c/6 Comparaisons globales - composantes PSQI ({len(PSQI_COMPONENTS)} var.)...")
    psqi_global = compare_continuous_global(df_c, PSQI_COMPONENTS)
    _step(f"4d/6 Comparaisons globales - composantes FAST ({len(FAST_COMPONENTS)} var.)...")
    fast_global = compare_continuous_global(df_c, FAST_COMPONENTS)

    _step(f"5/6 Post-hoc cluster {PAIR_FOR_POSTHOC[0]} vs {PAIR_FOR_POSTHOC[1]} - categorielles...")
    demo_cat_pw = pairwise_categorical(df_c, CATEGORICAL_VARS)
    _step("5b/6 Post-hoc - continues socio-demo...")
    demo_cont_pw = pairwise_continuous(df_c, CONTINUOUS_VARS)
    _step("5c/6 Post-hoc - composantes PSQI...")
    psqi_pw = pairwise_continuous(df_c, PSQI_COMPONENTS)
    _step("5d/6 Post-hoc - composantes FAST...")
    fast_pw = pairwise_continuous(df_c, FAST_COMPONENTS)

    _step(f"6/6 Termine (temps total: {time.time()-t_start:.1f}s)")

    return ClusterAnalysisResults(
        criteria=criteria,
        cluster_description=desc,
        demo_categorical_global=demo_cat_global,
        demo_continuous_global=demo_cont_global,
        psqi_global=psqi_global,
        fast_global=fast_global,
        demo_categorical_pairwise=demo_cat_pw,
        demo_continuous_pairwise=demo_cont_pw,
        psqi_pairwise=psqi_pw,
        fast_pairwise=fast_pw,
        df_with_clusters=df_c,
    )


# --------------------------------------------------------------------------- #
# 6. Exemple d'utilisation (a adapter avec vos vraies donnees)
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print(
            "Usage : python etain_2017_cluster_analysis.py chemin/vers/export_BP.csv\n\n"
            "Le fichier CSV doit contenir les colonnes brutes de l'extraction BP\n"
            "(sex, age, arm, bmi, madrs_, ymrs_, agedebutpremier_episode,\n"
            "nboccur_hospitalisation, psqi_, psqi11..17, fast_, fast25..30,\n"
            "edulevel, isf05, isf09, et les 7 items mathys21..mathys27).\n"
            "prepare_bp_dataframe() se charge du renommage et de la derivation\n"
            "du proxy MAThyS-ER, du niveau d'education et de l'antecedent\n"
            "suicidaire."
        )
        sys.exit(0)

    print(f"Chargement de {sys.argv[1]}...")
    t_load = time.time()
    raw_data = pd.read_csv(sys.argv[1], encoding="utf-8-sig", low_memory=False)
    # BP_processed.csv-style files carry a metadata/type row at index 0
    # ("continue"/"cat"/"ord" per column) before the real patient data -
    # drop it if present, otherwise numeric columns end up as a mix of that
    # label string and real numbers and downstream numeric ops blow up.
    if len(raw_data) and raw_data.iloc[0].astype(str).str.strip().isin(
        ["continue", "cat", "ord", "heure", ""]
    ).mean() > 0.5:
        raw_data = raw_data.iloc[1:].reset_index(drop=True)
        # pd.read_csv already fixed every mixed-content column's dtype to
        # object (string) because of that type row sharing the same read;
        # dropping the row doesn't undo that - columns must be re-coerced to
        # numeric explicitly. A blanket pd.to_numeric on every column would
        # also wipe out genuinely textual columns though (e.g. sex/arm/
        # isf05/isf09 hold text labels in BP_processed_raw.csv, not
        # BP_processed.csv's integer codes) - so each column is only
        # replaced by its numeric version when that doesn't destroy most of
        # its non-null values.
        for col in raw_data.columns:
            s = raw_data[col]
            n_before = s.notna().sum()
            if n_before == 0:
                continue
            coerced = pd.to_numeric(s, errors="coerce")
            if coerced.notna().sum() >= 0.9 * n_before:
                raw_data[col] = coerced
    print(f"  {len(raw_data)} lignes chargées ({time.time()-t_load:.1f}s)")

    data = prepare_bp_dataframe(raw_data)
    results = run_full_analysis(data)

    print("\n=== Criteres de choix du nombre de clusters ===")
    print(results.criteria)

    print(f"\n=== Description des {N_CLUSTERS_FINAL} clusters retenus (ER / PSQI) ===")
    print(results.cluster_description)

    print("\n=== Comparaisons globales (3 clusters) - variables categorielles ===")
    print(results.demo_categorical_global)

    print("\n=== Comparaisons globales (3 clusters) - variables continues ===")
    print(results.demo_continuous_global)

    print("\n=== Comparaisons globales - composantes PSQI ===")
    print(results.psqi_global)

    print("\n=== Comparaisons globales - composantes FAST ===")
    print(results.fast_global)

    print(f"\n=== Post-hoc cluster {PAIR_FOR_POSTHOC[0]} vs cluster {PAIR_FOR_POSTHOC[1]} - PSQI ===")
    print(results.psqi_pairwise)

    print(f"\n=== Post-hoc cluster {PAIR_FOR_POSTHOC[0]} vs cluster {PAIR_FOR_POSTHOC[1]} - FAST ===")
    print(results.fast_pairwise)