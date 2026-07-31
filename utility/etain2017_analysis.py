"""
Reproduction de la methode statistique de :
Etain B, Godin O, Boudebesse C, et al. "Sleep quality and emotional
reactivity cluster in bipolar disorders and impact on functioning."
European Psychiatry 2017;45:190-197.

Ce script ne contient PAS de donnees : il fournit le pipeline d'analyse tel
que decrit dans la section "2.3 Statistics" de l'article, a brancher sur un
DataFrame pandas contenant une ligne par patient (reel ou synthetique).

USAGE PREVU (benchmark qualite de donnees synthetiques) : faire tourner ce
pipeline sur des donnees synthetiques imitant la cohorte FACE-BD, et
comparer via build_replication_log() les clusters/comparaisons obtenus a
ceux publies. Objectif : verifier le SENS et l'ordre de grandeur des
resultats cles, pas des p-values identiques au chiffre pres.

Etapes reproduites :
1. Classification ascendante hierarchique (methode de Ward, distance
   euclidienne au carre) sur 2 variables : le score de reactivite
   emotionnelle du MAThyS (mathys_er_proxy, cf. bloc ADAPTATION) et le
   score total du PSQI (psqi_total).
2. Determination du nombre optimal de clusters par inspection du
   dendrogramme et par des criteres statistiques : pseudo-F (equivalent au
   Calinski-Harabasz index), pseudo-T2 (Duda-Hart, calcule a chaque fusion)
   et score de silhouette. Le "cubic clustering criterion" (CCC) de SAS
   n'a pas d'equivalent direct en Python et n'est donc pas reproduit ;
   pseudo-F et pseudo-T2 remplissent le meme role de guide pour choisir k.
3. RELABELING CANONIQUE DES CLUSTERS (etape ajoutee, cf. section "0bis
   CORRECTIONS" ci-dessous) : scipy.fcluster attribue des labels 1..k
   arbitraires qui NE correspondent PAS necessairement a "cluster 1 =
   normal / cluster 2 = hypo-ER / cluster 3 = hyper-ER" de l'article. Ce
   script relabelle donc les clusters obtenus selon leur PROFIL clinique
   (le moins perturbe sur le sommeil -> label 1, puis le moins/le plus
   reactif parmi les deux clusters a sommeil perturbe -> labels 2/3) AVANT
   toute description ou comparaison, pour que "cluster 2 vs cluster 3"
   compare bien les memes groupes que dans l'article.
4. Description des clusters (moyenne/DS/mediane des variables de
   clustering par cluster canonique), reproduisant le paragraphe 3.2.
5. Comparaisons globales entre les 3 clusters :
     - variables categorielles -> test du Chi2
     - variables continues -> test de Kruskal-Wallis + eta-carre (PROC GLM
       Effect Size)
   avec un seuil de signification fixe a P < 0.0001 (comme dans l'article).
6. Comparaisons post-hoc deux-a-deux (cluster 2 vs cluster 3, comme dans
   les Tableaux 1 et 2) :
     - variables categorielles -> test du Chi2
     - variables continues -> test de Mann-Whitney + Cohen's d (IC95%)
7. build_replication_log() : compare les resultats obtenus a une liste de
   benchmarks extraits litteralement des Tableaux 1-2 et du texte de
   l'article, et produit un rapport texte indiquant, pour chaque
   benchmark, s'il est reproductible avec les variables disponibles, et si
   oui, si le signal va dans le meme sens / est significatif / diverge.

------------------------------------------------------------------------------
0bis. CORRECTIONS apportees a la version precedente de ce script
------------------------------------------------------------------------------
1. RELABELING CANONIQUE DES CLUSTERS (correction majeure) : la version
   precedente comparait directement fcluster label "2" vs label "3"
   (PAIR_FOR_POSTHOC = (2, 3)) en supposant que ces labels correspondaient
   deja a "hypo-ER/sommeil perturbe" et "hyper-ER/sommeil perturbe". Rien
   ne garantit cela : les labels de scipy.fcluster suivent l'ordre interne
   de la matrice de liaison, pas un ordre clinique. canonicalize_clusters()
   corrige ceci en reassignant les labels a partir du PROFIL des clusters
   (PSQI le plus bas -> 1 ; parmi les 2 restants, ER le plus bas -> 2, ER
   le plus haut -> 3), pour que les comparaisons post-hoc portent
   effectivement sur les bons groupes.
2. GARDE-FOU SUR L'ECHELLE D'EDULEVEL : high_education_level était derive
   d'un seuil de 13 (annees d'etudes, seuil "baccalaureat"), une hypothese
   non verifiee sur l'echelle reelle de "edulevel" dans l'extraction BP. Si
   "edulevel" s'avere etre une categorie ordinale (ex. 1-4) plutot qu'un
   nombre d'annees, ce seuil ne veut plus rien dire (toujours vrai ou
   toujours faux). prepare_bp_dataframe() detecte maintenant ce cas
   (max observe < seuil) et met high_education_level a NaN partout avec un
   avertissement explicite, plutot que de produire silencieusement une
   variable trompeuse.
3. Ajout du journal de replication (build_replication_log), absent de la
   version precedente.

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
      utilisees comme reference ABSOLUE ici -> le journal de replication ne
      verifie que l'ORDRE relatif (hypo-ER < normal < hyper-ER), pas les
      valeurs elles-memes.
    - le score PSQI total, en revanche, EST le meme instrument que celui de
      l'article (pas de proxy) : ses moyennes de clusters SONT directement
      comparables aux valeurs publiees (3.85 / 9.92 / 8.65) -> verifie
      quantitativement dans le journal de replication.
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
# CORRECTION : la ligne ci-dessus etait un filtre general qui, sans la ligne
# suivante, supprimait AUSSI les warnings.warn() diagnostiques emis par ce
# script lui-meme (garde-fou edulevel, patients exclus du clustering,
# modele non estimable...) - ils ne s'affichaient jamais. On force donc les
# UserWarning (categorie par defaut de warnings.warn) a toujours s'afficher,
# tout en laissant le bruit des librairies (convergence, etc.) filtre.
warnings.filterwarnings("always", category=UserWarning)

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
                              # -> labels CANONIQUES (voir canonicalize_clusters),
                              # pas les labels bruts de scipy.fcluster.

# Seuil (en annees d'etudes) utilise pour deriver high_education_level a
# partir de edulevel (suppose continu). Le baccalaureat correspondant a
# ~13 annees de scolarite en France, on retient ce seuil par defaut.
# ATTENTION : voir le garde-fou dans prepare_bp_dataframe() - ce seuil n'a
# de sens QUE si edulevel est bien exprime en annees d'etudes.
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
      - high_education_level : edulevel >= HIGH_EDUCATION_YEARS_THRESHOLD,
        SAUF si edulevel ne ressemble pas a une echelle en annees (voir
        garde-fou ci-dessous).
      - suicide_attempt_history : a partir de isf05 (tentative de suicide,
        0/1) et isf09 (tentative grave / reanimation, 0/1) -> 1 si l'un des
        deux est positif.
    """
    df = raw.rename(columns=BP_RAW_TO_CANONICAL).copy()

    # --- Proxy MAThyS-ER (somme des items ordinaux disponibles) ---
    mathys_cols = [c for c in MATHYS_ITEMS if c in raw.columns]
    if mathys_cols:
        mathys_num = raw[mathys_cols].apply(pd.to_numeric, errors="coerce")
        mathys_num = mathys_num.where(mathys_num != -1, np.nan)
        df["mathys_er_proxy"] = mathys_num.sum(axis=1, min_count=1)
    else:
        df["mathys_er_proxy"] = np.nan

    # --- Niveau d'education haut/bas ---
    # GARDE-FOU : HIGH_EDUCATION_YEARS_THRESHOLD (=13) n'a de sens que si
    # edulevel est exprime en annees d'etudes. Si la plus grande valeur
    # observee dans les donnees est deja < seuil, edulevel est presque
    # certainement une categorie ordinale (ex. 1-4) et non un nombre
    # d'annees : dans ce cas on NE DERIVE PAS high_education_level (colonne
    # absente/NaN) plutot que de produire silencieusement une variable
    # toujours fausse. A verifier manuellement contre le codebook BP dans
    # tous les cas.
    if "edulevel" in raw.columns:
        edu = pd.to_numeric(raw["edulevel"], errors="coerce")
        edu = edu.where(edu != -1, np.nan)
        if edu.notna().sum() > 0 and edu.max() < HIGH_EDUCATION_YEARS_THRESHOLD:
            warnings.warn(
                f"'edulevel' a une valeur max observee ({edu.max():.0f}) inferieure au "
                f"seuil HIGH_EDUCATION_YEARS_THRESHOLD={HIGH_EDUCATION_YEARS_THRESHOLD} : "
                "cette variable ressemble a une categorie ordinale, PAS a un nombre "
                "d'annees d'etudes. high_education_level n'est PAS derivee (mise a NaN) "
                "pour eviter une variable trompeuse. Verifiez l'echelle reelle de "
                "'edulevel' contre le codebook BP avant de re-activer ce calcul.",
                stacklevel=2,
            )
            df["high_education_level"] = np.nan
        else:
            df["high_education_level"] = (edu >= HIGH_EDUCATION_YEARS_THRESHOLD).astype("Int64")

    # --- Antecedent de tentative de suicide (tout type) ---
    isf05 = _isf_label(raw.get("isf05"), {0: "non", 1: "oui"})
    isf09 = _isf_label(raw.get("isf09"), {0: "ne sais pas", 1: "non", 2: "oui"})
    df["suicide_attempt_history"] = ((isf05 == "oui") | (isf09 == "oui")).astype("Int64")

    return df


# --------------------------------------------------------------------------- #
# 1. Classification hierarchique (Ward, distance euclidienne)
# --------------------------------------------------------------------------- #

def build_linkage(df: pd.DataFrame, variables: Sequence[str] = CLUSTER_VARS,
                   standardize_vars: bool = True) -> tuple[np.ndarray, np.ndarray, pd.Index]:
    """
    Construit la matrice de liaison hierarchique (Ward, distance
    euclidienne au carre), qui reproduit PROC CLUSTER METHOD=WARD en SAS.

    NB sur `standardize_vars` : l'article ne precise pas explicitement si
    les 2 variables de clustering (ER, PSQI - echelles et variances
    differentes) ont ete standardisees avant le calcul des distances (SAS
    PROC CLUSTER ne standardise PAS par defaut, il faut l'option STD
    explicite). standardize_vars=True (defaut ici) est un choix
    methodologique deliberement documente, pas une certitude tiree de
    l'article : si tes clusters different fortement de ceux publies,
    RE-TESTE avec standardize_vars=False, la standardisation peut a elle
    seule changer la composition des clusters de facon importante quand
    les 2 variables ont des echelles tres differentes.

    Gestion des valeurs manquantes : scipy.cluster.hierarchy.linkage ne
    tolere aucun NaN. Les patients avec une valeur manquante sur au moins
    une des variables de clustering sont exclus du clustering lui-meme
    (suppression casewise) ; ils recoivent CLUSTER_COL = NaN.

    Retourne (X, Z, kept_index).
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
    """
    merged_pairs = set()
    for new_lab in np.unique(labels_k_minus_1):
        old_labels_in_new = set(labels_k[labels_k_minus_1 == new_lab])
        if len(old_labels_in_new) > 1:
            merged_pairs.update(itertools.combinations(sorted(old_labels_in_new), 2))
    if not merged_pairs:
        return np.nan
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
    dendrogramme, comme dans l'article - AUCUN de ces criteres ne "decide"
    k=3 tout seul, l'article lui-meme s'appuie sur une inspection visuelle
    en plus des criteres chiffres).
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
    Ajoute au DataFrame la colonne CLUSTER_COL avec les labels BRUTS de
    scipy.fcluster (1..n_clusters, ordre arbitraire - voir
    canonicalize_clusters() pour le relabeling clinique).
    """
    out = df.copy()
    out[CLUSTER_COL] = np.nan
    out.loc[kept_index, CLUSTER_COL] = fcluster(Z, n_clusters, criterion="maxclust")
    return out


def canonicalize_clusters(
    df: pd.DataFrame,
    er_var: str = "mathys_er_proxy",
    sq_var: str = "psqi_total",
    cluster_col: str = CLUSTER_COL,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    CORRECTION PRINCIPALE de ce script : relabelle les clusters bruts de
    scipy.fcluster (labels arbitraires) selon leur PROFIL clinique, pour
    que les labels 1/2/3 correspondent aux memes groupes que dans
    l'article :
        1 = "normal"   : cluster ayant la PSQI moyenne la plus basse
        2 = "hypo-ER"  : parmi les 2 clusters restants (sommeil perturbe),
                         celui dont l'ER moyen est le plus bas
        3 = "hyper-ER" : celui dont l'ER moyen est le plus haut

    Ne fonctionne que si n_clusters == 3 (le cas etudie par l'article et
    utilise par ce pipeline) ; sinon renvoie le df tel quel avec un
    avertissement (le concept "normal/hypo/hyper" n'a de sens qu'a 3
    clusters).

    Retourne (df relabele, table de correspondance label_brut -> label
    canonique avec les moyennes utilisees pour la decision, a inspecter
    pour verifier que le relabeling est plausible sur tes donnees).
    """
    out = df.copy()
    raw_labels = sorted(out[cluster_col].dropna().unique())

    if len(raw_labels) != 3:
        warnings.warn(
            f"canonicalize_clusters() attend exactement 3 clusters, "
            f"{len(raw_labels)} trouve(s) - relabeling non applique.",
            stacklevel=2,
        )
        return out, pd.DataFrame()

    profile = out.groupby(cluster_col)[[sq_var, er_var]].mean()
    profile["n"] = out.groupby(cluster_col).size()

    normal_label = profile[sq_var].idxmin()
    remaining = [lab for lab in raw_labels if lab != normal_label]
    hypo_label = min(remaining, key=lambda lab: profile.loc[lab, er_var])
    hyper_label = max(remaining, key=lambda lab: profile.loc[lab, er_var])

    mapping = {normal_label: 1, hypo_label: 2, hyper_label: 3}
    out[cluster_col] = out[cluster_col].map(mapping).astype("Int64")

    mapping_table = profile.copy()
    mapping_table["canonical_label"] = [mapping[lab] for lab in mapping_table.index]
    mapping_table = mapping_table.rename_axis("raw_label").reset_index()
    mapping_table = mapping_table.sort_values("canonical_label").reset_index(drop=True)

    return out, mapping_table


def describe_clusters(df: pd.DataFrame, variables: Sequence[str] = CLUSTER_VARS) -> pd.DataFrame:
    """
    Moyenne, DS, mediane, min-max des variables de clustering par cluster
    CANONIQUE (reproduit la description des clusters au paragraphe 3.2 /
    Table 1). A appeler APRES canonicalize_clusters().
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
      - test de Kruskal-Wallis -> p-value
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
    d'independance (Table 1).
    """
    rows = []
    variables = list(variables)
    for i, var in enumerate(variables, 1):
        t0 = time.time()
        sub = df[[var, cluster_col]].dropna()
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
# 4. Comparaisons post-hoc deux-a-deux (cluster 2 vs cluster 3, CANONIQUES)
# --------------------------------------------------------------------------- #

def cohens_d(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """
    Cohen's d (difference standardisee des moyennes) avec IC95%
    (approximation de Hedges & Olkin), comme rapporte dans le texte
    (ex. "sleep efficiency (ES: 0.39; 95% CI: 0.14-0.64)").

    Convention de signe : d = (mean(x) - mean(y)) / SD poolee, ou x = premier
    groupe de `pair` (ex. cluster 2) et y = second groupe (ex. cluster 3).
    d > 0 signifie donc "premier groupe > second groupe".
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
    Comparaisons post-hoc deux-a-deux (par defaut cluster 2 vs cluster 3
    CANONIQUES, comme dans les Tableaux 1 et 2) pour les variables
    continues : test de Mann-Whitney (Wilcoxon rank-sum) + Cohen's d et
    IC95%.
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
    cluster_mapping: pd.DataFrame
    cluster_description: pd.DataFrame
    demo_categorical_global: pd.DataFrame
    demo_continuous_global: pd.DataFrame
    psqi_global: pd.DataFrame
    fast_global: pd.DataFrame
    demo_categorical_pairwise: pd.DataFrame
    demo_continuous_pairwise: pd.DataFrame
    psqi_pairwise: pd.DataFrame
    fast_pairwise: pd.DataFrame
    replication_log: str
    df_with_clusters: pd.DataFrame = field(repr=False)


def run_full_analysis(df: pd.DataFrame, n_clusters: int = N_CLUSTERS_FINAL) -> ClusterAnalysisResults:
    """Enchaine toutes les etapes decrites dans l'article, y compris le
    relabeling canonique des clusters et le journal de replication."""
    t_start = time.time()

    def _step(msg):
        print(f"\n[{time.time()-t_start:6.1f}s] {msg}")

    _step("1/7 Classification ascendante hierarchique (Ward)...")
    X, Z, kept_index = build_linkage(df, CLUSTER_VARS, standardize_vars=True)

    _step(f"2/7 Criteres de choix du nombre de clusters (k={list(K_RANGE)})...")
    criteria = cluster_selection_criteria(X, Z, K_RANGE)

    _step(f"3/7 Assignation des {n_clusters} clusters + relabeling canonique...")
    df_c = assign_clusters(df, Z, kept_index, n_clusters=n_clusters)
    if n_clusters == 3:
        df_c, cluster_mapping = canonicalize_clusters(df_c)
        if not cluster_mapping.empty:
            print("    Correspondance label brut -> label canonique :")
            print(cluster_mapping.to_string(index=False))
    else:
        cluster_mapping = pd.DataFrame()
        warnings.warn(
            "n_clusters != 3 : relabeling canonique non applique, "
            "PAIR_FOR_POSTHOC=(2,3) peut ne pas correspondre a une "
            "comparaison cliniquement sensee.",
            stacklevel=2,
        )
    desc = describe_clusters(df_c, CLUSTER_VARS)

    _step(f"4/7 Comparaisons globales (3 clusters) - categorielles ({len(CATEGORICAL_VARS)} var.)...")
    demo_cat_global = compare_categorical_global(df_c, CATEGORICAL_VARS)
    _step(f"4b/7 Comparaisons globales - continues socio-demo ({len(CONTINUOUS_VARS)} var.)...")
    demo_cont_global = compare_continuous_global(df_c, CONTINUOUS_VARS)
    _step(f"4c/7 Comparaisons globales - composantes PSQI ({len(PSQI_COMPONENTS)} var.)...")
    psqi_global = compare_continuous_global(df_c, PSQI_COMPONENTS)
    _step(f"4d/7 Comparaisons globales - composantes FAST ({len(FAST_COMPONENTS)} var.)...")
    fast_global = compare_continuous_global(df_c, FAST_COMPONENTS)

    _step(f"5/7 Post-hoc cluster {PAIR_FOR_POSTHOC[0]} vs {PAIR_FOR_POSTHOC[1]} - categorielles...")
    demo_cat_pw = pairwise_categorical(df_c, CATEGORICAL_VARS)
    _step("5b/7 Post-hoc - continues socio-demo...")
    demo_cont_pw = pairwise_continuous(df_c, CONTINUOUS_VARS)
    _step("5c/7 Post-hoc - composantes PSQI...")
    psqi_pw = pairwise_continuous(df_c, PSQI_COMPONENTS)
    _step("5d/7 Post-hoc - composantes FAST...")
    fast_pw = pairwise_continuous(df_c, FAST_COMPONENTS)

    _step("6/7 Description des clusters canoniques...")
    print(desc)

    _step("7/7 Construction du journal de replication...")
    results = ClusterAnalysisResults(
        criteria=criteria,
        cluster_mapping=cluster_mapping,
        cluster_description=desc,
        demo_categorical_global=demo_cat_global,
        demo_continuous_global=demo_cont_global,
        psqi_global=psqi_global,
        fast_global=fast_global,
        demo_categorical_pairwise=demo_cat_pw,
        demo_continuous_pairwise=demo_cont_pw,
        psqi_pairwise=psqi_pw,
        fast_pairwise=fast_pw,
        replication_log="",
        df_with_clusters=df_c,
    )
    results.replication_log = build_replication_log(df_c, results)

    print(f"\n[{time.time()-t_start:6.1f}s] Termine (temps total: {time.time()-t_start:.1f}s)")
    return results


# --------------------------------------------------------------------------- #
# 6. Journal de replication : comparaison aux benchmarks publies
# --------------------------------------------------------------------------- #

@dataclass
class ReplicationTarget:
    id: str
    section: str                 # ref. table/texte de l'article
    variable: str                 # nom canonique dans ce script
    kind: str                     # "categorical" ou "continuous"
    requires: list
    global_p_benchmark: Optional[float]
    global_expected: object        # True / "trend" / False
    pair_p_benchmark: Optional[float]
    pair_expected: object          # True / "trend" / False
    note: str
    effect_benchmark: Optional[float] = None   # eta2 (global) ou d (pairwise, 2 vs 3)


# Benchmarks extraits litteralement des Tables 1 et 2 et du texte des
# Resultats (section 3) de l'article.
REPLICATION_TARGETS = [
    # --- Table 1 : sociodemo / clinique ---
    ReplicationTarget("demo_age", "Table 1", "age", "continuous", ["age"],
                       0.09, False, 0.37, False,
                       "Pas de difference d'age attendue entre les 3 clusters ni entre C2/C3."),
    ReplicationTarget("demo_sex", "Table 1", "sex", "categorical", ["sex"],
                       0.12, False, 0.86, False,
                       "Pas de difference de sexe attendue."),
    ReplicationTarget("demo_education", "Table 1", "high_education_level", "categorical",
                       ["high_education_level"], 0.01, "trend", 0.26, False,
                       "C1 (87.5%) niveau d'etude eleve plus frequent que C2 (74.5%) et C3 "
                       "(80.9%) ; tendance globale, pas de difference C2/C3."),
    ReplicationTarget("demo_diagnosis", "Table 1", "bd_diagnosis", "categorical",
                       ["bd_diagnosis"], 0.003, "trend", 0.23, False,
                       "Plus de BD-II en C3 (45%) qu'en C1 (30%) ; pas de difference C2/C3."),
    ReplicationTarget("demo_madrs", "Table 1", "madrs_total", "continuous",
                       ["madrs_total"], 0.0001, True, 0.32, False,
                       "MADRS tres significativement different globalement (C1=3.73 < "
                       "C2=6.86 ~ C3=6.33), mais C2 et C3 NE different PAS entre eux (texte : "
                       "P=0.31)."),
    ReplicationTarget("demo_ymrs", "Table 1", "ymrs_total", "continuous",
                       ["ymrs_total"], 0.0001, True, 0.12, False,
                       "YMRS tres significativement different globalement (C1=1.38 < "
                       "C2=1.76 ~ C3=2.56), mais C2 et C3 NE different PAS entre eux (texte : "
                       "P=0.12)."),
    ReplicationTarget("demo_age_at_onset", "Table 1", "age_at_onset", "continuous",
                       ["age_at_onset"], 0.77, False, 0.52, False,
                       "Pas de difference attendue."),
    ReplicationTarget("demo_hospitalizations", "Table 1", "n_lifetime_hospitalizations",
                       "continuous", ["n_lifetime_hospitalizations"], 0.24, False, 0.13, False,
                       "Pas de difference attendue."),
    ReplicationTarget("demo_suicide_attempt", "Table 1", "suicide_attempt_history",
                       "categorical", ["suicide_attempt_history"], 0.002, "trend", 0.73, False,
                       "Tentatives de suicide plus frequentes en C2 (46.5%) et C3 (49.2%) "
                       "que C1 (32.4%) ; pas de difference C2/C3."),
    ReplicationTarget("demo_bmi", "Table 1", "bmi", "continuous", ["bmi"],
                       0.39, False, 0.70, False, "Pas de difference attendue."),
    ReplicationTarget("demo_marital_status", "Table 1", "marital_status", "categorical",
                       ["marital_status"], 0.01, "trend", 0.006, "trend",
                       "Variable ABSENTE de l'extraction BP -> non testable ici."),
    ReplicationTarget("demo_n_episodes", "Table 1", "n_lifetime_episodes", "continuous",
                       ["n_lifetime_episodes"], 0.77, False, 0.71, False,
                       "Variable ABSENTE de l'extraction BP -> non testable ici."),
    ReplicationTarget("demo_atypical_ap", "Table 1", "antipsychotic_atypical_use", "categorical",
                       ["antipsychotic_atypical_use"], 0.003, "trend", 0.0007, "trend",
                       "Plus frequent en C2 (47.5%) qu'en C3 (23.2%). Variable ABSENTE -> "
                       "non testable ici."),
    ReplicationTarget("demo_anxiolytics", "Table 1", "anxiolytic_hypnotic_use", "categorical",
                       ["anxiolytic_hypnotic_use"], 0.0001, True, 0.37, False,
                       "Tres frequent en C2/C3 vs C1 (13.7% vs 38.7%/45.5%). Variable "
                       "ABSENTE -> non testable ici."),
    ReplicationTarget("demo_antidepressants", "Table 1", "antidepressant_use", "categorical",
                       ["antidepressant_use"], 0.07, "trend", 0.04, "trend",
                       "Plus frequent en C3 (47.5%) qu'en C2 (32.5%). Variable ABSENTE -> "
                       "non testable ici."),
    ReplicationTarget("demo_n_medications", "Table 1", "n_medications", "continuous",
                       ["n_medications"], 0.001, "trend", 0.41, False,
                       "Variable ABSENTE de l'extraction BP -> non testable ici."),

    # --- PSQI components (section 3.3 / Fig. 1 / Suppl. Table 2) ---
    # Global : "significant differences between the three clusters for all
    # PSQI components" (pas de p exact rapporte dans le texte principal).
    ReplicationTarget("psqi_subjective_quality", "Fig.1 / Suppl. Table 2",
                       "psqi_subjective_quality", "continuous", ["psqi_subjective_quality"],
                       None, True, None, False,
                       "Difference globale significative attendue (texte : 'significant "
                       "differences ... for all PSQI components'). Post-hoc C2/C3 : NON "
                       "significatif attendu (seule l'efficacite du sommeil l'est, cf. texte)."),
    ReplicationTarget("psqi_latency", "Fig.1 / Suppl. Table 2", "psqi_latency", "continuous",
                       ["psqi_latency"], None, True, None, "trend",
                       "Global significatif attendu. Post-hoc C2 vs C3 : tendance seulement "
                       "(ES=0.29 [0.04;0.54], PAS significatif apres correction Bonferroni)."),
    ReplicationTarget("psqi_duration", "Fig.1 / Suppl. Table 2", "psqi_duration", "continuous",
                       ["psqi_duration"], None, True, None, False,
                       "Global significatif attendu ; post-hoc C2/C3 non significatif attendu."),
    ReplicationTarget("psqi_disturbances", "Fig.1 / Suppl. Table 2", "psqi_disturbances",
                       "continuous", ["psqi_disturbances"], None, True, None, False,
                       "Global significatif attendu ; post-hoc C2/C3 non significatif attendu."),
    ReplicationTarget("psqi_efficiency", "Fig.1 / Suppl. Table 2", "psqi_efficiency",
                       "continuous", ["psqi_efficiency"], None, True, None, True,
                       "Global significatif attendu. Post-hoc C2 vs C3 : SIGNIFICATIF apres "
                       "correction, C2 pire efficacite que C3 (ES=0.39 [0.14;0.64]).",
                       effect_benchmark=0.39),
    ReplicationTarget("psqi_medication_use", "Fig.1 / Suppl. Table 2", "psqi_medication_use",
                       "continuous", ["psqi_medication_use"], None, True, None, False,
                       "Global significatif attendu ; post-hoc C2/C3 non significatif attendu."),
    ReplicationTarget("psqi_daytime_dysfunction", "Fig.1 / Suppl. Table 2",
                       "psqi_daytime_dysfunction", "continuous", ["psqi_daytime_dysfunction"],
                       None, True, None, False,
                       "Global significatif attendu ; post-hoc C2/C3 non significatif attendu."),

    # --- Table 2 : FAST ---
    ReplicationTarget("fast_autonomy", "Table 2", "fast_autonomy", "continuous",
                       ["fast_autonomy"], 0.03, "trend", 0.88, False,
                       "Seul composant FAST a NE PAS rester significatif apres Bonferroni "
                       "au niveau global (texte : 'except for autonomy')."),
    ReplicationTarget("fast_occupational", "Table 2", "fast_occupational", "continuous",
                       ["fast_occupational"], 0.16, False, 0.70, False,
                       "Seul composant FAST non significatif meme au niveau nominal "
                       "(texte : 'except occupational functioning')."),
    ReplicationTarget("fast_cognitive", "Table 2", "fast_cognitive", "continuous",
                       ["fast_cognitive"], 0.0001, True, 0.80, False,
                       "Significatif globalement (eta2=0.04) ; pas de difference C2/C3.",
                       effect_benchmark=0.04),
    ReplicationTarget("fast_financial", "Table 2", "fast_financial", "continuous",
                       ["fast_financial"], 0.0001, True, 0.43, False,
                       "Significatif globalement (eta2=0.04) ; pas de difference C2/C3.",
                       effect_benchmark=0.04),
    ReplicationTarget("fast_interpersonal", "Table 2", "fast_interpersonal", "continuous",
                       ["fast_interpersonal"], 0.0001, True, 0.78, False,
                       "Significatif globalement (eta2=0.07, le plus eleve) ; pas de "
                       "difference C2/C3.", effect_benchmark=0.07),
    ReplicationTarget("fast_leisure", "Table 2", "fast_leisure", "continuous",
                       ["fast_leisure"], 0.0001, True, 0.82, False,
                       "Significatif globalement ; pas de difference C2/C3."),
    ReplicationTarget("fast_total", "Table 2", "fast_total", "continuous",
                       ["fast_total"], 0.0001, True, 0.93, False,
                       "Significatif globalement (eta2=0.07) ; pas de difference C2/C3 "
                       "(texte : 'clusters 2 and 3 did not differ significantly for the FAST "
                       "total score neither for the FAST components').", effect_benchmark=0.07),
]


def _p_status(observed_p: Optional[float], expected: object, benchmark_p: Optional[float]) -> str:
    """Classe le p obtenu vis-a-vis de l'attendu (True/"trend"/False)."""
    if observed_p is None or pd.isna(observed_p):
        return "NON TESTABLE (modele non estimable)"
    if expected is True:
        return "REPRODUIT (significatif, P<{:.1g})".format(ALPHA_BONFERRONI) if observed_p < ALPHA_BONFERRONI \
            else "NON REPRODUIT (non significatif alors qu'attendu tres significatif)"
    if expected == "trend":
        if observed_p < ALPHA_BONFERRONI:
            return "REPRODUIT ET RENFORCE (significatif au seuil strict, l'article n'y arrivait qu'en tendance)"
        elif observed_p < 0.05:
            return "COHERENT (tendance nominale, comme dans l'article - pas significatif au seuil strict 1e-4 ici non plus)"
        else:
            return "NON REPRODUIT (pas meme une tendance nominale ici)"
    # expected is False
    return "COHERENT (non significatif, comme attendu)" if observed_p >= ALPHA_BONFERRONI \
        else "DIVERGENT (significatif alors que l'article ne l'est pas)"


def build_replication_log(df: pd.DataFrame, results: "ClusterAnalysisResults") -> str:
    """
    Compare les resultats obtenus (results, tel que retourne par
    run_full_analysis) a la liste REPLICATION_TARGETS extraite de
    l'article, et produit un rapport texte en francais.
    """
    lines = []
    lines.append("=" * 78)
    lines.append("JOURNAL DE REPLICATION - Etain et al. 2017 (European Psychiatry)")
    lines.append("=" * 78)

    # --- 0. Correspondance des labels + verifications descriptives ---
    lines.append("\n--- 0. Relabeling canonique des clusters ---")
    if isinstance(results.cluster_mapping, pd.DataFrame) and not results.cluster_mapping.empty:
        lines.append(results.cluster_mapping.to_string(index=False))
        lines.append(
            "(canonical_label 1 = PSQI moyen le plus bas -> 'normal' ; 2 = ER proxy "
            "moyen le plus bas parmi les 2 clusters a sommeil perturbe -> 'hypo-ER' ; "
            "3 = ER proxy moyen le plus haut -> 'hyper-ER'. Verifie que ce mapping est "
            "plausible avant de lire la suite du journal : si les tailles de cluster ou "
            "les moyennes PSQI n'ont aucun sens clinique, le clustering lui-meme est "
            "probablement le probleme, pas les comparaisons qui suivent.)"
        )
    else:
        lines.append("Relabeling non applique (n_clusters != 3) - le reste du journal peut "
                      "ne pas correspondre aux bons groupes.")

    lines.append("\n--- 0bis. Tailles de cluster et PSQI moyen (a comparer directement, meme "
                 "instrument que l'article) ---")
    lines.append("Article : C1=54% (PSQI moy.=3.85), C2=22% (PSQI moy.=9.92), "
                 "C3=24% (PSQI moy.=8.65), N=533.")
    if CLUSTER_COL in df.columns:
        counts = df[CLUSTER_COL].value_counts()
        total = counts.sum()
        for lab, name in [(1, "C1 (normal)"), (2, "C2 (hypo-ER)"), (3, "C3 (hyper-ER)")]:
            n = int(counts.get(lab, 0))
            pct = 100 * n / total if total else float("nan")
            psqi_mean = df.loc[df[CLUSTER_COL] == lab, "psqi_total"].mean() if "psqi_total" in df.columns else float("nan")
            lines.append(f"    {name:<15}: n={n:<5} ({pct:5.1f}%)  PSQI moyen={psqi_mean:.2f}")

    lines.append("\n--- 0ter. Ordre relatif du proxy MAThyS-ER (PAS comparable en valeur "
                 "absolue au score original 0-40, seul l'ordre compte ici) ---")
    lines.append("Article (echelle 0-40) : C2 (16.5) < C1 (20.4) < C3 (27.6).")
    if "mathys_er_proxy" in df.columns and CLUSTER_COL in df.columns:
        er_means = df.groupby(CLUSTER_COL)["mathys_er_proxy"].mean()
        order_ok = er_means.get(2, np.nan) < er_means.get(1, np.nan) < er_means.get(3, np.nan)
        lines.append(f"    Ici : C2={er_means.get(2, float('nan')):.2f}  "
                     f"C1={er_means.get(1, float('nan')):.2f}  "
                     f"C3={er_means.get(3, float('nan')):.2f}  "
                     f"-> ordre attendu respecte : {'OUI' if order_ok else 'NON (a examiner)'}")

    # --- 1. Boucle sur les benchmarks ---
    lines.append("\n--- 1. Comparaison aux resultats publies (Tables 1-2 + texte) ---")

    global_tables = {
        "categorical": results.demo_categorical_global,
        "continuous_demo": results.demo_continuous_global,
        "continuous_psqi": results.psqi_global,
        "continuous_fast": results.fast_global,
    }
    pair_tables = {
        "categorical": results.demo_categorical_pairwise,
        "continuous_demo": results.demo_continuous_pairwise,
        "continuous_psqi": results.psqi_pairwise,
        "continuous_fast": results.fast_pairwise,
    }

    def _lookup(table: pd.DataFrame, var: str, col: str):
        if not isinstance(table, pd.DataFrame) or table.empty or "variable" not in table.columns:
            return None
        row = table.loc[table["variable"] == var]
        if row.empty or col not in row.columns:
            return None
        val = row[col].iloc[0]
        return None if pd.isna(val) else float(val)

    n_ok, n_div, n_nt = 0, 0, 0

    for t in REPLICATION_TARGETS:
        lines.append(f"\n[{t.id}] {t.section} - {t.variable}")
        lines.append(f"    Article : {t.note}")

        missing = [v for v in t.requires if v not in df.columns]
        if missing:
            lines.append(f"    STATUT : NON TESTABLE (variable(s) absente(s) : {missing})")
            n_nt += 1
            continue

        if t.variable in (FAST_COMPONENTS if t.section == "Table 2" else []):
            group_key = "continuous_fast"
        elif t.variable in PSQI_COMPONENTS:
            group_key = "continuous_psqi"
        elif t.kind == "categorical":
            group_key = "categorical"
        else:
            group_key = "continuous_demo"

        p_col = "p_value" if t.kind == "categorical" else "kruskal_p"
        pair_p_col = "p_value" if t.kind == "categorical" else "mannwhitney_p"

        obs_global_p = _lookup(global_tables[group_key], t.variable, p_col)
        obs_pair_p = _lookup(pair_tables[group_key], t.variable, pair_p_col)
        obs_effect = _lookup(global_tables[group_key], t.variable, "eta_sq") if t.kind == "continuous" else None
        obs_pair_d = _lookup(pair_tables[group_key], t.variable, "cohens_d") if t.kind == "continuous" else None

        if obs_global_p is None and obs_pair_p is None:
            lines.append("    STATUT : NON TESTABLE (modele non estimable sur ces donnees)")
            n_nt += 1
            continue

        global_status = _p_status(obs_global_p, t.global_expected, t.global_p_benchmark)
        pair_status = _p_status(obs_pair_p, t.pair_expected, t.pair_p_benchmark)

        lines.append(
            f"    Global  : P observe={obs_global_p if obs_global_p is not None else 'n/a'}"
            + (f", eta2 observe={obs_effect:.3f} (article={t.effect_benchmark})" if obs_effect is not None and t.global_expected is True and t.effect_benchmark else "")
            + f"  -> {global_status}"
        )
        lines.append(
            f"    C2 vs C3: P observe={obs_pair_p if obs_pair_p is not None else 'n/a'}"
            + (f", d observe={obs_pair_d:.3f} (article={t.effect_benchmark})" if obs_pair_d is not None and t.pair_expected is True and t.effect_benchmark else "")
            + f"  -> {pair_status}"
        )

        if "DIVERGENT" in global_status or "DIVERGENT" in pair_status:
            n_div += 1
        elif "NON REPRODUIT" in global_status and "NON REPRODUIT" in pair_status:
            n_div += 1
        else:
            n_ok += 1

    # --- 2. Resume ---
    lines.append("\n--- 2. Resume ---")
    lines.append(f"    Benchmarks coherents/reproduits : {n_ok}")
    lines.append(f"    Benchmarks divergents/non reproduits sur les deux plans (global+C2vC3) : {n_div}")
    lines.append(f"    Non testables (donnees manquantes) : {n_nt}")
    lines.append(
        "\nRappel d'interpretation : la comparaison la plus fiable ici est le PSQI "
        "(meme instrument que l'article, donc moyennes directement comparables en "
        "section 0bis) ; celle du proxy MAThyS-ER ne porte que sur l'ORDRE relatif "
        "(section 0ter), pas sur les valeurs. Beaucoup de variables cliniques cles "
        "de l'article (traitements, statut marital, nombre d'episodes) sont absentes "
        "de l'extraction BP et donc marquees NON TESTABLE : ce n'est pas un echec de "
        "reproduction, juste un angle mort du jeu de variables disponible. Un signal "
        "de mauvaise qualite des donnees synthetiques ressemblerait plutot a : des "
        "tailles de cluster tres eloignees de 54/22/24%, un PSQI moyen de C1 tres "
        "different de ~3.85, un ordre ER (section 0ter) inverse, ou plusieurs "
        "'DIVERGENT' sur les benchmarks nuls (ex. age, sexe, FAST occupational)."
    )

    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# 7. Exemple d'utilisation (a adapter avec vos vraies donnees)
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print(
            "Usage : python etain_2017_cluster_analysis.py chemin/vers/export_BP.csv "
            "[chemin_log.txt]\n\n"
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
    if len(raw_data) and raw_data.iloc[0].astype(str).str.strip().isin(
        ["continue", "cat", "ord", "heure", ""]
    ).mean() > 0.5:
        raw_data = raw_data.iloc[1:].reset_index(drop=True)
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

    print("\n" + results.replication_log)

    log_path = sys.argv[2] if len(sys.argv) > 2 else "replication_log_etain2017.txt"
    with open(log_path, "w", encoding="utf-8") as fh:
        fh.write(results.replication_log)
    print(f"\nJournal de replication ecrit dans : {log_path}")
