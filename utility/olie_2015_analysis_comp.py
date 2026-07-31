"""
Reproduction de la methode statistique de :
Olie E, Seyller M, Beziat S, et al. "Clinical and neuropsychological
characteristics of euthymic bipolar patients having a history of severe
suicide attempt." Acta Psychiatr Scand 2015;131:129-138.

Ce script ne contient PAS de donnees : il fournit le pipeline d'analyse tel
que decrit dans la section "Statistical analysis" de l'article, a brancher
sur un DataFrame pandas contenant une ligne par patient (reel ou synthetique).

USAGE PREVU (benchmark qualite de donnees synthetiques) : faire tourner ce
pipeline sur des donnees synthetiques generees pour imiter la cohorte
FACE-BD, et comparer les resultats obtenus aux resultats publies via
build_replication_log(). Le but n'est PAS de retrouver des p-values
identiques au chiffre pres (impossible, echantillon different), mais de
verifier que le SENS et l'ORDRE DE GRANDEUR des effets cles de l'article
se retrouvent dans les donnees synthetiques -> un signal de fidelite
statistique de haut niveau du generateur.

Variable dependante (3 groupes) :
    group : "non_SA"      -> pas d'antecedent de tentative de suicide (TS)   (reference)
            "non_severe_SA" -> TS non severe (pas d'admission en soins intensifs)
            "severe_SA"     -> TS severe (admission en soins intensifs)

Etapes reproduites :
1. Comparaisons univariees NON ajustees des variables sociodemographiques
   (Table 1) entre les 3 groupes par regression logistique multinomiale
   (test du rapport de vraisemblance = "Global P value").
2. Variables cliniques / self-report / traitement (Tables 2-4) : modele
   ajuste sur centre + age + sexe des le depart (comme l'indique le
   footnote "Adjustment for study centre, age, gender" applique a la
   colonne Global P value elle-meme dans l'article, pas seulement aux OR).
3. Selection des variables cliniques P<0.10 (etape 2) comme confondants
   supplementaires pour l'ajustement des variables neuropsychologiques
   (Table 5), en plus de centre + age + sexe + niveau d'etudes, avec un
   controle de colinearite (les variables numeriques trop correlees a un
   confondant deja retenu sont ecartees et loggees, comme le mentionne
   l'article : "some variables were not included in the model due to
   collinearity").
4. Si p globale < 0.10 : comparaisons deux-a-deux avec correction de
   Bonferroni (facteur = nombre de comparaisons, 3).
5. Correlations de Spearman entre performances neuropsychologiques et
   nombre de TS anterieures.
6. Transformation en scores standardises (z-scores intra-groupe) et
   classification des patients en "high / regular / low performers"
   (seuil +/-1.65 DS).
7. Rescaling des OR pour les variables ou l'article rapporte un OR pour
   un increment cliniquement interpretable plutot que par unite brute
   (age au premier episode : +10 ans : MADRS, QIDS-SR, STAI, FAST : +5
   points ; CVLT List A : +10 points). Sans ce rescaling les OR ne sont
   PAS numeriquement comparables a ceux publies (seules les p-values le
   sont).
8. build_replication_log() : compare les resultats obtenus a une liste de
   benchmarks extraits litteralement de l'article (Tables 1-5 + texte du
   Results) et produit un rapport texte indiquant, pour chaque benchmark,
   s'il est reproductible avec les variables disponibles, et si oui,
   si le signal obtenu va dans le meme sens / est significatif / diverge.

------------------------------------------------------------------------------
ADAPTATION AUX VARIABLES DISPONIBLES DANS L'EXTRACTION BP (FACE-BD)
------------------------------------------------------------------------------
Ce script a ete adapte pour tourner directement sur un export brut de la
cohorte BP (colonnes telles que listees dans "face-common-vars.xlsx",
colonne "BP column in CSV"). La fonction prepare_bp_dataframe() ci-dessous
renomme/derive les colonnes brutes vers les noms canoniques utilises par le
reste du pipeline.

Variables NON disponibles dans l'extraction BP (donc retirees des listes
d'analyse, et documentees ici pour tracabilite) :
    - statut marital (marital_status)
    - cycles rapides (rapid_cycling)
    - trouble anxieux / trouble addictif en diagnostic categoriel
      (anxiety_disorder, substance_use_disorder)
    - antecedents de caracteristiques psychotiques (psychotic_features_lifetime)
    - Affective Lability Scale (als_total), Affect Intensity Measure (aim_total),
      Barratt Impulsiveness Scale (bis10_total)
    - flags d'usage de traitement (antiepileptic_use, antipsychotic_use,
      anxiolytic_use, hypnotic_use, lithium_use)
    - sous-test Vocabulaire du WAIS (wais_vocabulary)
    - Stroop Colour-Word Test dans son integralite (stroop_word_reading,
      stroop_colour_reading, stroop_interference)
    - rappels indices du CVLT (cvlt_short_cued, cvlt_delayed_cued) : seuls
      les rappels libres sont presents dans l'extraction BP
Consequence : les deux resultats significatifs de l'article original les
plus solides (Stroop lecture de mots, et l'ajustement complet incluant
anxiete/addictions/antipsychotiques) ne sont PAS reproductibles avec ce seul
jeu de variables -> ils apparaissent marques "NON TESTABLE" dans le journal
de replication, PAS comme des echecs de replication.

Critere d'inclusion "euthymie" (article : MADRS < 12 ET YMRS < 7, stables
depuis >= 3 mois) : apply_euthymia_filter() filtre sur MADRS < 12 et
YMRS < 7 (a appeler explicitement apres prepare_bp_dataframe() - PAS
applique automatiquement dans prepare_bp_dataframe() pour eviter de filtrer
silencieusement les donnees d'entree). Le critere de stabilite clinique
(>= 3 mois) N'EST PAS applique : aucune variable de duree de
stabilite/remission n'est disponible dans l'extraction BP.

Dependances : pandas, numpy, scipy, statsmodels
    pip install pandas numpy scipy statsmodels --break-system-packages
"""

from __future__ import annotations

import itertools
import time
import warnings
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

warnings.filterwarnings("ignore")
# CORRECTION : sans la ligne suivante, ce filtre general supprime AUSSI les
# warnings.warn() diagnostiques emis par ce script (patients exclus par le
# filtre d'euthymie, modele non estimable, comparaison post-hoc non
# estimable...) - ils ne s'affichaient jamais. On force donc les
# UserWarning (categorie par defaut de warnings.warn) a toujours s'afficher,
# tout en laissant le bruit des librairies (convergence, etc.) filtre.
warnings.filterwarnings("always", category=UserWarning)

# --------------------------------------------------------------------------- #
# 0. Configuration : noms de colonnes attendus dans le DataFrame
# --------------------------------------------------------------------------- #

GROUP_VAR = "group"                       # non_SA / non_severe_SA / severe_SA
GROUP_REF = "non_SA"                      # groupe de reference
GROUP_ORDER = ["non_SA", "non_severe_SA", "severe_SA"]

# Variables d'ajustement "de base" (Tables 2-4) : centre, age, sexe
BASE_ADJUST_VARS = ["centre", "age", "gender"]

# Variables sociodemographiques : Table 1, UNIVARIEES NON AJUSTEES
SOCIODEMOGRAPHIC_VARS = ["age_tercile", "gender", "education_level"]

# Variables cliniques a tester (Tables 2-4), ajustees d'emblee sur
# BASE_ADJUST_VARS (cf. footnote "Adjustment for study centre, age, gender"
# sur la colonne Global P value elle-meme dans l'article).
# NB : reduites aux seules variables presentes dans l'extraction BP (cf.
# bloc "ADAPTATION" en tete de fichier pour la liste des variables
# manquantes : marital_status, rapid_cycling, anxiety_disorder,
# substance_use_disorder, psychotic_features_lifetime, als_total, aim_total,
# bis10_total, antiepileptic_use, antipsychotic_use, anxiolytic_use,
# hypnotic_use, lithium_use).
CLINICAL_VARS = [
    "bipolar_subtype", "age_first_episode", "madrs", "fast_total",
    "qids_sr", "altman", "stai", "mars_total",
    "ctq_physical_abuse", "ctq_emotional_neglect", "ctq_physical_neglect",
    "ctq_sexual_abuse", "ctq_emotional_abuse", "ctq_total",
]

# Variables neuropsychologiques (Table 5) - scores bruts
# NB : le sous-test Vocabulaire du WAIS et le Stroop (lecture mots / lecture
# couleurs / interference) sont absents de l'extraction BP -> retires. Les
# rappels indices du CVLT (short/delayed cued recall) sont egalement
# absents -> seuls les rappels libres sont conserves.
NEUROPSYCH_VARS = [
    "tmt_a_time", "tmt_b_time",
    "cvlt_listA_total", "cvlt_short_free", "cvlt_delayed_free",
    "wais_processing_speed_index",
    "fluency_letter", "fluency_category",
]

# Confondants "fixes" toujours inclus dans l'ajustement neuropsy (Table 5),
# en plus des variables cliniques retenues dynamiquement a l'etape 3 (cf.
# select_neuropsych_confounders()). Dans l'article : age, sexe, niveau
# d'etudes, centre, + antipsychotiques/MADRS/anxiete/addictions retenus a
# P<0.10 en amont. Ici antipsychotic_use/anxiety_disorder/substance_use_
# disorder sont indisponibles ; MADRS reste candidat via le screening
# clinique dynamique (etape 3), pas fixe en dur.
NEUROPSYCH_FIXED_CONFOUNDERS = ["centre", "age", "gender", "education_level"]

# Facteur d'echelle pour l'affichage des OR, tel que rapporte dans l'article
# (sans ce facteur, exp(coef) donne un OR "par unite brute", non comparable
# numeriquement aux valeurs publiees, meme si la p-value est, elle,
# invariante a ce rescaling).
OR_SCALE_FACTORS = {
    "age_first_episode": 10,   # "OR for 10-years increase"
    "fast_total": 5,           # "OR for five-point increase"
    "qids_sr": 5,              # "OR for five-point increase"
    "stai": 5,                 # "OR for five-point increase"
    "cvlt_listA_total": 10,    # "OR for ten-point increase"
}

# Variable de suivi pour les correlations de Spearman
N_PRIOR_ATTEMPTS_VAR = "n_previous_suicide_attempts"

ALPHA = 0.05
GLOBAL_SCREEN_ALPHA = 0.10   # seuil de retention pour l'ajustement (P < 0.10)
STANDARD_SCORE_THRESHOLD = 1.65
COLLINEARITY_CORR_THRESHOLD = 0.80

# Critere d'inclusion "euthymie" de l'article (MADRS < 12 ET YMRS < 7).
EUTHYMIA_MADRS_MAX = 12
EUTHYMIA_YMRS_MAX = 7


# --------------------------------------------------------------------------- #
# 0bis. Preparation des donnees brutes BP -> noms canoniques
# --------------------------------------------------------------------------- #

# Mapping colonne brute BP (voir face-common-vars.xlsx, colonne
# "BP column in CSV") -> nom canonique utilise dans le reste du script.
BP_RAW_TO_CANONICAL = {
    "siteid": "centre",
    "sex": "gender",
    "age": "age",
    "edulevel": "education_level",
    "arm": "bipolar_subtype",
    "agedebutpremier_episode": "age_first_episode",
    "madrs_": "madrs",
    "ymrs_": "ymrs",
    "fast_": "fast_total",
    "qidsr120": "qids_sr",
    "altman_": "altman",
    "staya": "stai",
    "mars_": "mars_total",
    "ctq29": "ctq_physical_abuse",
    "ctq31": "ctq_emotional_neglect",
    "ctq33": "ctq_physical_neglect",
    "ctq35": "ctq_sexual_abuse",
    "ctq37": "ctq_emotional_abuse",
    "ctq39": "ctq_total",
    "tmta01_": "tmt_a_time",
    "tmtb01_": "tmt_b_time",
    "cvlt06_": "cvlt_listA_total",
    "cvlt08_": "cvlt_short_free",
    "cvlt10_": "cvlt_delayed_free",
    "fv01_": "fluency_letter",
    "fv12_": "fluency_category",
    "ivt01_w": "wais_processing_speed_index",
    "isf07": "n_previous_suicide_attempts",
}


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
    face-common-vars.xlsx, colonne "BP column in CSV") et retourne un
    DataFrame avec les colonnes canoniques attendues par ce script.

    Derive notamment :
      - group (non_SA / non_severe_SA / severe_SA) a partir de :
          isf05 : "Avez-vous deja essaye de vous donner la mort ?" (Non=0/Oui=1)
          isf09 : "Existe-t-il des tentatives de suicide graves
                   (passage en reanimation) ?" (Ne sais pas=0/Non=1/Oui=2 -
                   PAS binaire, voir BP_processed_metadata.json)
        Regle : isf05 = Non                        -> non_SA
                isf05 = Oui et isf09 = Non           -> non_severe_SA
                isf09 = Oui                          -> severe_SA
                isf09 = Ne sais pas                  -> group = NaN (exclu)
        ATTENTION : cette regle d'exclusion des "ne sais pas" est une
        hypothese de notre part (l'article ne precise pas comment les
        reponses incertaines/manquantes a la severite ont ete traitees) -
        a verifier contre la documentation FACE-BD si tu veux etre sur
        a 100% de coller a la definition originale.
      - age_tercile : tercile calcule sur l'echantillon fourni (l'article
        divise l'age en terciles car l'hypothese de linearite est rejetee).
    """
    df = raw.rename(columns=BP_RAW_TO_CANONICAL).copy()
    for col in ("centre", "gender", "bipolar_subtype"):
        if col in df.columns:
            non_null = df[col].dropna()
            is_numeric_coded = len(non_null) > 0 and pd.to_numeric(non_null, errors="coerce").notna().all()
            if is_numeric_coded:
                df[col] = df[col].astype("Int64").astype("category")
            else:
                df[col] = df[col].astype("category")
    if "education_level" in df.columns:
        edu = pd.to_numeric(df["education_level"], errors="coerce")
        df["education_level"] = edu.where(edu != -1, np.nan)

    isf05 = _isf_label(raw.get("isf05"), {0: "non", 1: "oui"})
    isf09 = _isf_label(raw.get("isf09"), {0: "ne sais pas", 1: "non", 2: "oui"})
    isf09_known = isf09.where(isf09 != "ne sais pas", np.nan)

    group = pd.Series(np.nan, index=raw.index, dtype=object)
    group[isf05 == "non"] = "non_SA"
    group[(isf05 == "oui") & (isf09_known == "non")] = "non_severe_SA"
    group[isf09_known == "oui"] = "severe_SA"
    df[GROUP_VAR] = group

    # --- Tercile d'age ---
    if "age" in df.columns:
        try:
            df["age_tercile"] = pd.qcut(df["age"], 3, labels=["T1", "T2", "T3"])
        except ValueError:
            df["age_tercile"] = np.nan

    return df


def apply_euthymia_filter(
    df: pd.DataFrame,
    madrs_max: float = EUTHYMIA_MADRS_MAX,
    ymrs_max: float = EUTHYMIA_YMRS_MAX,
) -> pd.DataFrame:
    """
    Applique le critere d'inclusion "euthymie" de l'article : MADRS < 12 ET
    YMRS < 7. A appeler explicitement apres prepare_bp_dataframe() - PAS
    integre dans prepare_bp_dataframe() pour ne jamais filtrer des lignes de
    maniere implicite/silencieuse.

    IMPORTANT : le second volet du critere original (stabilite clinique
    depuis >= 3 mois) N'EST PAS applique ici, aucune variable de duree de
    stabilite/remission n'etant disponible dans l'extraction BP.
    """
    madrs = pd.to_numeric(df.get("madrs"), errors="coerce")
    ymrs = pd.to_numeric(df.get("ymrs"), errors="coerce")
    keep = (madrs < madrs_max) & (ymrs < ymrs_max)

    n_before = len(df)
    out = df.loc[keep].reset_index(drop=True)
    warnings.warn(
        f"Filtre d'euthymie (MADRS<{madrs_max} et YMRS<{ymrs_max}) : "
        f"{n_before - len(out)}/{n_before} patient(s) exclu(s) "
        f"(MADRS/YMRS manquant ou au-dessus du seuil). "
        f"Critere de stabilite >= 3 mois NON applique (variable indisponible).",
        stacklevel=2,
    )
    return out


# --------------------------------------------------------------------------- #
# 1. Utilitaires generaux
# --------------------------------------------------------------------------- #

@dataclass
class MultinomialResult:
    variable: str
    global_pvalue: float
    or_table: pd.DataFrame
    scale: float = 1.0
    model: Optional[object] = None
    pairwise: object = field(default_factory=pd.DataFrame)


def _clean_formula_name(name: str) -> str:
    """Rend un nom de variable utilisable dans une formule patsy."""
    return f"Q('{name}')"


# Ordre des niveaux utilise pour l'encodage numerique de la variable groupe :
# le code 0 correspond toujours au groupe de reference (GROUP_REF).
GROUP_LEVELS = [GROUP_REF] + [c for c in GROUP_ORDER if c != GROUP_REF]


def _prepare_group(df: pd.DataFrame) -> pd.Series:
    """
    Encode la variable groupe en entiers (0 = reference, 1, 2, ...).
    """
    codes = pd.Categorical(df[GROUP_VAR], categories=GROUP_LEVELS).codes
    codes = pd.Series(codes, index=df.index, name=GROUP_VAR).astype(float)
    codes[codes < 0] = np.nan  # valeurs hors GROUP_LEVELS -> NA
    return codes


def fit_multinomial(
    df: pd.DataFrame,
    predictors: Sequence[str],
    reduced_predictors: Optional[Sequence[str]] = None,
) -> tuple[object, object, float]:
    """
    Ajuste un modele logistique multinomial group ~ predictors et calcule
    la p-value globale (test du rapport de vraisemblance de type III) pour
    le dernier predicteur de la liste, en le comparant a un modele reduit
    (reduced_predictors = predictors sans la variable d'interet).

    Retourne (full_model_result, reduced_model_result, lr_pvalue)
    """
    work = df.copy()
    work[GROUP_VAR] = _prepare_group(work)
    work = work.dropna(subset=[GROUP_VAR, *predictors])
    work[GROUP_VAR] = work[GROUP_VAR].astype(int)

    formula_full = f"{GROUP_VAR} ~ " + " + ".join(_clean_formula_name(p) for p in predictors)
    full_fit = smf.mnlogit(formula_full, data=work).fit(disp=0, maxiter=20)

    if reduced_predictors is not None:
        formula_reduced = (
            f"{GROUP_VAR} ~ " + " + ".join(_clean_formula_name(p) for p in reduced_predictors)
            if reduced_predictors else f"{GROUP_VAR} ~ 1"
        )
        reduced_fit = smf.mnlogit(formula_reduced, data=work).fit(disp=0, maxiter=20)
        lr_stat = 2 * (full_fit.llf - reduced_fit.llf)
        df_diff = full_fit.df_model - reduced_fit.df_model
        lr_p = stats.chi2.sf(lr_stat, df_diff) if df_diff > 0 else np.nan
    else:
        reduced_fit = None
        lr_p = np.nan

    return full_fit, reduced_fit, lr_p


def or_ci_table(fit, variable: str, scale: float = 1.0) -> pd.DataFrame:
    """
    Extrait, pour un modele mnlogit ajuste, les OR et IC95% de `variable`
    pour chaque categorie du groupe (vs reference).

    `scale` : facteur multiplicatif applique au coefficient (log-odds) AVANT
    exponentiation, pour reproduire les increments choisis par l'article
    (ex. scale=10 pour un OR "par 10 ans" au lieu de "par an"). scale=1.0 =
    OR par unite brute (defaut). Voir OR_SCALE_FACTORS.
    """
    params = fit.params
    conf = fit.conf_int()
    rows = []
    var_rows = [idx for idx in params.index if variable in idx]
    for level_col in params.columns:
        level_name = GROUP_LEVELS[int(level_col) + 1]
        conf_level_key = str(int(level_col) + 1)
        for row in var_rows:
            coef = params.loc[row, level_col] * scale
            lo = conf.loc[(conf_level_key, row), "lower"] * scale
            hi = conf.loc[(conf_level_key, row), "upper"] * scale
            rows.append(
                {
                    "level_vs_ref": f"{level_name} vs {GROUP_REF}",
                    "term": row,
                    "scale": scale,
                    "OR": np.exp(coef),
                    "CI_low": np.exp(lo),
                    "CI_high": np.exp(hi),
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 2. Etape 1 : comparaisons univariees NON ajustees (Table 1)
# --------------------------------------------------------------------------- #

def univariate_screen(
    df: pd.DataFrame,
    variables: Iterable[str],
    adjust_for: Sequence[str] = (),
) -> pd.DataFrame:
    """
    Pour chaque variable, ajuste group ~ variable (+ adjust_for) et calcule
    la p-value globale de la variable par test du rapport de vraisemblance.
    Utilise pour Table 1 (adjust_for=(), non ajuste).
    """
    results = []
    variables = list(variables)
    for i, var in enumerate(variables, 1):
        t0 = time.time()
        predictors_full = list(adjust_for) + [var]
        predictors_reduced = list(adjust_for)
        try:
            full_fit, _, lr_p = fit_multinomial(df, predictors_full, predictors_reduced)
            results.append({"variable": var, "global_p": lr_p})
            print(f"    [{i}/{len(variables)}] {var} : p={lr_p:.4g} ({time.time()-t0:.1f}s)")
        except Exception as exc:
            results.append({"variable": var, "global_p": np.nan, "error": str(exc)})
            print(f"    [{i}/{len(variables)}] {var} : NON ESTIMABLE ({exc}) ({time.time()-t0:.1f}s)")
    out = pd.DataFrame(results).sort_values("variable").reset_index(drop=True)
    return out


def select_confounders(screen: pd.DataFrame, alpha: float = GLOBAL_SCREEN_ALPHA) -> list[str]:
    """Variables retenues (P < alpha) - utilise pour selectionner les
    variables cliniques a ajouter comme confondants a l'etape neuropsy."""
    return screen.loc[screen["global_p"] < alpha, "variable"].tolist()


# --------------------------------------------------------------------------- #
# 2bis. Controle de colinearite
# --------------------------------------------------------------------------- #

def decorrelate_confounders(
    df: pd.DataFrame,
    candidate_vars: Sequence[str],
    base_vars: Sequence[str],
    corr_threshold: float = COLLINEARITY_CORR_THRESHOLD,
) -> tuple[list[str], list[tuple[str, str, float]], list[str]]:
    """
    Filtre `candidate_vars` (a ajouter comme confondants en plus de
    `base_vars`, deja dans le modele) pour eviter la colinearite, comme
    mentionne dans l'article ("some variables were not included in the
    model due to collinearity").

    Limitation assumee : le controle ne porte que sur les variables
    NUMERIQUES (correlation de Pearson pairwise, seuil |r| > corr_threshold
    avec une variable numerique deja retenue/base). Les variables
    categorielles candidates sont retournees telles quelles dans `kept`,
    avec un avertissement explicite car elles ne beneficient d'aucun
    controle automatique ici (une verification manuelle, ex. via des
    tableaux de contingence / V de Cramer, est recommandee si tu ajoutes
    des variables categorielles a cette liste).

    Retourne (kept, dropped, not_checked) :
        kept        : variables retenues (numeriques decorrelees + toutes
                      les categorielles, non filtrees)
        dropped     : liste de (variable, variable_correlee_avec, |r|)
        not_checked : sous-ensemble de kept qui n'a pas ete verifie
                      (categoriel)
    """
    numeric_base = [v for v in base_vars if v in df.columns and pd.api.types.is_numeric_dtype(df[v])]
    numeric_candidates = [
        v for v in candidate_vars
        if v in df.columns and pd.api.types.is_numeric_dtype(df[v]) and v not in base_vars
    ]
    categorical_candidates = [
        v for v in candidate_vars
        if v in df.columns and v not in numeric_candidates and v not in base_vars
    ]

    kept: list[str] = []
    dropped: list[tuple[str, str, float]] = []
    pool = list(numeric_base)

    for v in numeric_candidates:
        if not pool:
            kept.append(v)
            pool.append(v)
            continue
        sub = df[[v, *pool]].dropna()
        if len(sub) < 10:
            kept.append(v)
            pool.append(v)
            continue
        corrs = sub.corr().loc[v, pool].abs()
        worst_var = corrs.idxmax()
        worst_r = corrs.max()
        if worst_r > corr_threshold:
            dropped.append((v, worst_var, float(worst_r)))
        else:
            kept.append(v)
            pool.append(v)

    kept += categorical_candidates
    return kept, dropped, categorical_candidates


# --------------------------------------------------------------------------- #
# 3. Etape 2/3 : modeles multivaries + OR ajustes
# --------------------------------------------------------------------------- #

def adjusted_multinomial(
    df: pd.DataFrame,
    variable: str,
    adjust_for: Sequence[str],
    scale: float = 1.0,
) -> MultinomialResult:
    """Modele group ~ variable + adjust_for."""
    predictors_full = list(adjust_for) + [variable]
    predictors_reduced = list(adjust_for)
    full_fit, _, lr_p = fit_multinomial(df, predictors_full, predictors_reduced)
    or_table = or_ci_table(full_fit, variable, scale=scale)
    return MultinomialResult(
        variable=variable, global_pvalue=lr_p, or_table=or_table, scale=scale, model=full_fit,
    )


def _safe_adjusted_multinomial(
    df: pd.DataFrame,
    variable: str,
    adjust_for: Sequence[str],
    scale: float = 1.0,
) -> MultinomialResult:
    """Comme adjusted_multinomial(), mais n'interrompt pas tout le pipeline
    si le modele n'est pas estimable pour cette variable."""
    t0 = time.time()
    try:
        res = adjusted_multinomial(df, variable, adjust_for, scale=scale)
        print(f"    {variable} : p={res.global_pvalue:.4g} ({time.time()-t0:.1f}s)")
        return res
    except Exception as exc:
        warnings.warn(
            f"Modele non estimable pour '{variable}' (ajuste sur {list(adjust_for)}) : {exc}",
            stacklevel=2,
        )
        print(f"    {variable} : NON ESTIMABLE ({exc}) ({time.time()-t0:.1f}s)")
        return MultinomialResult(
            variable=variable, global_pvalue=np.nan, or_table=pd.DataFrame(), scale=scale,
        )


# --------------------------------------------------------------------------- #
# 4. Etape 4 : comparaisons deux-a-deux + correction de Bonferroni
# --------------------------------------------------------------------------- #

def pairwise_bonferroni(
    df: pd.DataFrame,
    variable: str,
    adjust_for: Sequence[str],
    group_pairs: Optional[Sequence[tuple[str, str]]] = None,
    scale: float = 1.0,
) -> pd.DataFrame:
    """
    Si la p-value globale est < 0.10, effectue les 3 comparaisons deux-a-deux
    (non_SA vs non_severe_SA, non_SA vs severe_SA, non_severe_SA vs severe_SA)
    via des regressions logistiques binaires, puis applique une correction
    de Bonferroni (facteur = nombre de comparaisons, ici 3).

    `scale` : voir or_ci_table - applique le meme facteur d'echelle a l'OR.
    """
    if group_pairs is None:
        group_pairs = list(itertools.combinations(GROUP_ORDER, 2))
    n_comparisons = len(group_pairs)

    rows = []
    for g1, g2 in group_pairs:
        comparison = f"{g2} vs {g1}"
        try:
            sub = df[df[GROUP_VAR].isin([g1, g2])].copy()
            sub = sub.dropna(subset=[variable, *adjust_for])
            sub["_y"] = (sub[GROUP_VAR] == g2).astype(int)  # g1 = reference

            formula = "_y ~ " + " + ".join(_clean_formula_name(v) for v in [*adjust_for, variable])
            fit = smf.logit(formula, data=sub).fit(disp=0, maxiter=20)

            term = [t for t in fit.params.index if variable in t][0]
            coef = fit.params[term] * scale
            p_raw = fit.pvalues[term]
            p_bonf = min(p_raw * n_comparisons, 1.0)
            ci = fit.conf_int().loc[term] * scale

            rows.append(
                {
                    "comparison": comparison,
                    "scale": scale,
                    "OR": np.exp(coef),
                    "CI_low": np.exp(ci[0]),
                    "CI_high": np.exp(ci[1]),
                    "p_raw": p_raw,
                    "p_bonferroni": p_bonf,
                    "significant_after_bonferroni": p_bonf < ALPHA,
                }
            )
        except Exception as exc:
            warnings.warn(
                f"Comparaison '{comparison}' non estimable pour '{variable}' "
                f"(ajuste sur {list(adjust_for)}) : {exc}",
                stacklevel=2,
            )
            rows.append({"comparison": comparison, "error": str(exc)})
    return pd.DataFrame(rows)


def _safe_pairwise_bonferroni(
    df: pd.DataFrame,
    variable: str,
    adjust_for: Sequence[str],
    group_pairs: Optional[Sequence[tuple[str, str]]] = None,
    scale: float = 1.0,
) -> pd.DataFrame:
    """Comme pairwise_bonferroni(), mais renvoie un DataFrame vide au lieu de
    faire planter tout le pipeline en cas de matrice singuliere."""
    t0 = time.time()
    print(f"    -> post-hoc Bonferroni pour {variable}...")
    try:
        res = pairwise_bonferroni(df, variable, adjust_for, group_pairs, scale=scale)
        print(f"    -> {variable} post-hoc termine ({time.time()-t0:.1f}s)")
        return res
    except Exception as exc:
        warnings.warn(
            f"Comparaisons deux-a-deux non estimables pour '{variable}' "
            f"(ajuste sur {list(adjust_for)}) : {exc}",
            stacklevel=2,
        )
        print(f"    -> {variable} post-hoc NON ESTIMABLE ({exc}) ({time.time()-t0:.1f}s)")
        return pd.DataFrame()


# --------------------------------------------------------------------------- #
# 5. Etape 5 : correlations de Spearman (nombre de TS anterieures)
# --------------------------------------------------------------------------- #

def spearman_correlations(
    df: pd.DataFrame,
    neuropsych_vars: Iterable[str] = NEUROPSYCH_VARS,
    n_attempts_var: str = N_PRIOR_ATTEMPTS_VAR,
) -> pd.DataFrame:
    """
    Correlation de Spearman entre chaque score neuropsychologique et le
    nombre de tentatives de suicide anterieures (toutes populations
    confondues, comme dans l'article : "The number of previous suicide
    attempts was not significantly correlated with the performance on the
    tests.").
    """
    rows = []
    for var in neuropsych_vars:
        if var not in df.columns or n_attempts_var not in df.columns:
            rows.append({"variable": var, "rho": np.nan, "p_value": np.nan, "n": 0})
            continue
        sub = df[[var, n_attempts_var]].dropna()
        if len(sub) < 3:
            rows.append({"variable": var, "rho": np.nan, "p_value": np.nan, "n": len(sub)})
            continue
        rho, p = stats.spearmanr(sub[var], sub[n_attempts_var])
        rows.append({"variable": var, "rho": rho, "p_value": p, "n": len(sub)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 6. Etape 6 : scores standardises + classification high/regular/low performers
# --------------------------------------------------------------------------- #

def standard_score_classification(
    df: pd.DataFrame,
    neuropsych_vars: Iterable[str] = NEUROPSYCH_VARS,
    group_var: str = GROUP_VAR,
    threshold: float = STANDARD_SCORE_THRESHOLD,
    higher_is_better: Optional[dict[str, bool]] = None,
) -> pd.DataFrame:
    """
    Standard score = (performance - moyenne du groupe) / (DS du groupe).
    Classification (seuil +/-1.65 DS) : low / regular / high performer.
    """
    higher_is_better = higher_is_better or {}
    out_frames = []
    for var in neuropsych_vars:
        if var not in df.columns:
            continue
        z = df.groupby(group_var)[var].transform(
            lambda s: (s - s.mean()) / s.std(ddof=1)
        )
        z.name = f"{var}_zscore"

        hib = higher_is_better.get(var, True)
        if hib:
            perf = pd.cut(
                z, bins=[-np.inf, -threshold, threshold, np.inf],
                labels=["low_performer", "regular_performer", "high_performer"],
            )
        else:
            perf = pd.cut(
                z, bins=[-np.inf, -threshold, threshold, np.inf],
                labels=["high_performer", "regular_performer", "low_performer"],
            )
        perf.name = f"{var}_performer_class"
        out_frames.append(pd.concat([z, perf], axis=1))

    if not out_frames:
        return pd.DataFrame()
    return pd.concat(out_frames, axis=1)


# --------------------------------------------------------------------------- #
# 7. Pipeline complet
# --------------------------------------------------------------------------- #

def run_full_analysis(df: pd.DataFrame) -> dict:
    """
    Enchaine toutes les etapes decrites dans l'article et retourne un
    dictionnaire de resultats, y compris le journal de replication.
    """
    results: dict = {}
    t_start = time.time()

    def _step(msg):
        print(f"\n[{time.time()-t_start:6.1f}s] {msg}")

    # --- 1. Table 1 : sociodemo, NON ajuste ---
    _step(f"1/7 Table 1 (sociodemo, non ajuste) : {len(SOCIODEMOGRAPHIC_VARS)} variables...")
    results["screen_sociodemo"] = univariate_screen(df, SOCIODEMOGRAPHIC_VARS)

    # --- 2. Tables 2-4 : clinique, ajuste centre+age+sexe des le depart ---
    _step(f"2/7 Tables 2-4 (clinique, ajuste centre+age+sexe) : {len(CLINICAL_VARS)} variables...")
    clinical_adjusted = {}
    for var in CLINICAL_VARS:
        clinical_adjusted[var] = _safe_adjusted_multinomial(
            df, var, BASE_ADJUST_VARS, scale=OR_SCALE_FACTORS.get(var, 1.0)
        )
    results["clinical_adjusted"] = clinical_adjusted

    _step("2b/7 Post-hoc Bonferroni pour les variables cliniques (P<0.10)...")
    for var, res in clinical_adjusted.items():
        if res.global_pvalue is not None and res.global_pvalue < GLOBAL_SCREEN_ALPHA:
            res.pairwise = _safe_pairwise_bonferroni(
                df, var, BASE_ADJUST_VARS, scale=OR_SCALE_FACTORS.get(var, 1.0)
            )

    # --- 3. Selection + decorrelation des confondants pour Table 5 ---
    _step("3/7 Selection des confondants cliniques (P<0.10) pour l'ajustement neuropsy...")
    clinical_screen_summary = pd.DataFrame(
        [{"variable": v, "global_p": r.global_pvalue} for v, r in clinical_adjusted.items()]
    )
    retained_clinical = select_confounders(clinical_screen_summary)
    print(f"    Retenues a P<{GLOBAL_SCREEN_ALPHA} (sur donnees adaptees BP) : {retained_clinical}")

    neuropsych_base = NEUROPSYCH_FIXED_CONFOUNDERS
    kept, dropped, not_checked = decorrelate_confounders(df, retained_clinical, neuropsych_base)
    if dropped:
        print("    Confondants ecartes pour colinearite (|r|>{:.2f}):".format(COLLINEARITY_CORR_THRESHOLD))
        for v, other, r in dropped:
            print(f"      - {v} (corr={r:.2f} avec {other})")
    if not_checked:
        print(f"    NB variables categorielles retenues sans controle automatique de colinearite : {not_checked}")

    neuropsych_confounders = list(dict.fromkeys(neuropsych_base + kept))  # dedupe, garde l'ordre
    results["retained_clinical_confounders"] = retained_clinical
    results["neuropsych_confounders_used"] = neuropsych_confounders
    results["confounders_dropped_collinearity"] = dropped

    # --- 4. Table 5 : neuropsy, ajuste sur le set dynamique ci-dessus ---
    _step(f"4/7 Table 5 (neuropsy, ajuste sur {neuropsych_confounders}) : {len(NEUROPSYCH_VARS)} variables...")
    neuropsych_adjusted = {}
    for var in NEUROPSYCH_VARS:
        neuropsych_adjusted[var] = _safe_adjusted_multinomial(
            df, var, neuropsych_confounders, scale=OR_SCALE_FACTORS.get(var, 1.0)
        )
    results["neuropsych_adjusted"] = neuropsych_adjusted

    _step("4b/7 Post-hoc Bonferroni pour les variables neuropsy (P<0.10)...")
    for var, res in neuropsych_adjusted.items():
        if res.global_pvalue is not None and res.global_pvalue < GLOBAL_SCREEN_ALPHA:
            res.pairwise = _safe_pairwise_bonferroni(
                df, var, neuropsych_confounders, scale=OR_SCALE_FACTORS.get(var, 1.0)
            )

    # --- 5. Spearman ---
    _step("5/7 Correlations de Spearman...")
    results["spearman"] = spearman_correlations(df)

    # --- 6. Scores standardises ---
    _step("6/7 Scores standardises / classification des performeurs...")
    lower_is_better_vars = {"tmt_a_time": False, "tmt_b_time": False}
    results["standard_scores"] = standard_score_classification(
        df, higher_is_better=lower_is_better_vars
    )

    # --- 7. Journal de replication ---
    _step("7/7 Construction du journal de replication...")
    results["replication_log"] = build_replication_log(df, results)

    _step(f"Termine (temps total: {time.time()-t_start:.1f}s)")
    return results


# --------------------------------------------------------------------------- #
# 8. Journal de replication : comparaison aux benchmarks publies
# --------------------------------------------------------------------------- #

@dataclass
class ReplicationTarget:
    id: str
    section: str                      # ref. table/texte de l'article
    variable: str                     # nom canonique dans ce script
    requires: list                    # colonnes necessaires (souvent = [variable])
    expected_significant: object       # True / False / "trend" (P<0.10 seulement)
    benchmark_p: Optional[float]
    benchmark_note: str
    pairwise_benchmarks: dict = field(default_factory=dict)   # {("g2","g1"): OR}


REPLICATION_TARGETS = [
    # --- Table 2 : clinique ---
    ReplicationTarget(
        "clin_age_first_episode", "Table 2", "age_first_episode",
        ["age_first_episode"], True, 0.02,
        "SSA plus ages a l'entree dans la maladie que NSSA (OR SSA vs NSSA=1.74) "
        "et que non-SA (OR=1.22, ns) ; NSSA plus jeunes que non-SA (OR=0.70).",
        {("severe_SA", "non_severe_SA"): 1.74, ("severe_SA", "non_SA"): 1.22,
         ("non_severe_SA", "non_SA"): 0.70},
    ),
    ReplicationTarget(
        "clin_fast", "Table 2", "fast_total",
        ["fast_total"], "trend", 0.05,
        "NSSA moins bon fonctionnement global (FAST plus eleve) que non-SA (OR=1.15).",
        {("non_severe_SA", "non_SA"): 1.15},
    ),
    ReplicationTarget(
        "clin_madrs", "Table 2", "madrs",
        ["madrs"], "trend", 0.07,
        "Difference de niveau de depression (MADRS) entre groupes, tendance seulement.",
        {},
    ),
    # --- Table 3 : self-report ---
    ReplicationTarget(
        "clin_qids", "Table 3", "qids_sr",
        ["qids_sr"], "trend", 0.05,
        "NSSA scores de depression (QIDS-SR) plus eleves que non-SA (OR=1.40).",
        {("non_severe_SA", "non_SA"): 1.40},
    ),
    ReplicationTarget(
        "clin_stai", "Table 3", "stai",
        ["stai"], True, 0.01,
        "SSA scores d'anxiete-trait (STAI) plus bas que NSSA (OR SSA vs NSSA=0.78).",
        {("severe_SA", "non_severe_SA"): 0.78},
    ),
    ReplicationTarget(
        "clin_ctq_sexual_abuse", "Table 3", "ctq_sexual_abuse",
        ["ctq_sexual_abuse"], True, 0.02,
        "NSSA frequence d'abus sexuel (CTQ) plus elevee que non-SA (OR=2.94).",
        {("non_severe_SA", "non_SA"): 2.94},
    ),
    # --- Table 4 : traitement (variable absente de l'extraction BP) ---
    ReplicationTarget(
        "clin_antipsychotic_use", "Table 4", "antipsychotic_use",
        ["antipsychotic_use"], True, 0.002,
        "Usage d'antipsychotiques plus frequent chez NSSA que non-SA (OR=2.60).",
        {},
    ),
    ReplicationTarget(
        "clin_anxiety_disorder", "Table 2 (texte)", "anxiety_disorder",
        ["anxiety_disorder"], True, 0.005,
        "Frequence de troubles anxieux differente entre groupes (variable categorielle "
        "non disponible dans l'extraction BP).",
        {},
    ),
    # --- Table 5 : neuropsy ---
    ReplicationTarget(
        "neuro_cvlt_lista", "Table 5", "cvlt_listA_total",
        ["cvlt_listA_total"], True, 0.04,
        "SSA MEILLEURE performance (apprentissage verbal, CVLT List A) que NSSA "
        "(OR SSA vs NSSA=1.88) — resultat contre-intuitif de l'article "
        "(severite = meilleure cognition), a bien verifier dans le sens.",
        {("severe_SA", "non_severe_SA"): 1.88},
    ),
    ReplicationTarget(
        "neuro_stroop_word", "Table 5", "stroop_word_reading",
        ["stroop_word_reading"], True, 0.02,
        "SSA meilleure lecture de mots (Stroop) que non-SA (OR SSA vs non-SA=1.96). "
        "Variable ABSENTE de l'extraction BP -> non testable ici.",
        {("severe_SA", "non_SA"): 1.96},
    ),
    ReplicationTarget(
        "neuro_tmt_a", "Table 5", "tmt_a_time", ["tmt_a_time"], False, 0.30,
        "Pas de difference attendue (TMT-A).", {},
    ),
    ReplicationTarget(
        "neuro_tmt_b", "Table 5", "tmt_b_time", ["tmt_b_time"], False, 0.48,
        "Pas de difference attendue (TMT-B).", {},
    ),
    ReplicationTarget(
        "neuro_cvlt_short_free", "Table 5", "cvlt_short_free", ["cvlt_short_free"], False, 0.66,
        "Pas de difference attendue (CVLT rappel libre court terme).", {},
    ),
    ReplicationTarget(
        "neuro_cvlt_delayed_free", "Table 5", "cvlt_delayed_free", ["cvlt_delayed_free"], False, 0.16,
        "Pas de difference attendue (CVLT rappel libre differe).", {},
    ),
    ReplicationTarget(
        "neuro_wais_psi", "Table 5", "wais_processing_speed_index",
        ["wais_processing_speed_index"], False, 0.74,
        "Pas de difference attendue (indice de vitesse de traitement WAIS).", {},
    ),
    ReplicationTarget(
        "neuro_wais_vocab", "Table 5", "wais_vocabulary", ["wais_vocabulary"], False, 0.35,
        "Pas de difference attendue (WAIS vocabulaire). Variable ABSENTE de l'extraction BP.",
        {},
    ),
    ReplicationTarget(
        "neuro_fluency_semantic", "Table 5", "fluency_letter", ["fluency_letter"], False, 0.34,
        "Pas de difference attendue (fluence litterale/semantique).", {},
    ),
    ReplicationTarget(
        "neuro_fluency_categorical", "Table 5", "fluency_category", ["fluency_category"], False, 0.83,
        "Pas de difference attendue (fluence categorielle).", {},
    ),
]


def _direction_label(benchmark_or: Optional[float], observed_or: Optional[float]) -> str:
    if benchmark_or is None or observed_or is None or pd.isna(observed_or):
        return "n/a"
    same_side = (benchmark_or - 1) * (observed_or - 1) >= 0
    return "meme sens" if same_side else "sens OPPOSE"


def _get_pairwise_or(mres: MultinomialResult, pair: tuple[str, str]) -> Optional[float]:
    """pair = (level_name, ref_name). Cherche d'abord dans le post-hoc
    Bonferroni (pairwise), sinon retombe sur l'OR "vs GROUP_REF" du modele
    a 3 groupes si ref_name == GROUP_REF."""
    g2, g1 = pair
    pw = mres.pairwise
    if isinstance(pw, pd.DataFrame) and not pw.empty and "comparison" in pw.columns:
        row = pw.loc[pw["comparison"] == f"{g2} vs {g1}"]
        if not row.empty and "OR" in row.columns:
            return float(row["OR"].iloc[0])
    if g1 == GROUP_REF and isinstance(mres.or_table, pd.DataFrame) and not mres.or_table.empty:
        row = mres.or_table.loc[mres.or_table["level_vs_ref"] == f"{g2} vs {GROUP_REF}"]
        if not row.empty:
            return float(row["OR"].iloc[0])
    return None


def build_replication_log(df: pd.DataFrame, results: dict) -> str:
    """
    Compare les resultats obtenus (results, tel que retourne par
    run_full_analysis) a la liste REPLICATION_TARGETS extraite de
    l'article, et produit un rapport texte en francais.

    Ne modifie ni ne recalcule rien : lit uniquement ce qui a deja ete
    calcule dans `results`.
    """
    lines = []
    lines.append("=" * 78)
    lines.append("JOURNAL DE REPLICATION - Olie et al. 2015 (Acta Psychiatr Scand)")
    lines.append("=" * 78)

    # --- 0. Verifications descriptives (a regarder a l'oeil, pas de p-value) ---
    lines.append("\n--- 0. Verifications descriptives (a comparer visuellement) ---")
    if GROUP_VAR in df.columns:
        counts = df[GROUP_VAR].value_counts()
        total = counts.sum()
        lines.append("Effectifs par groupe (article : non_SA=214 [62.4%], "
                      "non_severe_SA=88 [25.7%], severe_SA=41 [12.0%], N=343) :")
        for g in GROUP_ORDER:
            n = int(counts.get(g, 0))
            pct = 100 * n / total if total else float("nan")
            lines.append(f"    {g:<15}: n={n:<5} ({pct:5.1f}%)")
        if "gender" in df.columns:
            lines.append("\nProportion de femmes par groupe (article : ~50% non_SA, "
                          "~67% non_severe_SA, ~71% severe_SA) :")
            for g in GROUP_ORDER:
                sub = df.loc[df[GROUP_VAR] == g, "gender"]
                if len(sub.dropna()):
                    female_codes = [c for c in sub.dropna().unique()
                                    if str(c).lower() in ("f", "female", "2", "2.0")]
                    pct_f = 100 * sub.isin(female_codes).sum() / len(sub.dropna()) if female_codes else float("nan")
                    lines.append(f"    {g:<15}: {pct_f:5.1f}% (verifier manuellement l'encodage sexe/code)")
    else:
        lines.append("Colonne 'group' absente : impossible de calculer les effectifs.")

    # --- 1. Boucle sur les benchmarks ---
    lines.append("\n--- 1. Comparaison aux resultats publies ---")
    clinical_adjusted = results.get("clinical_adjusted", {})
    neuropsych_adjusted = results.get("neuropsych_adjusted", {})
    spearman = results.get("spearman", pd.DataFrame())

    all_mres = {**clinical_adjusted, **neuropsych_adjusted}

    n_match, n_trend, n_mismatch, n_not_testable, n_divergent = 0, 0, 0, 0, 0

    for target in REPLICATION_TARGETS:
        lines.append(f"\n[{target.id}] {target.section} - {target.variable}")
        lines.append(f"    Article : {target.benchmark_note}")

        missing = [v for v in target.requires if v not in df.columns]
        if missing:
            lines.append(f"    STATUT : NON TESTABLE (variable(s) absente(s) des donnees : {missing})")
            n_not_testable += 1
            continue

        mres = all_mres.get(target.variable)
        if mres is None or mres.global_pvalue is None or pd.isna(mres.global_pvalue):
            lines.append("    STATUT : NON TESTABLE (modele non estimable sur ces donnees)")
            n_not_testable += 1
            continue

        obs_p = mres.global_pvalue
        lines.append(f"    Global P observe : {obs_p:.4g}  (article : {target.benchmark_p})")

        # Comparaisons deux-a-deux si benchmarks fournis
        pair_lines = []
        directions = []
        for pair, bench_or in target.pairwise_benchmarks.items():
            obs_or = _get_pairwise_or(mres, pair)
            if obs_or is not None:
                dlabel = _direction_label(bench_or, obs_or)
                directions.append(dlabel)
                pair_lines.append(
                    f"      {pair[0]} vs {pair[1]} : OR observe={obs_or:.2f} "
                    f"(article={bench_or:.2f}) -> {dlabel}"
                )
        if pair_lines:
            lines.extend(pair_lines)

        # Verdict
        if target.expected_significant is False:
            if obs_p >= ALPHA:
                lines.append("    STATUT : COHERENT (non significatif, comme attendu)")
                n_match += 1
            else:
                lines.append("    STATUT : DIVERGENT (significatif alors que l'article ne l'est pas)")
                n_divergent += 1
        else:
            sig_threshold = ALPHA if target.expected_significant is True else GLOBAL_SCREEN_ALPHA
            if obs_p < ALPHA and (not directions or all(d == "meme sens" for d in directions)):
                lines.append("    STATUT : REPRODUIT (significatif, meme sens)")
                n_match += 1
            elif obs_p < sig_threshold:
                lines.append("    STATUT : TENDANCE (significatif/quasi, verifier le sens ci-dessus)")
                n_trend += 1
            elif directions and any(d == "sens OPPOSE" for d in directions):
                lines.append("    STATUT : SENS OPPOSE (non significatif ou tendance, mais direction inversee)")
                n_mismatch += 1
            else:
                lines.append("    STATUT : NON REPRODUIT (non significatif dans les donnees testees)")
                n_mismatch += 1

    # --- 2. Correlations de Spearman (benchmark = tout non significatif) ---
    lines.append("\n--- 2. Correlations de Spearman (nb de TS anterieures) ---")
    lines.append("Article : aucune correlation significative avec les scores neuropsy.")
    if isinstance(spearman, pd.DataFrame) and not spearman.empty:
        for _, row in spearman.iterrows():
            if pd.isna(row.get("p_value")):
                lines.append(f"    {row['variable']:<30}: non estimable (donnees insuffisantes)")
                continue
            flag = "OK (ns, comme attendu)" if row["p_value"] >= ALPHA else "DIVERGENT (significatif)"
            lines.append(f"    {row['variable']:<30}: rho={row['rho']:.3f}, p={row['p_value']:.4g} -> {flag}")
    else:
        lines.append("    (non calcule)")

    # --- 3. Confondants retenus / ecartes (traçabilite methodo) ---
    lines.append("\n--- 3. Confondants utilises pour l'ajustement Table 5 ---")
    lines.append(f"    Variables cliniques retenues (P<{GLOBAL_SCREEN_ALPHA}) : "
                 f"{results.get('retained_clinical_confounders', [])}")
    dropped = results.get("confounders_dropped_collinearity", [])
    if dropped:
        lines.append("    Ecartees pour colinearite :")
        for v, other, r in dropped:
            lines.append(f"      - {v} (|r|={r:.2f} avec {other})")
    lines.append(f"    Set final utilise dans les modeles Table 5 : "
                 f"{results.get('neuropsych_confounders_used', [])}")

    # --- 4. Resume ---
    lines.append("\n--- 4. Resume ---")
    lines.append(f"    Reproduit / coherent       : {n_match}")
    lines.append(f"    Tendance (a surveiller)     : {n_trend}")
    lines.append(f"    Non reproduit / sens oppose : {n_mismatch + n_divergent}")
    lines.append(f"    Non testable (donnees manquantes ou modele instable) : {n_not_testable}")
    lines.append(
        "\nRappel d'interpretation : ce journal compare des SIGNAUX (sens, "
        "significativite, ordre de grandeur des OR), pas des p-values exactes "
        "-  l'echantillon (taille, structure de manquants, distribution reelle "
        "vs synthetique) differe forcement de celui de l'article. Beaucoup de "
        "'NON REPRODUIT' isoles sur des benchmarks a p proche de 0.05-0.10 dans "
        "l'article sont attendus meme avec de bonnes donnees synthetiques "
        "(effets fragiles). Un signal de mauvaise qualite des donnees "
        "synthetiques ressemblerait plutot a : plusieurs 'sens OPPOSE', "
        "plusieurs 'DIVERGENT' sur les benchmarks nuls (section 2), ou des "
        "effectifs/proportions tres eloignes de l'article (section 0)."
    )

    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# 9. Journal de comparaison DIRECTE reel (actuel) vs synthetique
# --------------------------------------------------------------------------- #
#
# CONTEXTE : la cohorte reelle a grandi/derive depuis la publication de
# l'article (2015, N=343) - certains benchmarks publies ne se reproduisent
# plus tels quels sur la base reelle actuelle (cf. build_replication_log()
# applique a la base reelle). Comparer le synthetique a l'article seul
# revient donc a le comparer a une reference perimee. La question qui
# compte pour juger la qualite du generateur est : le synthetique
# reproduit-il le REEL ACTUEL, pas l'article. build_replication_log() reste
# utile en parallele pour verifier que le PIPELINE d'analyse lui-meme est
# correct (coherent avec une publication tierce), mais la comparaison
# ci-dessous est la reference a utiliser pour juger les donnees
# synthetiques.

MAGNITUDE_RATIO_FLAG = 3.0   # OR_synth/OR_reel (ou inverse) au-dela duquel on
                              # signale un ecart d'amplitude, meme sens conserve
NEGLIGIBLE_OR_BAND = 0.05    # +/-5% autour de OR=1 : en-dessous, un OR est
                              # traite comme "sans effet detectable" - le
                              # signe n'est alors pas compare (bruit)


def _all_pairwise_ors(mres: MultinomialResult) -> dict:
    """
    Rassemble tous les OR disponibles pour un MultinomialResult, sous forme
    {(g2, g1): OR} :
      - les comparaisons "g2 vs GROUP_REF" du modele a 3 groupes (toujours
        disponibles, meme si le post-hoc Bonferroni n'a pas ete declenche
        parce que le P global n'etait pas < 0.10) ;
      - la comparaison restante (ex. severe_SA vs non_severe_SA) si le
        post-hoc Bonferroni a ete calcule (pairwise non vide).
    """
    out: dict[tuple[str, str], float] = {}
    if isinstance(mres.or_table, pd.DataFrame) and not mres.or_table.empty:
        for _, row in mres.or_table.iterrows():
            g2 = str(row["level_vs_ref"]).split(" vs ")[0]
            if pd.notna(row.get("OR")):
                out[(g2, GROUP_REF)] = float(row["OR"])
    if isinstance(mres.pairwise, pd.DataFrame) and not mres.pairwise.empty and "comparison" in mres.pairwise.columns:
        for _, row in mres.pairwise.iterrows():
            g2, g1 = str(row["comparison"]).split(" vs ")
            if pd.notna(row.get("OR")):
                out[(g2, g1)] = float(row["OR"])
    return out


def build_synth_vs_real_log(
    df_real: pd.DataFrame,
    results_real: dict,
    df_synth: pd.DataFrame,
    results_synth: dict,
) -> str:
    """
    Compare DIRECTEMENT les resultats obtenus sur la base reelle actuelle et
    sur la base synthetique (deux dictionnaires tels que retournes par
    run_full_analysis), sans repasser par les benchmarks de l'article.

    C'est cette comparaison, et non build_replication_log() applique
    separement aux deux, qu'il faut utiliser pour juger la qualite du
    generateur de donnees synthetiques.
    """
    lines = []
    lines.append("=" * 78)
    lines.append("JOURNAL DE COMPARAISON - DONNEES REELLES (actuelles) vs SYNTHETIQUES")
    lines.append("Olie et al. 2015 - pipeline de reproduction")
    lines.append("=" * 78)
    lines.append(
        "\nLa reference qui compte ici est le REEL ACTUEL, pas l'article de 2015 : "
        "la cohorte a grandi et sa composition a pu deriver depuis. Utilise "
        "build_replication_log() separement si tu veux verifier que le pipeline "
        "d'analyse lui-meme se comporte normalement (coherence avec une source "
        "tierce), mais juge la qualite du generateur sur CE journal-ci."
    )

    # --- 0. Effectifs et proportions de groupe ---
    lines.append("\n--- 0. Effectifs et proportions par groupe ---")
    real_pct = synth_pct = None
    for label, df in [("Reel", df_real), ("Synthetique", df_synth)]:
        if GROUP_VAR not in df.columns:
            lines.append(f"{label} : colonne 'group' absente.")
            continue
        counts = df[GROUP_VAR].value_counts()
        total = counts.sum()
        lines.append(f"{label} (N={total}) :")
        for g in GROUP_ORDER:
            n = int(counts.get(g, 0))
            pct = 100 * n / total if total else float("nan")
            lines.append(f"    {g:<15}: n={n:<6} ({pct:5.1f}%)")
        if label == "Reel":
            real_pct = counts / total * 100
        else:
            synth_pct = counts / total * 100

    if real_pct is not None and synth_pct is not None:
        lines.append("\nEcart de proportion synthetique - reel (points de %) :")
        for g in GROUP_ORDER:
            diff = synth_pct.get(g, 0.0) - real_pct.get(g, 0.0)
            flag = "  <-- ECART NOTABLE (>3 pts)" if abs(diff) > 3 else ""
            lines.append(f"    {g:<15}: {diff:+5.1f} pts{flag}")

    # --- 1. Comparaison des effets (P globale + OR par paire) ---
    lines.append("\n--- 1. Comparaison des effets (clinique + neuropsy), reel vs synthetique ---")
    all_real = {**results_real.get("clinical_adjusted", {}), **results_real.get("neuropsych_adjusted", {})}
    all_synth = {**results_synth.get("clinical_adjusted", {}), **results_synth.get("neuropsych_adjusted", {})}

    mismatch_pair_counts: dict[tuple[str, str], int] = {}
    n_sign_mismatch, n_magnitude_flag, n_sig_status_diff = 0, 0, 0

    for var in all_real:
        mres_r, mres_s = all_real.get(var), all_synth.get(var)
        if mres_r is None or mres_s is None:
            continue
        p_r, p_s = mres_r.global_pvalue, mres_s.global_pvalue
        if p_r is None or pd.isna(p_r) or p_s is None or pd.isna(p_s):
            lines.append(f"\n[{var}] : NON COMPARABLE (modele non estimable sur au moins une des deux bases)")
            continue

        sig_r, sig_s = p_r < ALPHA, p_s < ALPHA
        lines.append(f"\n[{var}]")
        lines.append(
            f"    Global P : reel={p_r:.3g} ({'sig' if sig_r else 'ns'})  |  "
            f"synthetique={p_s:.3g} ({'sig' if sig_s else 'ns'})"
            + ("   <-- STATUT DE SIGNIFICATIVITE DIFFERENT" if sig_r != sig_s else "")
        )
        if sig_r != sig_s:
            n_sig_status_diff += 1

        ors_r, ors_s = _all_pairwise_ors(mres_r), _all_pairwise_ors(mres_s)
        for pair in sorted(set(ors_r) & set(ors_s)):
            or_r, or_s = ors_r[pair], ors_s[pair]
            # Bande de tolerance autour de OR=1 : si les DEUX estimations
            # sont a moins de NEGLIGIBLE_OR_BAND de 1 (pas d'effet
            # detectable ni dans un sens ni dans l'autre), le "signe" de
            # chacune n'est que du bruit - le signaler comme sens oppose
            # serait un faux positif (ex. OR=0.99 vs OR=1.01 sur une
            # variable ou aucune des deux bases n'a d'effet reel).
            negligible_both = abs(or_r - 1) < NEGLIGIBLE_OR_BAND and abs(or_s - 1) < NEGLIGIBLE_OR_BAND
            same_side = (or_r - 1) * (or_s - 1) >= 0
            flag = ""
            if negligible_both:
                flag = "  (les deux proches de 1, pas d'effet detectable de part et d'autre)"
            elif not same_side:
                flag = "  <-- SENS OPPOSE"
                mismatch_pair_counts[pair] = mismatch_pair_counts.get(pair, 0) + 1
                n_sign_mismatch += 1
            elif or_r != 0 and not pd.isna(or_r):
                ratio = or_s / or_r
                if ratio > MAGNITUDE_RATIO_FLAG or ratio < 1 / MAGNITUDE_RATIO_FLAG:
                    flag = "  <-- AMPLITUDE TRES DIFFERENTE (meme sens)"
                    n_magnitude_flag += 1
            lines.append(f"      {pair[0]} vs {pair[1]} : OR reel={or_r:.2f}  OR synth={or_s:.2f}{flag}")

    # --- 2. Spearman ---
    lines.append("\n--- 2. Correlations de Spearman (nb de TS anterieures), reel vs synthetique ---")
    sp_r, sp_s = results_real.get("spearman", pd.DataFrame()), results_synth.get("spearman", pd.DataFrame())
    if isinstance(sp_r, pd.DataFrame) and isinstance(sp_s, pd.DataFrame) and not sp_r.empty and not sp_s.empty:
        merged = sp_r.merge(sp_s, on="variable", suffixes=("_reel", "_synth"), how="inner")
        for _, row in merged.iterrows():
            if pd.isna(row.get("p_value_reel")) or pd.isna(row.get("p_value_synth")):
                lines.append(f"    {row['variable']:<30}: non comparable (donnees insuffisantes sur l'une des deux bases)")
                continue
            sig_r = row["p_value_reel"] < ALPHA
            sig_s = row["p_value_synth"] < ALPHA
            flag = "  <-- statut de significativite different" if sig_r != sig_s else ""
            lines.append(
                f"    {row['variable']:<30}: reel rho={row['rho_reel']:.3f} (p={row['p_value_reel']:.3g})"
                f"  |  synth rho={row['rho_synth']:.3f} (p={row['p_value_synth']:.3g}){flag}"
            )
    else:
        lines.append("    (non calcule sur l'une des deux bases)")

    # --- 3. Confondants retenus ---
    lines.append("\n--- 3. Confondants cliniques retenus (P<0.10) ---")
    ret_r = set(results_real.get("retained_clinical_confounders", []))
    ret_s = set(results_synth.get("retained_clinical_confounders", []))
    lines.append(f"    Reel seulement        : {sorted(ret_r - ret_s)}")
    lines.append(f"    Synthetique seulement : {sorted(ret_s - ret_r)}")
    lines.append(f"    Communs               : {sorted(ret_r & ret_s)}")

    # --- 4. Resume ---
    lines.append("\n--- 4. Resume ---")
    lines.append(f"    Sens oppose (OR)                 : {n_sign_mismatch}")
    lines.append(f"    Amplitude tres differente (meme sens) : {n_magnitude_flag}")
    lines.append(f"    Statut de significativite different   : {n_sig_status_diff}")
    if mismatch_pair_counts:
        lines.append(
            "\nComparaisons de groupe impliquees dans un sens oppose, par frequence "
            "(une paire qui revient souvent sur plusieurs variables suggere un "
            "probleme localise sur ce groupe - ex. sous-representation ou mauvais "
            "apprentissage de ses covariables - plutot que N problemes independants) :"
        )
        for pair, count in sorted(mismatch_pair_counts.items(), key=lambda kv: -kv[1]):
            lines.append(f"    {pair[0]} vs {pair[1]} : {count} variable(s)")
    else:
        lines.append("\nAucun sens oppose detecte entre reel et synthetique sur les variables comparables.")

    lines.append(
        "\nRappel d'interpretation : contrairement a build_replication_log(), ce "
        "journal ne dit rien sur la fragilite intrinseque des effets (un effet "
        "'REPRODUIT' ici peut tres bien etre un artefact commun aux deux bases). "
        "Ce qui compte est la COHERENCE reel/synthetique elle-meme : une "
        "proportion de groupe tres ecartee (section 0), un sens d'OR inverse "
        "repete sur une meme paire de groupes (section 4), ou un changement de "
        "statut de significativite sur un effet a fort P (tres <0.05 d'un cote, "
        "tres >0.05 de l'autre) sont les signaux les plus fiables d'un probleme "
        "reel dans le generateur - pas les ecarts isoles pres du seuil 0.05."
    )

    return "\n".join(lines)


def _load_and_prepare(csv_path: str) -> pd.DataFrame:
    """Charge un export BP et applique prepare_bp_dataframe() + le filtre
    d'euthymie, en gerant la ligne de metadonnees eventuelle en tete de
    fichier (BP_processed.csv-style)."""
    raw_data = pd.read_csv(csv_path, encoding="utf-8-sig", low_memory=False)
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
    data = prepare_bp_dataframe(raw_data)
    data = apply_euthymia_filter(data)
    return data


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print(
            "Usage :\n"
            "  Analyse simple :\n"
            "    python olie_2015_analysis.py export_BP.csv [log.txt]\n\n"
            "  Comparaison directe reel vs synthetique (recommande, cf. section 9 du "
            "fichier) :\n"
            "    python olie_2015_analysis.py export_BP_reel.csv export_BP_synth.csv "
            "[prefixe_logs]\n\n"
            "Le fichier CSV doit contenir les colonnes brutes de l'extraction BP\n"
            "(isf05, isf09, isf07, siteid, sex, age, edulevel, arm, madrs_, fast_,\n"
            "fast25..30, qidsr120, altman_, staya, mars_, ctq29/31/33/35/37/39,\n"
            "tmta01_, tmtb01_, cvlt06_/08_/10_, fv01_/fv12_, ivt01_w, etc.)."
        )
        sys.exit(0)

    # Mode comparaison directe : deux CSV donnes en argument.
    if len(sys.argv) >= 3 and sys.argv[2].lower().endswith(".csv"):
        prefix = sys.argv[3] if len(sys.argv) > 3 else "replication"
        print(f"Chargement de la base REELLE ({sys.argv[1]})...")
        data_real = _load_and_prepare(sys.argv[1])
        print(f"Chargement de la base SYNTHETIQUE ({sys.argv[2]})...")
        data_synth = _load_and_prepare(sys.argv[2])

        print("\n=== Analyse : base REELLE ===")
        results_real = run_full_analysis(data_real)
        print("\n=== Analyse : base SYNTHETIQUE ===")
        results_synth = run_full_analysis(data_synth)

        comparison_log = build_synth_vs_real_log(data_real, results_real, data_synth, results_synth)
        print("\n" + comparison_log)

        with open(f"{prefix}_log_reel.txt", "w", encoding="utf-8") as fh:
            fh.write(results_real["replication_log"])
        with open(f"{prefix}_log_synthetic.txt", "w", encoding="utf-8") as fh:
            fh.write(results_synth["replication_log"])
        with open(f"{prefix}_log_comparison.txt", "w", encoding="utf-8") as fh:
            fh.write(comparison_log)
        print(
            f"\nJournaux ecrits dans : {prefix}_log_reel.txt, {prefix}_log_synthetic.txt, "
            f"{prefix}_log_comparison.txt (celui-ci est la reference a lire en priorite)."
        )
        sys.exit(0)

    # Mode analyse simple : un seul CSV.
    data = _load_and_prepare(sys.argv[1])
    all_results = run_full_analysis(data)

    print("\n" + all_results["replication_log"])

    log_path = sys.argv[2] if len(sys.argv) > 2 else "replication_log.txt"
    with open(log_path, "w", encoding="utf-8") as fh:
        fh.write(all_results["replication_log"])
    print(f"\nJournal de replication ecrit dans : {log_path}")
