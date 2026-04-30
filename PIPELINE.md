# 🔄 DeepSynth Pipeline DVC
 
Pipeline automatisée pour la génération de données tabulaires synthétiques utilisant VAE + Diffusion.
 
## 📋 Vue d'ensemble
 
Cette pipeline combine deux modèles génératifs :
1. **VAE (Variational Autoencoder)** : Compression des données tabulaires en espace latent
2. **Diffusion Model (TabDDPM)** : Génération de nouveaux latents synthétiques
 
## 🏗️ Architecture
 
```
Données brutes
    ↓
[1] Prétraitement
    ↓
[2] VAE : Recherche hyperparamètres
    ↓
[3] VAE : Entraînement (3 runs)
    ↓
[4] VAE : Décodage (validation)
    ↓
[5] Diffusion : Sélection meilleur VAE
    ↓
[6] Diffusion : Recherche hyperparamètres
    ↓
[7] Diffusion : Entraînement + Génération
    ↓
[8] Diffusion : Décodage
    ↓
Données synthétiques
```
 
## 🚀 Utilisation
 
### Prérequis
 
```bash
pip install dvc torch pandas numpy scikit-learn
```
 
### Exécution complète
 
```bash
# Reproduire toute la pipeline
dvc repro
 
# Exécuter une étape spécifique
dvc repro vae_train
dvc repro diffusion_run
```
 
### Exécution par étapes
 
```bash
# 1. Prétraitement
dvc repro prepare_processed
 
# 2. VAE
dvc repro vae_search    # Recherche hyperparamètres
dvc repro vae_train     # Entraînement
dvc repro decode_latents # Validation
 
# 3. Diffusion
dvc repro diffusion_select_best_vae  # Sélection meilleur run
dvc repro diffusion_search           # Recherche hyperparamètres
dvc repro diffusion_run              # Génération
dvc repro diffusion_decode           # Décodage final
```
 
## 📊 Étapes détaillées
 
### 1️⃣ Prétraitement (`prepare_processed`)
 
**Script** : `scripts/preprocessing/prepare_processed.py`
 
**Fonction** :
- Nettoyage des données brutes
- Encodage des variables catégorielles/ordinales
- Normalisation des variables continues
- Gestion des valeurs manquantes
 
**Output** : `data/AllSZ_processed.csv`
 
---
 
### 2️⃣ VAE : Recherche hyperparamètres (`vae_search`)
 
**Script** : `scripts/vae/phased_search.py`
 
**Fonction** :
- Recherche en 4 phases progressives
- Test de combinaisons : `z_dim`, `d_model`, `num_layers`, `lr`
- Évaluation : reconstruction loss, KLD, variance latente
 
**Hyperparamètres testés** :
- `z_dim` : 16, 32, 64, 128
- `d_model` : 64, 128, 256
- `num_layers` : 2, 3, 4
- `lr` : 1e-4, 5e-4, 1e-3
 
**Outputs** :
- `exp/vae/phased_search_results.csv` : Résultats de toutes les configs
- `exp/vae/best_vae_config.json` : Meilleure configuration
 
---
 
### 3️⃣ VAE : Entraînement (`vae_train`)
 
**Script** : `scripts/vae/run_training.py`
 
**Fonction** :
- Entraînement de 3 VAE avec la meilleure config
- Encodage des données en espace latent
- Sauvegarde des checkpoints et métriques
 
**Architecture** :
- Encoder : Transformer (self-attention)
- Latent space : Gaussien (reparameterization trick)
- Decoder : MLP par variable
 
**Loss function** :
```
L = L_reconstruction + β × KLD + L_mask + λ × L_correlation
```
 
**Outputs** :
- `exp/vae/AllSZ_run_metrics.csv` : Métriques des 3 runs
- `exp/vae/latents/run{1,2,3}_latents.npy` : Latents encodés
- Checkpoints : `exp/vae/vae_model_run{1,2,3}_vae.pth`
 
---
 
### 4️⃣ VAE : Décodage validation (`decode_latents`)
 
**Script** : `scripts/vae/decode_latents_VAE.py`
 
**Fonction** :
- Décodage des latents du meilleur run
- Validation de la qualité de reconstruction
- Génération de données pour évaluation
 
**Stratégies de masques** :
- `calibrated` : Taux de présence calibré sur données réelles
- `bernoulli` : Tirage aléatoire
 
**Output** : `exp/vae/synth_vae_best_encoded.csv`
 
---
 
### 5️⃣ Diffusion : Sélection meilleur VAE (`diffusion_select_best_vae`)
 
**Script** : `scripts/diffusion/select_best_vae_run.py`
 
**Fonction** :
- Sélection du meilleur run VAE selon métriques
- Préparation des latents pour diffusion
 
**Critères** :
- Validation loss minimale
- Variance latente optimale
- Indépendance des dimensions
 
**Output** : `exp/diffusion/best_vae_run.json`
 
---
 
### 6️⃣ Diffusion : Recherche hyperparamètres (`diffusion_search`)
 
**Script** : `scripts/diffusion/phased_diffusion_search.py`
 
**Fonction** :
- Recherche en 3 phases
- Test de configurations diffusion
- Évaluation qualité des latents générés
 
**Hyperparamètres testés** :
- `num_timesteps` : 500, 1000, 2000
- `lr` : 1e-5, 5e-5, 1e-4
- `scheduler` : linear, cosine
- `correlation_weight` : 0.0, 0.1, 0.3
 
**Output** : `exp/diffusion/search/best_phase.json`
 
---
 
### 7️⃣ Diffusion : Entraînement + Génération (`diffusion_run`)
 
**Script** : `scripts/diffusion/run_diffusion.py`
 
**Fonction** :
1. **Whitening** : Décorrélation des latents VAE
2. **Training** : Entraînement du modèle de diffusion
3. **Sampling** : Génération de nouveaux latents
4. **Inverse whitening** : Restauration de la structure
5. **Cholesky transform** : Préservation des corrélations
 
**Architecture** : TabDDPM (MLP ResNet)
 
**Processus** :
```
Latents VAE → Whitening → Diffusion Training
                              ↓
Bruit gaussien → Reverse Diffusion → Latents synthétiques
                              ↓
                    Inverse Whitening
```
 
**Outputs** :
- `exp/diffusion/run/model.pt` : Checkpoint diffusion
- `exp/diffusion/run/X_num_train.npy` : Latents synthétiques
- `exp/diffusion/run/sigma_sqrt.npy` : Matrice de whitening
- `exp/diffusion/run/target_corr.npy` : Corrélations cibles
 
---
 
### 8️⃣ Diffusion : Décodage final (`diffusion_decode`)
 
**Script** : `scripts/diffusion/decode_latents_diffusion.py`
 
**Fonction** :
- Décodage des latents synthétiques via VAE
- Application des stratégies de masques
- Génération du fichier CSV final
 
**Sampling** :
- Catégoriel : Multinomial sampling
- Ordinal : Inverse CDF sampling
- Continu : Gaussian sampling
 
**Output** : `exp/diffusion/synth_diffusion_best_encoded.csv`
 
---
 
## 📁 Structure des fichiers
 
```
deepsynth/
├── data/
│   ├── AllSZ_processed.csv          # Données prétraitées
│   └── AllSZ_processed_test2.csv    # Données de test
├── exp/
│   ├── vae/
│   │   ├── best_vae_config.json     # Meilleure config VAE
│   │   ├── phased_search_results.csv
│   │   ├── AllSZ_run_metrics.csv
│   │   ├── latents/                 # Latents encodés
│   │   └── synth_vae_best_encoded.csv
│   └── diffusion/
│       ├── best_vae_run.json
│       ├── search/
│       │   └── best_phase.json      # Meilleure config diffusion
│       ├── run/
│       │   ├── model.pt
│       │   ├── X_num_train.npy
│       │   └── sigma_sqrt.npy
│       └── synth_diffusion_best_encoded.csv  # 🎯 DONNÉES FINALES
├── scripts/
│   ├── preprocessing/
│   ├── vae/
│   └── diffusion/
└── dvc.yaml                         # Pipeline DVC
```
 
## 🔧 Configuration
 
### Modifier les hyperparamètres
 
Éditer les fichiers de recherche :
- VAE : `scripts/vae/phased_search.py`
- Diffusion : `scripts/diffusion/phased_diffusion_search.py`
 
### Changer les données d'entrée
 
Modifier `dvc.yaml` :
```yaml
vae_search:
  cmd: ... --processed_csv data/YOUR_DATA.csv
```
 
## 📊 Métriques et évaluation
 
### VAE
- **Reconstruction loss** : Fidélité de reconstruction
- **KLD** : Régularisation de l'espace latent
- **Latent variance** : Expressivité des latents
- **Latent independence** : Décorrélation des dimensions
 
### Diffusion
- **Training loss** : Convergence du modèle
- **Correlation preservation** : Fidélité des corrélations
- **Latent statistics** : Moyenne, variance, skewness
 
### Données synthétiques
- **Fidelity** : Similarité des distributions
- **Utility** : Performance des modèles ML
- **Privacy** : Absence de copies exactes
 
## 🐛 Debugging
 
### Vérifier les dépendances
```bash
dvc dag  # Visualiser le graphe de dépendances
```
 
### Forcer la réexécution
```bash
dvc repro --force vae_train
```
 
### Logs et métriques
```bash
# Voir les métriques VAE
cat exp/vae/AllSZ_run_metrics.csv
 
# Voir les résultats de recherche
cat exp/vae/phased_search_results.csv
cat exp/diffusion/search/best_phase.json
```
 
 
## 🔗 Versions
 
- **v1.0.0** : VAE pour variables catégorielles/ordinales
- **v2.0.0** : VAE pour variables continues