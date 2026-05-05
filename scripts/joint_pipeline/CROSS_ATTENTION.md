# 🔀 Cross-Attention pour Latents Joints

La cross-attention permet d'enrichir mutuellement les espaces latents catégoriels et continus avant leur concaténation pour la diffusion. Cela permet au modèle d'apprendre automatiquement les corrélations entre variables de types différents.

## 🧠 Principe théorique

### Qu'est-ce que la cross-attention ?

L'attention (self ou cross) repose sur trois matrices : **Query (Q)**, **Key (K)**, **Value (V)**. La formule est :

```
Attention(Q, K, V) = softmax(Q·Kᵀ / √d_k) · V
```

### Application dans notre architecture

Dans notre cas, nous avons deux espaces latents après encodage :

- `z_cat ∈ ℝ^{n × d_cat}` — l'espace latent des variables catégorielles/ordinales
- `z_cont ∈ ℝ^{n × d_cont}` — l'espace latent des variables continues

La cross-attention enrichit chacun par l'autre avant de les concaténer pour la diffusion :

```python
z_cat'  = CrossAttn(Q=z_cat,  K=z_cont, V=z_cont)
z_cont' = CrossAttn(Q=z_cont, K=z_cat,  V=z_cat)
z_joint = concat(z_cat', z_cont')   → diffusion ici
```

**Résultat** : `z_cat'` encode les variables catégorielles en tenant compte des variables continues (et vice-versa), avant que la diffusion génère sur l'espace joint.

## 🎯 Ce que ça apprend concrètement

Lors du calcul `softmax(Q·Kᵀ / √d_k) · V`, pour chaque dimension de `z_cat` (le Q) :

1. On calcule un **score de similarité** avec chaque dimension de `z_cont` (les K)
2. Le **softmax** normalise ça en poids d'attention
3. On fait une **somme pondérée** des V (= `z_cont` lui-même)

**Résultat** : `z_cat'` devient une version de `z_cat` enrichie de l'information de `z_cont` là où les deux sont corrélés.


## 🏗️ Architecture implémentée

### Module `CrossAttentionFusion`

```python
class CrossAttentionFusion(nn.Module):
    """
    Cross-attention pour fusionner deux espaces latents.
    
    Architecture:
        1. Projections linéaires pour aligner les dimensions
        2. Multi-head attention bidirectionnelle
        3. Connexions résiduelles + Layer Normalization
    """
```

**Composants clés** :

1. **Projections d'alignement** : `d_cat → d_model` et `d_cont → d_model`
2. **Multi-head attention** : 
   - `cross_attn_cat`: cat interroge cont (Q=cat, K=V=cont)
   - `cross_attn_cont`: cont interroge cat (Q=cont, K=V=cat)
3. **Projections de sortie** : `d_model → d_cat` et `d_model → d_model`
4. **Normalisation** : Layer Normalization + connexions résiduelles

### Flux de données

```
z_cat (B, d_cat)  ──┐
                    ├─→ proj → (B, d_model) ──┐
z_cont (B, d_cont) ─┤                         │
                    └─→ proj → (B, d_model) ──┤
                                               │
                    ┌──────────────────────────┘
                    │
                    ├─→ CrossAttn(Q=cat, K=V=cont) → z_cat'
                    │
                    └─→ CrossAttn(Q=cont, K=V=cat) → z_cont'
                    
z_cat' + z_cat  → LayerNorm → z_cat_enriched
z_cont' + z_cont → LayerNorm → z_cont_enriched

z_joint = concat(z_cat_enriched, z_cont_enriched)
```

## 📈 Impact sur la pipeline

### Avant (concaténation simple)

```
VAE cat  → z_cat  ──┐
                    ├─→ concat → z_joint → Diffusion
VAE cont → z_cont ──┘
```

Les deux espaces sont **indépendants**, aucune information partagée.

### Après (avec cross-attention)

```
VAE cat  → z_cat  ──┐
                    ├─→ CrossAttn ──┐
VAE cont → z_cont ──┘               ├─→ concat → z_joint → Diffusion
                                    │
                    ┌───────────────┘
                    │
                z_cat' (enrichi de z_cont)
                z_cont' (enrichi de z_cat)
```

Les deux espaces **s'informent mutuellement** avant la diffusion.


## 📁 Fichiers

- `scripts/joint_pipeline/cross_attention.py` : Module de cross-attention
- `scripts/joint_pipeline/encode_joint_latents.py` : Pipeline d'encodage avec cross-attention
- `scripts/CROSS_ATTENTION.md` : Cette documentation

