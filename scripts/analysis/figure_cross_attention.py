"""
plot_latent_fusion.py

Editable figure generator for the LatentFusion (bidirectional cross-attention
fusion) architecture, matching scripts/joint_pipeline/cross_attention.py.

Fixes vs. the original figure (panel 5 in particular):
  - Panel 5 now shows the ACTUAL decode path used in compute_loss():
      * cat/ord decoder returns (.., .., cat_logits, ord_logits); a
        differentiable pseudo-value is built via a softmax-weighted index
        for categorical heads and a sigmoid-sum for ordinal heads.
      * continuous decoder output is used directly (index [0]).
      * BOTH x_cat and x_cont are z-scored (per-batch) before the
        cross-correlation matmul -- the original figure's C-hat formula
        omitted this normalisation step.
      * The recon regulariser is the raw MSE terms (not squared-norms),
        and the whole loss collapses to 0.05 * recon-only when no frozen
        decoders / C_real are supplied (cold-start / ablation case).
  - Panel 3 formula box now mirrors the code's exact update order
    (cont attends to ORIGINAL cat tokens; cat then attends to the
    ALREADY-UPDATED cont tokens) -- this was already correct in the
    original figure, kept as-is here for continuity.

Tweak anything below: COLORS, panel coordinates, box text, fontsize, etc.
Re-run to regenerate latent_fusion_diagram.{svg,png,pdf}.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from matplotlib.lines import Line2D

# ----------------------------------------------------------------------
# STYLE / COLORS -- tweak these to restyle the whole figure
# ----------------------------------------------------------------------
COLORS = {
    "cat_fill":   "#EDE3F5",
    "cat_edge":   "#6A4C93",
    "cont_fill":  "#E1F2E7",
    "cont_edge":  "#2E8B57",
    "fusion_fill": "#FCE9DE",
    "fusion_edge": "#E76F51",
    "loss_fill":  "#DFEBF7",
    "loss_edge":  "#1D6FA5",
    "neutral_fill": "#F5F5F5",
    "neutral_edge": "#888888",
    "text": "#1A1A1A",
    "panel_title": "#1A1A1A",
}

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["mathtext.fontset"] = "dejavusans"

# Horizontal compression factor: shrinks every box width, x-gap, and
# x-position by this much so the exported figure is narrower (less
# down-scaling needed to fit a paper column -> text stays legible).
# Heights, y-positions, and every fontsize are left completely untouched.
SX = 0.82

TOTAL_W = 2820 * SX
FIG_W, FIG_H = 28.2 * SX, 10.1
fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
ax.set_xlim(0, TOTAL_W)
ax.set_ylim(-70, 950)
ax.axis("off")


# ----------------------------------------------------------------------
# HELPERS
# ----------------------------------------------------------------------
def box(x, y, w, h, text, fill, edge, fontsize=10.5, weight="normal",
        textcolor=None, boxstyle="round,pad=0.02,rounding_size=8",
        lw=1.6, ha="center", va="center", zorder=3):
    x, w = x * SX, w * SX
    b = FancyBboxPatch((x, y), w, h, boxstyle=boxstyle,
                        linewidth=lw, edgecolor=edge, facecolor=fill,
                        zorder=zorder)
    ax.add_patch(b)
    ax.text(x + w / 2, y + h / 2, text, ha=ha, va=va,
            fontsize=fontsize, weight=weight,
            color=textcolor or COLORS["text"], zorder=zorder + 1,
            linespacing=1.4)
    return b


def circle(x, y, r, text, fill, edge, fontsize=11, lw=1.8):
    x, r = x * SX, r * SX
    c = Circle((x, y), r, facecolor=fill, edgecolor=edge, linewidth=lw, zorder=3)
    ax.add_patch(c)
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize,
            color=COLORS["text"], zorder=4, linespacing=1.4)
    return c


def arrow(x1, y1, x2, y2, color="#333333", style="-|>", lw=1.6,
          connectionstyle="arc3,rad=0.0", ls="solid", zorder=2):
    x1, x2 = x1 * SX, x2 * SX
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                         mutation_scale=14, linewidth=lw, color=color,
                         connectionstyle=connectionstyle, linestyle=ls,
                         zorder=zorder)
    ax.add_patch(a)
    return a


def step_badge(x, y, n, color):
    circle(x, y, 13, str(n), color, color, fontsize=12)
    ax.texts[-1].set_color("white")
    ax.texts[-1].set_weight("bold")


def panel_title(x, n_text, title, color):
    step_badge(x, 905, n_text, color)
    ax.text((x + 22) * SX, 905, title, ha="left", va="center", fontsize=13.5,
            weight="bold", color=COLORS["panel_title"])


def divider(x, y0=30, y1=900, color="#DADADA", lw=1.2, ls="solid"):
    x = x * SX
    ax.plot([x, x], [y0, y1], color=color, lw=lw, ls=ls, zorder=0)


def ann(x, y, s, **kw):
    """Freestanding annotation text (not part of a box/circle) -- x is
    compressed by SX like every other horizontal position in the figure."""
    return ax.text(x * SX, y, s, **kw)


def legend(y, items, total_w, x0=0):
    """items: list of (swatch_fill, swatch_edge, label). Centered row.
    NOTE: these spacing constants are calibrated against the legend's fixed
    fontsize (13, unchanged) -- they must NOT scale with SX, or the width
    estimate under-shoots the real rendered text and labels start to overlap."""
    gap = 85
    sw, sh = 22, 16
    # rough width estimate per item (swatch + text) for centering
    approx_char_w = 7.6
    widths = [sw + 10 + approx_char_w * len(lbl) for _, _, lbl in items]
    total = sum(widths) + gap * (len(items) - 1)
    x = x0 + (total_w - total) / 2
    for (fill, edge, lbl), w in zip(items, widths):
        ax.add_patch(FancyBboxPatch((x, y - sh / 2), sw, sh,
                                     boxstyle="round,pad=0.02,rounding_size=3",
                                     linewidth=1.3, edgecolor=edge, facecolor=fill, zorder=3))
        ax.text(x + sw + 10, y, lbl, ha="left", va="center", fontsize=13, color="#333333")
        x += w + gap


CAT, CONT, FUS, LOSS, NEU = ("cat", "cont", "fusion", "loss", "neutral")
def fc(k): return COLORS[f"{k}_fill"]
def ec(k): return COLORS[f"{k}_edge"]


# ========================================================================
# PANEL 1 -- INPUT LATENTS
# ========================================================================
panel_title(30, "1", "INPUT LATENTS", ec(CAT))

circle(150, 760, 78, r"$z_{cat}$" + "\n" + r"$\in\mathbb{R}^{d_{cat}}$", fc(CAT), ec(CAT), fontsize=13)
circle(150, 480, 78, r"$z_{cont}$" + "\n" + r"$\in\mathbb{R}^{d_{cont}}$", fc(CONT), ec(CONT), fontsize=13)

ann(150, 635, "categorical /\nordinal latent", ha="center", fontsize=12, color=ec(CAT))
ann(150, 360, "continuous\nlatent", ha="center", fontsize=12, color=ec(CONT))

ann(136, 150,
        "Outputs of two frozen,\nmodality-specific VAEs\n"
        "(cat/ord TabVAE, cont TabVAE),\ntrained independently upstream.",
        ha="center", fontsize=11, color="#444444")

divider(290)

# ========================================================================
# PANEL 2 -- TOKENIZATION
# ========================================================================
panel_title(370, "2", "TOKENIZATION", ec(CAT))

box(320, 730, 130, 60, "Linear\n+ reshape", fc(CAT), ec(CAT), fontsize=9.5)
arrow(228, 760, 320, 760, ec(CAT))

box(320, 450, 130, 60, "Linear\n+ reshape", fc(CONT), ec(CONT), fontsize=9.5)
arrow(228, 480, 320, 480, ec(CONT))

# token rows
for i, lbl in enumerate(["$t_1$", "$t_2$", "...", r"$t_{n_{cat}}$"]):
    box(490 + i * 55, 745, 48, 30, lbl, "white", ec(CAT), fontsize=9)
box(545, 690, 245, 34, "Identity embedding categorical", fc(CAT), ec(CAT), fontsize=8.6)
arrow(670, 724, 670, 690, ec(CAT))

circle(680, 734.5, 11, r"$\oplus$", "white", ec(CAT), fontsize=12)
#arrow(680, 734.5, 670, 724, ec(CAT))

for i, lbl in enumerate(["$t_1$", "$t_2$", "...", r"$t_{n_{cont}}$"]):
    box(490 + i * 55, 465, 48, 30, lbl, "white", ec(CONT), fontsize=9)
box(545, 407, 245, 34, "Identity embedding continuous", fc(CONT), ec(CONT), fontsize=8.6)
#arrow(670, 460, 670, 439, ec(CONT))

circle(680, 453, 11, r"$\oplus$", "white", ec(CONT), fontsize=12)
#arrow(680, 451, 670, 439, ec(CONT))

arrow(450, 760, 490, 760, ec(CAT))
arrow(450, 480, 490, 480, ec(CONT))

box(340, 230, 470, 110,
    r"$T^{cat}  = \mathrm{reshape}(W_{in}^{cat}\,z_{cat} + b^{cat}) + E^{cat}$" + "\n" +
    r"$T^{cont} = \mathrm{reshape}(W_{in}^{cont}\,z_{cont} + b^{cont}) + E^{cont}$",
    fc(NEU), ec(NEU), fontsize=11)

ann(575, 150,
        "One token per input feature\n"
        r"(n_tok = min(n_features, max_tok=32))." + "\n"
        "Learned per-token identity embedding\n"
        "so a token 'knows' which feature it is.",
        ha="center", fontsize=11, color="#444444")

divider(825)

# ========================================================================
# PANEL 3 -- SEQUENTIAL BIDIRECTIONAL CROSS-ATTENTION
# ========================================================================
panel_title(855, "3", "SEQUENTIAL BIDIRECTIONAL CROSS-ATTENTION", ec(CAT))
l=15
ann(1010, 850, "Step 1: cont attends to cat", ha="center", fontsize=10,
        weight="bold", color=ec(CONT))
ann(1330, 850-l, "Step 2: cat attends to updated \ncont", ha="center",
        fontsize=10, weight="bold", color=ec(CAT))
# divider centred between the step-1 and step-2 columns (870-1150 vs 1210-1480)
divider(1178, y0=470, y1=832, color="#CFCFCF", lw=1.1, ls=(0, (4, 3)))

# step 1 tokens
box(870, 780-l, 270, 34, r"$T^{cont}$  (original)", "white", ec(CONT), fontsize=9.3)
box(870, 610-l, 270, 34, r"$T^{cat}$  (original)", "white", ec(CAT), fontsize=9.3)
box(880, 680-l, 250, 80,
    "Cross-attention + FFN\nQ = LN(T^cont)\nK,V = T^cat", fc(FUS), ec(FUS), fontsize=9.2)
arrow(1005, 780-l, 1005, 760-l, ec(CONT))
arrow(1005, 690-l, 1005, 680-l, ec(CAT), connectionstyle="arc3,rad=-0.3")
box(870, 555-l, 270, 34, r"updated $T^{cont}$", fc(CONT), ec(CONT), fontsize=9.3, weight="bold")
arrow(1005, 680-l, 1005, 589-l, ec(FUS))

# step 2 tokens
box(1210, 780-l, 270, 34, r"$T^{cat}$  (original)", "white", ec(CAT), fontsize=9.3)
box(1210, 555-l, 270, 34, r"updated $T^{cont}$  (from step 1)", fc(CONT), ec(CONT), fontsize=8.8)
box(1220, 655-l, 250, 80,
    "Cross-attention + FFN\nQ = LN(T^cat)\nK,V = updated T^cont", fc(FUS), ec(FUS), fontsize=9.2)
arrow(1345, 780-l, 1345, 735-l, ec(CAT))
arrow(1345, 589-l, 1345, 655-l, ec(CONT), connectionstyle="arc3,rad=0.3")
box(1210, 500-l, 270, 34, r"updated $T^{cat}$", fc(CAT), ec(CAT), fontsize=9.3, weight="bold")
arrow(1345, 655-l, 1345, 534-l, ec(FUS))

arrow(1140, 572-l, 1210, 572-l, ec(FUS), style="-|>")

box(870, 300-l, 610, 150,
    r"$T^{cont} \leftarrow T^{cont} + \mathrm{Attn}(\mathrm{LN}(T^{cont}),\,T^{cat},\,T^{cat})$" + "\n"
    r"$T^{cont} \leftarrow T^{cont} + \mathrm{FFN}^{cont}(T^{cont})$" + "\n"
    r"$T^{cat}  \leftarrow T^{cat}  + \mathrm{Attn}(\mathrm{LN}(T^{cat}),\,T^{cont},\,T^{cont})$" + "\n"
    r"$T^{cat}  \leftarrow T^{cat}  + \mathrm{FFN}^{cat}(T^{cat})$",
    fc(FUS), ec(FUS), fontsize=12)

ann(1175, 140,
        "T^cont is fully updated first; T^cat's cross-attention then\n"
        "reads the UPDATED T^cont as K/V (sequential, not parallel).\n"
        "This is the literal order in LatentFusion.forward().",
        ha="center", fontsize=11, color="#444444")

divider(1510)

# ========================================================================
# PANEL 4 -- RESIDUAL FUSION OUTPUT
# ========================================================================
panel_title(1555, "4", "RESIDUAL FUSION OUTPUT", ec(FUS))

# # cont branch
# box(1540, 790, 220, 34, r"updated $T^{cont}$", fc(CONT), ec(CONT), fontsize=9.3)
# arrow(1650, 790, 1650, 750, ec(CONT))
# box(1580, 700, 140, 40, "mean pool\n" + r"$\in \mathbb{R}^{d_{tok}}$", "white", ec(CONT), fontsize=8.8)
# arrow(1650, 700, 1650, 665, ec(CONT))
# box(1560, 605, 180, 50, r"$W_{out}^{cont}$" + "\nprojection\n(zero-init)", fc(FUS), ec(FUS), fontsize=8.6)
# arrow(1650, 605, 1650, 565, ec(FUS))
# box(1580, 515, 140, 40, r"$\Delta_{cont}$" + "\n(residual)", fc(CONT), ec(CONT), fontsize=9)

# circle(1770, 535, 20, "+", "white", ec(FUS), fontsize=15)
# arrow(1650, 535, 1750, 535, ec(FUS))
# ax.text(1650, 470, r"$z_{cont} \in \mathbb{R}^{d_{cont}}$", ha="center", fontsize=9.5, color=ec(CONT))
# arrow(1650, 480, 1720, 525, ec(CONT))
# box(1800, 505, 190, 60, r"$z'_{cont}$" + "\n(enriched)", fc(CONT), ec(CONT), fontsize=10, weight="bold")
# arrow(1790, 535, 1800, 535, ec(FUS))

# # cat branch
# box(1540, 375, 220, 34, r"updated $T^{cat}$", fc(CAT), ec(CAT), fontsize=9.3)
# arrow(1650, 375, 1650, 335, ec(CAT))
# box(1580, 285, 140, 40, "mean pool\n" + r"$\in \mathbb{R}^{d_{tok}}$", "white", ec(CAT), fontsize=8.8)
# arrow(1650, 285, 1650, 250, ec(CAT))
# box(1560, 190, 180, 50, r"$W_{out}^{cat}$" + "\nprojection\n(zero-init)", fc(FUS), ec(FUS), fontsize=8.6)
# arrow(1650, 190, 1650, 150, ec(FUS))
# box(1580, 100, 140, 40, r"$\Delta_{cat}$" + "\n(residual)", fc(CAT), ec(CAT), fontsize=9)

# circle(1770, 120, 20, "+", "white", ec(FUS), fontsize=15)
# arrow(1650, 120, 1750, 120, ec(FUS))
# ax.text(1650, 55, r"$z_{cat} \in \mathbb{R}^{d_{cat}}$", ha="center", fontsize=9.5, color=ec(CAT))
# arrow(1650, 65, 1720, 110, ec(CAT))
# box(1800, 90, 190, 60, r"$z'_{cat}$" + "\n(enriched)", fc(CAT), ec(CAT), fontsize=10, weight="bold")
# arrow(1790, 120, 1800, 120, ec(FUS))

# cont branch
box(1540, 790, 220, 34, r"updated $T^{cont}$", fc(CONT), ec(CONT), fontsize=9.3)
arrow(1650, 790, 1650, 750, ec(CONT))
box(1580, 700, 140, 40, "mean pool\n" + r"$\in \mathbb{R}^{d_{tok}}$", "white", ec(CONT), fontsize=8.8)
arrow(1650, 700, 1650, 665, ec(CONT))
box(1560, 605, 180, 55, r"$W_{out}^{cont}$" + "\nprojection\n(zero-init)", fc(FUS), ec(FUS), fontsize=8.6)
arrow(1650, 605, 1650, 565, ec(FUS))
box(1580, 515, 140, 40, r"$\Delta_{cont}$" + "\n(residual)", fc(CONT), ec(CONT), fontsize=9)
 
circle(1770, 535, 20, "+", "white", ec(FUS), fontsize=15)
arrow(1650, 535, 1750, 535, ec(FUS))
arrow(1550, 535, 1578, 535, ec(CONT)) # the one to change 1150
ann(1530, 540, r"$z_{cont}$", ha="center", va="top", fontsize=10, color=ec(CONT))  # change pos
box(1800, 505, 190, 60, r"$z'_{cont}$" + "\n(enriched)", fc(CONT), ec(CONT), fontsize=10, weight="bold")
arrow(1790, 535, 1800, 535, ec(FUS))
 
# cat branch
box(1540, 375, 220, 34, r"updated $T^{cat}$", fc(CAT), ec(CAT), fontsize=9.3)
arrow(1650, 375, 1650, 335, ec(CAT))
box(1580, 285, 140, 40, "mean pool\n" + r"$\in \mathbb{R}^{d_{tok}}$", "white", ec(CAT), fontsize=8.8)
arrow(1650, 285, 1650, 250, ec(CAT))
box(1560, 190, 180, 55, r"$W_{out}^{cat}$" + "\nprojection\n(zero-init)", fc(FUS), ec(FUS), fontsize=8.6)
arrow(1650, 190, 1650, 150, ec(FUS))
box(1580, 100, 140, 40, r"$\Delta_{cat}$" + "\n(residual)", fc(CAT), ec(CAT), fontsize=9)
 
circle(1770, 120, 20, "+", "white", ec(FUS), fontsize=15)
arrow(1650, 120, 1750, 120, ec(FUS))
arrow(1550, 120, 1578, 120, ec(CAT))
ann(1530, 125, r"$z_{cat}$", ha="center", va="top", fontsize=10, color=ec(CAT))
box(1800, 90, 190, 60, r"$z'_{cat}$" + "\n(enriched)", fc(CAT), ec(CAT), fontsize=10, weight="bold")
arrow(1790, 120, 1800, 120, ec(FUS))


box(2020, 260, 200, 220,
    "FUSED\nLATENT\nREPRESENTATION\n\n" + r"$[z'_{cat}\,;\,z'_{cont}]$" + "\n\n"
    r"$\in \mathbb{R}^{d_{cat}+d_{cont}}$",
    fc(FUS), ec(FUS), fontsize=12, weight="bold", lw=2.0)
arrow(1990, 535, 2020, 430, ec(FUS), lw=2.4, style="-|>")
arrow(1990, 120, 2020, 310, ec(FUS), lw=2.4, style="-|>")

ann(1965, 630, "zero-initialised $W_{out}$:\nmodule starts as an\nidentity map ($\\Delta$=0 at init)",
        ha="left", va="center", fontsize=8.4, color="#8a4a30")
arrow(1960, 630, 1745, 630, "#8a4a30", lw=1.2, style="->")

DIV_45 = 2250          # panel 4 / panel 5 boundary (clear of the fused box, which ends at x=2220)
S = 110                # rightward shift applied to every panel-5 x-coordinate below

divider(DIV_45)

# ========================================================================
# PANEL 5 -- CORRELATION-PRESERVING TRAINING OBJECTIVE (CORRECTED)
# ========================================================================
panel_title(DIV_45 + 30, "5", "TRAINING OBJECTIVE", ec(LOSS))

box(2280 + S, 780, 165, 40, r"$z'_{cat},\,z'_{cont}$", fc(FUS), ec(FUS), fontsize=8.4)
arrow(2320 + S, 780, 2295 + S, 720, ec(CAT))
arrow(2400 + S, 780, 2440 + S, 720, ec(CONT))

box(2200 + S, 660, 170, 60, "frozen cat/ord\ndecoder\n" + r"$\rightarrow$ cat_logits, ord_logits", fc(CAT), ec(CAT), fontsize=8.2)
box(2385 + S, 660, 170, 60, "frozen continuous\ndecoder\n" + r"$\rightarrow \hat{x}_{cont}$" + " (direct)", fc(CONT), ec(CONT), fontsize=8.2)

arrow(2285 + S, 660, 2285 + S, 615, ec(CAT))
box(2200 + S, 555, 170, 55,
    "pseudo-value:\n" + r"$\Sigma$ softmax(logit)$\cdot$idx  (cat)" + "\n" + r"sigmoid(logit).sum()  (ord)",
    fc(CAT), ec(CAT), fontsize=7.6)
arrow(2470 + S, 660, 2470 + S, 615, ec(CONT))
box(2385 + S, 555, 170, 55, r"$\hat{x}_{cont}$" + "\nused as-is\n(no transform)", fc(CONT), ec(CONT), fontsize=8.2)

arrow(2285 + S, 555, 2285 + S, 500, ec(CAT))
arrow(2470 + S, 555, 2470 + S, 500, ec(CONT))
box(2200 + S, 445, 170, 45, "z-score\nnormalise", fc(NEU), ec(NEU), fontsize=8.4)
box(2385 + S, 445, 170, 45, "z-score\nnormalise", fc(NEU), ec(NEU), fontsize=8.4)

arrow(2285 + S, 445, 2320 + S, 400, ec(NEU))
arrow(2470 + S, 445, 2420 + S, 400, ec(NEU))
box(2210 + S, 340, 380, 60,
    r"$\hat{C} = \frac{1}{B}\,\hat{X}_{cat}^{T}\,\hat{X}_{cont}$" + "   (on normalised x)",
    fc(LOSS), ec(LOSS), fontsize=11)

box(2210 + S, 210, 175, 80, "empirical cross-modal\ncorrelation from real\ncohort data\n" + r"$C_{real}$", fc(LOSS), ec(LOSS), fontsize=8.2)
box(2415 + S, 210, 175, 80, "$\\mathcal{L}_{corr} = \\mathrm{MSE}(\\hat{C}, C_{real})$", fc(LOSS), ec(LOSS), fontsize=9)

arrow(2330 + S, 340, 2295 + S, 290, ec(LOSS))
arrow(2430 + S, 340, 2500 + S, 290, ec(LOSS))
# arrow(2300 + S, 210, 2450 + S, 250, ec(LOSS), connectionstyle="arc3,rad=-0.25")

box(2185 + S, 100, 430, 75,
    r"$\mathcal{L}_{fusion} = \mathcal{L}_{corr} + 0.05\cdot(\mathrm{MSE}(z'_{cat},z_{cat}) + \mathrm{MSE}(z'_{cont},z_{cont}))$",
    fc(LOSS), ec(LOSS), fontsize=8.6, weight="bold", lw=2.0)
arrow(2400 + S, 210, 2400 + S, 175, ec(LOSS))

ann(2400 + S, 45,
        "If no frozen decoders / $C_{real}$ are passed:\n"
        r"$\mathcal{L}_{fusion} = 0.05\cdot\mathrm{MSE\ recon\ only}$ (cold-start / ablation case).",
        ha="center", fontsize=8.6, color="#444444")

# ========================================================================
# LEGEND -- colour key (matches the original figure's caption row)
# ========================================================================
legend(-30, [
    (fc(CAT),  ec(CAT),  "Purple: categorical / ordinal modality"),
    (fc(CONT), ec(CONT), "Green: continuous modality"),
    (fc(FUS),  ec(FUS),  "Orange: fusion / shared latent operations"),
    (fc(LOSS), ec(LOSS), "Blue: correlation supervision and fusion loss"),
], total_w=TOTAL_W)

# ------------------------------------------------------------------
plt.tight_layout()
for ext in ("svg", "png"):
    fig.savefig(f"figures/latent_fusion_diagram.{ext}", dpi=200,
                bbox_inches="tight", facecolor="white")
print("done")