import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Polygon
from matplotlib.path import Path
import numpy as np

fig, ax = plt.subplots(figsize=(21, 8.2), dpi=200)
ax.set_xlim(0, 22.8)
ax.set_ylim(-0.6, 8.6)
ax.axis("off")

BLUE_TITLE = "#1f5fa8"
GREY_EDGE = "#8a8a8a"
GREY_FILL = "#e8e6df"
GREY_TEXT = "#3a3a3a"
PURPLE_FILL = "#efeaf7"
PURPLE_EDGE = "#8a6fc4"
PURPLE_DARK = "#5b3fa0"
TEAL_FILL = "#e6f5f0"
TEAL_EDGE = "#3fae8c"
TEAL_DARK = "#1f7a5c"
ORANGE_FILL = "#f6d9c9"
ORANGE_EDGE = "#d97a4a"
ORANGE_DARK = "#a84a1f"
GOLD_FILL = "#fbe3ad"
GOLD_EDGE = "#d9a53f"
GOLD_DARK = "#8a6414"
ARROW_GREY = "#6f6f6f"
CHIP_TEXT = "#1f5fa8"

def title(x, y, text, size=15):
    ax.text(x, y, text, ha="center", va="center", fontsize=size,
            fontweight="bold", color=BLUE_TITLE, family="DejaVu Sans")

def rounded_box(x, y, w, h, fc, ec, lw=1.6, rad=0.06):
    box = FancyBboxPatch((x, y), w, h,
                          boxstyle=f"round,pad=0.02,rounding_size={rad}",
                          linewidth=lw, edgecolor=ec, facecolor=fc, zorder=2)
    ax.add_patch(box)
    return box

def arrow(x1, y1, x2, y2, color=ARROW_GREY, lw=2.0, style="-|>", zorder=3.5):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                         mutation_scale=16, linewidth=lw, color=color, zorder=zorder)
    ax.add_patch(a)

# ---------------------------------------------------------------
# TOP TITLES
# ---------------------------------------------------------------
title(1.35, 8.1, "INPUT")
title(4.05, 8.1, "ENCODERS")
title(6.55, 8.1, "LATENT SPACE")
title(9.05, 8.1, "FUSION")
title(11.55, 8.1, "LATENT SPACE")
title(14.85, 8.1, "DIFFUSION ALGORITHM")
title(20.8, 8.1, "OUTPUT")

# ---------------------------------------------------------------
# helper: mini data table
# ---------------------------------------------------------------
def mini_table(x, y, w, h, cols, rows_labels, values, title_text, subtitle_text):
    rounded_box(x, y, w, h, GREY_FILL, GREY_EDGE)
    ax.text(x + w/2, y + h - 0.32, title_text, ha="center", va="center",
            fontsize=11.5, fontweight="bold", color=GREY_TEXT)
    ax.text(x + w/2, y + h - 0.62, subtitle_text, ha="center", va="center",
            fontsize=9.3, color=GREY_TEXT)
    tx0 = x + 0.18
    ty0 = y + h - 1.05
    tw = w - 0.36
    th = 0.95
    n_rows = len(rows_labels) + 1
    n_cols = len(cols)
    row_h = th / n_rows
    col_w = tw / n_cols
    ax.add_patch(mpatches.Rectangle((tx0, ty0 - th), tw, th, facecolor="white",
                                     edgecolor="#b7b7b7", linewidth=0.9, zorder=3))
    for c in range(n_cols + 1):
        ax.plot([tx0 + c*col_w, tx0 + c*col_w], [ty0 - th, ty0], color="#c9c9c9",
                linewidth=0.7, zorder=4)
    for r in range(n_rows + 1):
        ax.plot([tx0, tx0 + tw], [ty0 - r*row_h, ty0 - r*row_h], color="#c9c9c9",
                linewidth=0.7, zorder=4)
    for c, colname in enumerate(cols):
        ax.text(tx0 + c*col_w + col_w/2, ty0 - row_h/2, colname, ha="center", va="center",
                fontsize=7.6, fontweight="bold", color=GREY_TEXT, zorder=5)
    for r, rlabel in enumerate(rows_labels):
        yy = ty0 - row_h*(r+1) - row_h/2
        ax.text(tx0 + col_w/2, yy, rlabel, ha="center", va="center",
                fontsize=7.2, color=GREY_TEXT, style="italic", zorder=5)
        for c in range(1, n_cols):
            ax.text(tx0 + c*col_w + col_w/2, yy, values[r][c-1], ha="center", va="center",
                    fontsize=7.2, color=GREY_TEXT, zorder=5)

# ---------------------------------------------------------------
# helper: encoder trapezoid with small NN nodes, mimics reference style
# ---------------------------------------------------------------
def encoder_trapezoid(x, y, w, h, fc, ec, node_color, label_top, label_bot):
    # trapezoid wide on left, narrow on right (encoder)
    left_top = (x, y + h)
    left_bot = (x, y)
    right_top = (x + w, y + h*0.72)
    right_bot = (x + w, y + h*0.28)
    poly = Polygon([left_top, right_top, right_bot, left_bot], closed=True,
                    facecolor=fc, edgecolor=ec, linewidth=1.6, zorder=2)
    ax.add_patch(poly)
    # left layer nodes (4)
    ly = np.linspace(y + 0.18, y + h - 0.18, 4)
    for yy in ly:
        ax.add_patch(Circle((x + 0.28, yy), 0.075, facecolor=node_color, edgecolor="none", zorder=3))
    # middle layer nodes (3)
    my = np.linspace(y + h*0.22, y + h*0.78, 3)
    mx = x + w*0.52
    for yy in my:
        ax.add_patch(Circle((mx, yy), 0.075, facecolor=node_color, edgecolor="none", zorder=3))
    # right layer nodes (2) -> latent
    ry = np.linspace(y + h*0.32, y + h*0.68, 2)
    rx = x + w - 0.22
    for yy in ry:
        ax.add_patch(Circle((rx, yy), 0.075, facecolor=node_color, edgecolor="none", zorder=3))
    # connections
    for yy1 in ly:
        for yy2 in my:
            ax.plot([x+0.28, mx], [yy1, yy2], color=node_color, linewidth=0.5, alpha=0.55, zorder=2.5)
    for yy1 in my:
        for yy2 in ry:
            ax.plot([mx, rx], [yy1, yy2], color=node_color, linewidth=0.5, alpha=0.55, zorder=2.5)
    ax.text(x + w/2, y + h + 0.28, label_top, ha="center", va="center",
            fontsize=13, fontweight="bold", color=GREY_TEXT)
    ax.text(x + w/2, y + h + 0.02, label_bot, ha="center", va="center",
            fontsize=11, color=GREY_TEXT)

# ---------------------------------------------------------------
# helper: latent circle
# ---------------------------------------------------------------
def latent_circle(x, y, r, fc, ec, label):
    c = Circle((x, y), r, facecolor=fc, edgecolor=ec, linewidth=1.8, zorder=3)
    ax.add_patch(c)
    ax.text(x, y, label, ha="center", va="center", fontsize=12, fontstyle="italic",
            fontweight="bold", color=GREY_TEXT, zorder=4)

# ---------------------------------------------------------------
# ROW 1 (upper branch): Categorical & ordinal
# ---------------------------------------------------------------
y_top_row = 5.55
mini_table(0.3, y_top_row, 2.1, 2.15,
            cols=["F1","F2","..","Fn"],
            rows_labels=["r1","r2","rm"],
            values=[["1","0","..","3"],["0","1","..","2"],["..","..","..",".."]],
            title_text="Categorical & ordinal",
            subtitle_text="58 variables")

arrow(2.42, y_top_row + 1.0, 2.95, y_top_row + 1.0)

encoder_trapezoid(2.98, y_top_row + 0.05, 1.55, 2.0, PURPLE_FILL, PURPLE_EDGE, PURPLE_DARK,
                   "VAE", "cat. / ord.")

arrow(4.58, y_top_row + 1.05, 5.35, y_top_row + 1.05)

latent_circle(5.75, y_top_row + 1.05, 0.42, "#e3d9f4", PURPLE_EDGE, r"$z_1$")

# ---------------------------------------------------------------
# ROW 2 (lower branch): Continuous
# ---------------------------------------------------------------
y_bot_row = 0.55
mini_table(0.3, y_bot_row, 2.1, 2.15,
            cols=["F1","F2","..","Fn"],
            rows_labels=["r1","r2","rm"],
            values=[["1.2","3.4","..","7.8"],["0.5","-1.1","..","2.3"],["..","..","..",".."]],
            title_text="Continuous",
            subtitle_text="114 variables")

arrow(2.42, y_bot_row + 1.0, 2.95, y_bot_row + 1.0)

encoder_trapezoid(2.98, y_bot_row + 0.05, 1.55, 2.0, TEAL_FILL, TEAL_EDGE, TEAL_DARK,
                   "VAE", "continuous")

arrow(4.58, y_bot_row + 1.05, 5.35, y_bot_row + 1.05)

latent_circle(5.75, y_bot_row + 1.05, 0.42, "#d4f0e6", TEAL_EDGE, r"$z_2$")

# ---------------------------------------------------------------
# FUSION block (cross-attention) fed by z1 (top) and z2 (bottom)
# ---------------------------------------------------------------
fus_x, fus_y, fus_w, fus_h = 7.2, 3.05, 1.9, 2.1
arrow(6.17, y_top_row + 1.05, fus_x - 0.05, fus_y + fus_h - 0.35, lw=2.0)
arrow(6.17, y_bot_row + 1.05, fus_x - 0.05, fus_y + 0.35, lw=2.0)

rounded_box(fus_x, fus_y, fus_w, fus_h, ORANGE_FILL, ORANGE_EDGE)
ax.text(fus_x + fus_w/2, fus_y + fus_h*0.62, "Fusion", ha="center", va="center",
        fontsize=13, fontweight="bold", color=ORANGE_DARK)
ax.text(fus_x + fus_w/2, fus_y + fus_h*0.42, "cross-attention", ha="center", va="center",
        fontsize=9.5, color=ORANGE_DARK)
# small attention glyph: a tiny 3x3 attention-weight grid (no diagonal bars)
grid_size = 3
gx0 = fus_x + fus_w/2 - 0.24
gy0 = fus_y + 0.12
cell = 0.16
weight_rng = np.random.default_rng(3)
weights = weight_rng.uniform(0.25, 0.95, (grid_size, grid_size))
for r in range(grid_size):
    for c in range(grid_size):
        ax.add_patch(mpatches.Rectangle((gx0 + c*cell, gy0 + r*cell), cell*0.9, cell*0.9,
                                         facecolor=ORANGE_DARK, alpha=float(weights[r, c]),
                                         edgecolor="none", zorder=3))

arrow(fus_x + fus_w + 0.05, fus_y + fus_h/2, fus_x + fus_w + 0.75, fus_y + fus_h/2)

latent_circle(fus_x + fus_w + 1.15, fus_y + fus_h/2, 0.42, "#f9ddc9", ORANGE_EDGE, r"$z_j$")

# ---------------------------------------------------------------
# DIFFUSION panel (compact, vertically centered on the z_j level)
# ---------------------------------------------------------------
center_y = fus_y + fus_h/2  # align everything on the fusion/latent row
diff_x, diff_w = 10.85, 8.35
diff_h = 4.6
diff_y = center_y - diff_h/2
rounded_box(diff_x, diff_y, diff_w, diff_h, "#eef4fb", "#b8d1ed", lw=1.8, rad=0.08)
ax.text(diff_x + diff_w/2, diff_y + diff_h - 0.5, "Iterative denoising process (T steps)",
        ha="center", va="center", fontsize=12.5, fontweight="bold", color="#1f5fa8")

# horizontal arrow straight from z_j into the diffusion panel
arrow(fus_x + fus_w + 1.6, center_y, diff_x - 0.05, center_y, lw=2.0)

# diffusion clouds z0 -> zT with color gradient (purple -> blue), like reference
cloud_y = center_y
n_clouds = 5
cloud_xs = np.linspace(diff_x + 1.1, diff_x + diff_w - 1.3, n_clouds)
labels = [r"$z_j$", r"$z_1$", r"$z_2$", "...", r"$z_T$"]
rng = np.random.default_rng(7)
cmap_colors = ["#5b3fa0", "#7a5cc0", "#9d8fd6", "#aaaddd", "#b1c3e1"]
for i, cx in enumerate(cloud_xs):
    npts = 130
    spread = 0.32 - i*0.02
    pts_x = cx + rng.normal(0, spread, npts)
    pts_y = cloud_y + rng.normal(0, spread, npts)
    ax.scatter(pts_x, pts_y, s=2.6, color=cmap_colors[i], alpha=0.85, zorder=3)
    ax.text(cx, cloud_y - 0.62, labels[i], ha="center", va="center", fontsize=10.5,
            fontstyle="italic", color=GREY_TEXT)
    if i < n_clouds - 1:
        arrow(cx + 0.42, cloud_y, cloud_xs[i+1] - 0.42, cloud_y, color="#3a6bb5", lw=1.6)

# reverse diffusion dashed arrow beneath
rev_y = cloud_y - 1.15
arrow(diff_x + diff_w - 1.3, rev_y, diff_x + 1.1, rev_y, color="#3a6bb5", lw=1.8, style="-|>")
ax.plot([diff_x + diff_w - 1.3, diff_x + 1.1], [rev_y, rev_y], linestyle=(0,(4,3)),
        color="#3a6bb5", linewidth=1.4, zorder=3.4)
ax.text(diff_x + diff_w/2, rev_y - 0.35, "Training / Denoising  (reverse diffusion)",
        ha="center", va="center", fontsize=10, color="#3a6bb5")

# conditioning note
ax.text(diff_x + diff_w/2, diff_y + 0.4, "Diffusion model  —  conditioned on fused latent $z_j$",
        ha="center", va="center", fontsize=10, color="#4a4a4a", style="italic")

# ---------------------------------------------------------------
# OUTPUT
# ---------------------------------------------------------------
arrow(diff_x + diff_w + 0.05, center_y, diff_x + diff_w + 0.75, center_y)

out_x = diff_x + diff_w + 0.8
mini_table(out_x, center_y - 1.075, 2.15, 2.15,
            cols=["F1","F2","..","Fn"],
            rows_labels=["r1","r2","rm"],
            values=[["1.1","3.2","..","7.6"],["0.6","-1.0","..","2.1"],["..","..","..",".."]],
            title_text="Synthetic data",
            subtitle_text="tabular")

# ---------------------------------------------------------------
# BOTTOM LABEL STRIP (plain text, aligned under each stage above — no boxes)
# ---------------------------------------------------------------
by = 0.15

labels_row = [
    (1.35, "Patient data\n(tabular)"),
    (3.76, "VAE encoders"),
    (5.75, "Latents  $z_1, z_2$"),
    (fus_x + fus_w/2, "Fusion\n(cross-attn.)"),
    (diff_x + diff_w/2, "Diffusion model"),
    (out_x + 1.075, "Synthetic data"),
]

for cx, txt in labels_row:
    ax.text(cx, by, txt, ha="center", va="center", fontsize=13, fontweight="bold",
            color=CHIP_TEXT, linespacing=1.3)

for i in range(len(labels_row) - 1):
    x1 = labels_row[i][0] + 0.9
    x2 = labels_row[i+1][0] - 0.9
    if x2 > x1:
        arrow(x1, by, x2, by, lw=1.4, color="#9fb8d6")

plt.tight_layout()
plt.savefig("deepsynth_architecture.png", dpi=200, bbox_inches="tight", facecolor="white")
print("saved")
