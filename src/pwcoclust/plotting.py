"""Figures: SEM-Gibbs traces (paper Fig. 1) and reordered co-clustering heatmaps (paper Fig. 2).

Figure text is in French (the figures go into French slides and a poster).

Encoding used in every figure of the repository:
* colour = row cluster g (fixed order, never cycled; the first three hues are
  validated colour-blind safe as a set),
* line style = column cluster (by means or by variances),
* thin grey lines = true values, when known.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

# Categorical slots, used in this order and never cycled.
ROW_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2",
              "#ec4647"]
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"
TRUTH = "#9a9a9a"
LINESTYLES = ["-", (0, (5, 2)), (0, (1.5, 1.5)), (0, (6, 2, 1.5, 2)), (0, (3, 1, 1, 1, 1, 1))]

# Diverging map (blue <-> grey <-> red), equal steps on each arm, centred on 0.
DIVERGING = LinearSegmentedColormap.from_list(
    "pw_diverging", ["#0e3d7e", "#257de0", "#efefef", "#ec4647", "#9b1c1d"])


def use_style(font_size: float = 14) -> None:
    """Matplotlib defaults for slides and poster (font >= 14 pt, recessive axes)."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": font_size,
        "axes.titlesize": font_size,
        "axes.labelsize": font_size,
        "xtick.labelsize": font_size - 2,
        "ytick.labelsize": font_size - 2,
        "legend.fontsize": font_size - 2,
        "text.color": INK,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "grid.linestyle": "-",
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "lines.linewidth": 2.0,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "legend.frameon": False,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def savefig(fig, path_stem: str | Path) -> None:
    """Save ``fig`` as vector PDF (slides) and PNG (README)."""
    path_stem = Path(path_stem)
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path_stem.with_suffix(".png"), bbox_inches="tight", dpi=150)


def _suptitle(fig, title):
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=mpl.rcParams["font.size"] + 2)


# --------------------------------------------------------------------- traces
def plot_traces(trace: dict, n_burn: int, theta_true: dict | None = None,
                title: str | None = None):
    """Five panels as in Fig. 1 of the paper: mu, sig2, pi, rho_mu, rho_sig along the iterations.

    For colours to mean the true row clusters, relabel the trace on the truth
    first (:func:`pwcoclust.relabel_trace` with :func:`pwcoclust.perms_to_truth`).
    """
    it = np.arange(1, trace["pi"].shape[0] + 1)
    G, Lmu = trace["mu"].shape[1:]
    Lsig = trace["sig2"].shape[2]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), constrained_layout=True)
    axes = axes.ravel()

    def truth(ax, values):
        for v in np.ravel(values):
            ax.axhline(v, color=TRUTH, lw=0.9, zorder=1)

    def burn(ax):
        ax.axvline(n_burn + 0.5, color=AXIS, lw=1.0, zorder=1)

    panels = [("mu", r"(a) moyennes $\mu_{g\ell_\mu}$"),
              ("sig2", r"(b) variances $\sigma^2_{g\ell_\Sigma}$")]
    for ax, (key, label) in zip(axes[:2], panels):
        for g in range(G):
            for l in range(trace[key].shape[2]):
                ax.plot(it, trace[key][:, g, l], color=ROW_COLORS[g], ls=LINESTYLES[l % 5],
                        zorder=3)
        if theta_true is not None:
            truth(ax, theta_true[key])
        burn(ax)
        ax.set_title(label, loc="left")

    ax = axes[2]
    for g in range(G):
        ax.plot(it, trace["pi"][:, g], color=ROW_COLORS[g], zorder=3)
    if theta_true is not None:
        truth(ax, theta_true["pi"])
    burn(ax)
    ax.set_title(r"(c) proportions des lignes $\pi_g$", loc="left")

    if "rho_joint" in trace:
        col_panels = [("rho_joint", r"(d) loi jointe $\rho_{\ell_\mu \ell_\Sigma}$")]
    else:
        col_panels = [("rho_mu", r"(d) proportions $\rho^\mu_{\ell_\mu}$"),
                      ("rho_sig", r"(e) proportions $\rho^\Sigma_{\ell_\Sigma}$")]
    for ax, (key, label) in zip(axes[3:5], col_panels):
        series = trace[key].reshape(len(it), -1)
        for l in range(series.shape[1]):
            ax.plot(it, series[:, l], color=INK_2, ls=LINESTYLES[l % 5], zorder=3)
        if theta_true is not None and key in theta_true:
            truth(ax, theta_true[key])
        burn(ax)
        ax.set_title(label, loc="left")
    if "rho_joint" in trace:
        axes[4].set_visible(False)

    for ax in axes[:5]:
        ax.set_xlabel("itération")
        ax.set_xlim(0, it[-1] + 1)

    # Legend panel: the encoding, stated once.
    leg = axes[5]
    leg.axis("off")
    handles = [Line2D([], [], color=ROW_COLORS[g], label=f"groupe de lignes {g + 1}")
               for g in range(G)]
    handles += [Line2D([], [], color=INK_2, ls=LINESTYLES[l % 5],
                       label=f"groupe de colonnes {l + 1}") for l in range(max(Lmu, Lsig))]
    handles += [Line2D([], [], color=TRUTH, lw=0.9, label="valeur vraie"),
                Line2D([], [], color=AXIS, lw=1.0, label=f"fin de la chauffe ({n_burn} it.)")]
    leg.legend(handles=handles, loc="center left")
    _suptitle(fig, title)
    return fig


# ------------------------------------------------------------------ heatmaps
def _block_edges(sorted_labels):
    """Positions of the boundaries between consecutive blocks of a sorted label vector."""
    return np.flatnonzero(np.diff(sorted_labels)) + 0.5


def _centres(sorted_labels):
    vals = np.unique(sorted_labels)
    return vals, [np.flatnonzero(sorted_labels == v).mean() for v in vals]


def _heat(ax, data, vmax, title, row_labels=None, col_labels=None):
    """Heatmap; ``row_labels``/``col_labels`` are sorted label vectors (blocks get white gaps)."""
    im = ax.imshow(data, aspect="auto", cmap=DIVERGING, vmin=-vmax, vmax=vmax,
                   interpolation="nearest")
    ax.set_title(title, loc="left")
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    if row_labels is not None:
        for e in _block_edges(row_labels):
            ax.axhline(e, color=SURFACE, lw=2.0)
        vals, pos = _centres(row_labels)
        ax.set_yticks(pos, [str(v + 1) for v in vals])
    if col_labels is not None:
        for e in _block_edges(col_labels):
            ax.axvline(e, color=SURFACE, lw=2.0)
        vals, pos = _centres(col_labels)
        ax.set_xticks(pos, [str(v) for v in vals])
    ax.tick_params(length=0)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    return im


def plot_coclustering(x: np.ndarray, z: np.ndarray, wmu: np.ndarray, wsig: np.ndarray,
                      Lmu: int, Lsig: int, title: str | None = None):
    """Four panels as in Fig. 2 of the paper: raw data, combined, by means, by variances.

    Rows are sorted by row cluster (numbers on the left). Columns are sorted by
    column cluster by means, by variances, or by combination, in the order of
    the paper: (1,1), (2,1), ..., (Lmu,1), (1,2), ... White gaps separate the blocks.
    """
    vmax = float(np.quantile(np.abs(x), 0.99))
    r = np.argsort(z, kind="stable")
    zs = z[r]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    _heat(axes[0, 0], x, vmax, "(a) données, ordre d'origine")

    comb = wsig * Lmu + wmu
    c = np.argsort(comb, kind="stable")
    im = _heat(axes[0, 1], x[r][:, c], vmax, r"(b) combinées $(\ell_\mu, \ell_\Sigma)$", zs,
               comb[c])
    vals, pos = _centres(comb[c])
    axes[0, 1].set_xticks(pos, [f"{v % Lmu + 1},{v // Lmu + 1}" for v in vals])

    c = np.argsort(wmu, kind="stable")
    _heat(axes[1, 0], x[r][:, c], vmax, r"(c) par moyennes $\ell_\mu$", zs, wmu[c] + 1)

    c = np.argsort(wsig, kind="stable")
    _heat(axes[1, 1], x[r][:, c], vmax, r"(d) par variances $\ell_\Sigma$", zs, wsig[c] + 1)

    for ax in (axes[0, 1], axes[1, 0], axes[1, 1]):
        ax.set_ylabel("groupe de lignes")
    cb = fig.colorbar(im, ax=axes, shrink=0.6, pad=0.02)
    cb.outline.set_visible(False)
    cb.set_label(r"$x_{ij}$")
    _suptitle(fig, title)
    return fig
