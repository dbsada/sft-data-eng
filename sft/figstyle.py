"""One look for every figure in the study, matching the slides.

Applied at the top of each results notebook and by the cross-task script, so the three tasks and
the comparison figures share type sizes, palette and chart junk policy.

    from sft.figstyle import apply
    apply()
"""

from __future__ import annotations

import matplotlib


PUBLISHED = "#bdbdbd"
PUBLISHED_4BIT = "#e6e6e6"
TRAINED = "#1f77b4"
TRAINED_4BIT = "#9ecae1"
TRACE = "#d95f02"
TRACE_4BIT = "#fdb87d"
GRID = "#e8e8e8"
AXIS = "#444444"


def apply() -> None:
    matplotlib.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["cmss10", "DejaVu Sans"],
        "mathtext.fontset": "cm",
        "axes.unicode_minus": False,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titlepad": 8,
        "axes.labelsize": 9,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "figure.titlesize": 10,
        "savefig.facecolor": "white",
        "savefig.dpi": 160,
        "figure.autolayout": False,
    })
