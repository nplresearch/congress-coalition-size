"""
plot_configs.py

Single source of truth for figure styling, shared colours / size classes,
and (a), (b), (c)... panel labels. Put this file in the same folder as the
notebooks (next to load_hypergraphs.py) and use it from a notebook with:

    from plot_configs import *
    set_style("fig4")

The names passed to set_style are the keys of FIGURE_OVERRIDES below:
    "fig1"  MAIN_dataset_overview.ipynb
    "fig2"  MAIN_homophily.ipynb (and the EXTRA homophily notebooks)
    "fig3"  MAIN_simpliciality_multiplicity.ipynb
    "fig4"  MAIN_temporality.ipynb
    "EXTRA_size_and_success_by_demographic"  EXTRA_size_and_success_by_demographic.ipynb
Notebooks that call set_style() with no name use the shared style only.

KEY IDEA
--------
LaTeX's \\includegraphics scales the *entire* PDF (panels + text) by a
single factor to hit the target linewidth. So two labels will look the
same size on the page if and only if:

    fontsize_pt / figure_width_in

is the same for every figure. It does NOT matter what that ratio actually
is -- only that it's constant across all your figures. The simplest way
to guarantee this is to fix a single FIGWIDTH (inches) that you use for
every full-width figure, and a single LABEL_FONTSIZE (points) that you
use for every label.

Similarly, label *position* relative to each panel's corner should be a
fixed physical offset (in points), not a fraction of that panel's own
axes -- otherwise a short/wide panel and a tall/narrow panel end up with
visibly different label placement even though the code "looks" the same.
"""

import string

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.transforms import ScaledTranslation

__all__ = [
    "FIGWIDTH", "LETTER_LABEL_FONTSIZE", "PANEL_LABEL_DX_PT", "PANEL_LABEL_DY_PT",
    "LABEL_WEIGHT", "BASE_RCPARAMS", "FIGURE_OVERRIDES", "set_style", "label_panels",
    "CHAMBER_NAMES", "CHAMBER_COLORS", "CHAMBER_SIZE_PALETTE", "CHAMBER_SEATS",
    "CHAMBER_SIZE_CLASS_STARTS", "SIZE_CLASS_STRATEGY", "SIZE_CLASS_NAMES",
    "chamber_bill_sizes", "size_class_boundaries", "size_class_starts",
    "size_interval_label", "integer_bin_intervals", "size_bin_labels", "chamber_size_bands",
    "DEMOCRAT_COLOR", "REPUBLICAN_COLOR", "MALE_COLOR", "FEMALE_COLOR",
]

# ---------------------------------------------------------------------
# GLOBAL CONSTANTS
# ---------------------------------------------------------------------
FIGWIDTH = 24.0               # inches; the width of the full-width figures (MAIN notebooks)
LETTER_LABEL_FONTSIZE = 25    # pt
PANEL_LABEL_DX_PT = -50       # tune based on how far your y-axis label sticks out
PANEL_LABEL_DY_PT = 10
LABEL_WEIGHT = "bold"

# ---------------------------------------------------------------------
# CHAMBERS: names and colours (shared by the MAIN and EXTRA notebooks)
# ---------------------------------------------------------------------
CHAMBER_NAMES = {"H": "House of Representatives", "S": "Senate"}

# One shade per size class, light (small) to dark (large).
CHAMBER_SIZE_PALETTE = {
    "H": ["#fdb863", "#e08214", "#b35806", "#7f3b08"],
    "S": ["#b2abd2", "#8073ac", "#542788", "#2d004b"],
}

# Main colour of each chamber (the second shade of its palette).
CHAMBER_COLORS = {"H": "#e08214", "S": "#8073ac"}

# ---------------------------------------------------------------------
# SPONSOR GROUPS: party and gender colours (MAIN_homophily, EXTRA_size_and_success_by_demographic)
# ---------------------------------------------------------------------
DEMOCRAT_COLOR = "#5D78FE"
REPUBLICAN_COLOR = "#FF626F"
MALE_COLOR = "#D9A14E"
FEMALE_COLOR = "#2997B0"

# ---------------------------------------------------------------------
# BILL-SIZE CLASSES: solo / small / medium / large, computed from the data
# ---------------------------------------------------------------------
# Used by the SI plots (EXTRA_bill_type_analyis, EXTRA_policy_area_analysis),
# MAIN_temporality and the size-class option of MAIN_homophily; the other
# figures compute their own size bins. Sizes count the sponsor, so a solo bill
# has size 1. Each class ends where the next one starts; the last one ends at
# the largest observed size (see chamber_size_bands).
#
# The rule that splits the sizes lives here, in size_class_boundaries, and is
# shared with hyperedge_size_bands.ipynb, which plots and compares the four
# strategies. SIZE_CLASS_STRATEGY is the one the figures use. Nothing has to be
# copied by hand: CHAMBER_SIZE_CLASS_STARTS is filled from the data the first
# time a chamber is looked up.
#
# Data: all bills of the chamber, Congresses 93-118 pooled (singletons, extra
# parties, territories and reintroductions all included).
SIZE_CLASS_STRATEGY = "quantile"
SIZE_CLASS_NAMES = ["Solo Bills", "Small Bills", "Medium Bills", "Large Bills"]
CHAMBER_SEATS = {"H": 435, "S": 100}


def chamber_bill_sizes(chamber, initial=93, final=118):
    """Sizes (sponsor + cosponsors) of all bills of a chamber, Congresses pooled."""
    from load_hypergraphs import load_congress_hypergraph_giant   # all include_* options True by default
    H = load_congress_hypergraph_giant(chamber, initial, final)
    sizes = np.array([len(H.edges.members(e)) for e in H.edges])
    return sizes[sizes > 0]


def size_class_boundaries(strategy, chamber, sizes=None):
    """Last size of the small class (b1) and of the medium class (b2):
    solo = [1], small = [2, b1], medium = [b1+1, b2], large = [b2+1, largest size].
      'passage_prob'    - fixed institutional cut-offs (House 29 / 213, Senate 26 / 53);
      'log'             - equal intervals in log size between 2 and the number of seats;
      'quantile'        - terciles of the non-solo sizes (nearest observed sizes); needs `sizes`;
      'fixed_fractions' - a quarter and a half of the number of seats."""
    N = CHAMBER_SEATS[chamber]
    if strategy == "passage_prob":
        b1, b2 = {"H": (29, 213), "S": (26, 53)}[chamber]
    elif strategy == "log":
        edges = np.logspace(np.log10(2), np.log10(N), num=4)
        b1, b2 = int(np.floor(edges[1])), int(np.floor(edges[2]))
    elif strategy == "quantile":
        non_solo = np.asarray(sizes)[np.asarray(sizes) >= 2]
        q1, q2 = np.quantile(non_solo, [1/3, 2/3], method="nearest")
        b1, b2 = int(q1), int(q2)
    elif strategy == "fixed_fractions":
        b1, b2 = N // 4, N // 2
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    # Safety bounds, so that every class holds at least one size: 2 <= b1 < b2 < N
    b1 = max(2, b1)
    b2 = min(N - 1, max(b1 + 1, b2))
    return b1, b2


def size_class_starts(chamber, strategy=SIZE_CLASS_STRATEGY, sizes=None):
    """{class name: first size of the class}, e.g.
    {'Solo Bills': 1, 'Small Bills': 2, 'Medium Bills': 6, 'Large Bills': 20}.
    The bill sizes are read from the data when the strategy needs them and none are given."""
    if strategy == "quantile" and sizes is None:
        sizes = chamber_bill_sizes(chamber)
    b1, b2 = size_class_boundaries(strategy, chamber, sizes)
    return dict(zip(SIZE_CLASS_NAMES, [1, 2, b1 + 1, b2 + 1]))


class _SizeClassStarts(dict):
    """Behaves like {'H': {...}, 'S': {...}}, but computes a chamber's classes
    (size_class_starts with SIZE_CLASS_STRATEGY) the first time it is looked up,
    and keeps them for the rest of the session."""
    def __missing__(self, chamber):
        if chamber not in CHAMBER_SEATS:
            raise KeyError(chamber)
        self[chamber] = size_class_starts(chamber)
        return self[chamber]


CHAMBER_SIZE_CLASS_STARTS = _SizeClassStarts()


# ---------------------------------------------------------------------
# HYPEREDGE-SIZE INTERVALS: always shown as [first size–last size]
# ---------------------------------------------------------------------
def size_interval_label(first, last):
    """'[first–last]': the first and last hyperedge size in the interval;
    '[n]' when the interval holds a single size (e.g. solo bills: '[1]')."""
    if int(first) == int(last):
        return f"[{int(first)}]"
    return f"[{int(first)}–{int(last)}]"


def integer_bin_intervals(edges):
    """(first, last) integer sizes of each bin of pd.cut / pd.qcut with these
    edges (bins closed on the right, the lowest edge included)."""
    edges = np.asarray(edges, dtype=float)
    out = []
    for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        first = int(np.ceil(a)) if i == 0 else int(np.floor(a)) + 1
        out.append((first, int(np.floor(b))))
    return out


def size_bin_labels(edges):
    """'[first–last]' label of each bin of pd.cut / pd.qcut with these edges."""
    return [size_interval_label(a, b) for a, b in integer_bin_intervals(edges)]


def chamber_size_bands(chamber, max_size):
    """Size classes of a chamber as ({label: (first, last)}, {label: colour}),
    e.g. 'Solo Bills [1]', 'Small Bills [2–5]'. `max_size` is the last size of the last class."""
    names = list(CHAMBER_SIZE_CLASS_STARTS[chamber])
    firsts = list(CHAMBER_SIZE_CLASS_STARTS[chamber].values())
    lasts = [f - 1 for f in firsts[1:]] + [int(max_size)]
    bands = {f"{name} {size_interval_label(a, b)}": (a, b)
             for name, a, b in zip(names, firsts, lasts)}
    colors = dict(zip(bands, CHAMBER_SIZE_PALETTE[chamber]))
    return bands, colors


# ---------------------------------------------------------------------
# RCPARAMS
# BASE_RCPARAMS is the shared style. FIGURE_OVERRIDES lists, per figure
# (see the notebook of each key at the top of this file), the values that
# notebook sets differently. Delete an entry to make that figure follow the
# shared style.
# ---------------------------------------------------------------------
BASE_RCPARAMS = {
    "text.usetex": False,
    "font.size": 18,          # base size; everything below inherits from this unless overridden
    "axes.labelsize": 18,     # x/y axis labels (ax.set_xlabel/set_ylabel with no explicit fontsize)
    "axes.titlesize": 14,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "legend.fontsize": 16,
}

FIGURE_OVERRIDES = {
    "fig1": {},
    "fig2": {
        "font.size": 12,
        "axes.labelsize": 16,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
    },
    "fig3": {"axes.titlesize": 16},
    "fig4": {"legend.fontsize": 12},
    "EXTRA_size_and_success_by_demographic": {"font.size": 10, "legend.fontsize": 12},
}


def set_style(figure=None):
    """Apply BASE_RCPARAMS, then the overrides for `figure` (a key of FIGURE_OVERRIDES, e.g. "fig3")."""
    plt.rcParams.update(BASE_RCPARAMS)
    if figure is not None:
        plt.rcParams.update(FIGURE_OVERRIDES[figure])


def label_panels(fig, axes, labels=None, fontsize=LETTER_LABEL_FONTSIZE,
                 dx_pt=PANEL_LABEL_DX_PT, dy_pt=PANEL_LABEL_DY_PT,
                 fontweight=LABEL_WEIGHT, start="a"):
    """
    Add panel labels at a fixed physical offset from the top-left corner
    of each axes -- independent of that axes' size or aspect ratio.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
    axes : list of Axes
        Axes to label, in the order you want them labeled.
    labels : list of str, optional
        Custom label strings. Defaults to "(a)", "(b)", ...
    fontsize : float
        Label font size in points. Keep this fixed across all figures.
    dx_pt, dy_pt : float
        Offset, in points, from the axes' top-left corner (data coords
        (0,1) in axes-fraction). Negative dx moves left of the panel,
        positive dy moves above it. Because this is a *point* offset
        (via ScaledTranslation + fig.dpi_scale_trans), it stays visually
        identical no matter the panel's width/height.
    fontweight : str
    start : str
        First letter to use (default 'a'), in case a figure continues
        the lettering from a previous one.

    Returns
    -------
    list of the Text artists created (in case you want to tweak them).
    """
    if labels is None:
        start_idx = string.ascii_lowercase.index(start)
        letters = string.ascii_lowercase[start_idx:start_idx + len(axes)]
        labels = [f"({l})" for l in letters]

    texts = []
    for ax, lab in zip(axes, labels):
        offset = ScaledTranslation(dx_pt / 72.0, dy_pt / 72.0,
                                   fig.dpi_scale_trans)
        t = ax.text(0, 1, lab,
                    transform=ax.transAxes + offset,
                    fontsize=fontsize, fontweight=fontweight,
                    ha="left", va="bottom")
        texts.append(t)
    return texts
