"""One visual theme for every chart the analysis service renders (matplotlib and Plotly),
matching the dashboard's design tokens.

Categorical order is fixed (never cycled); validated for colour-vision deficiency
against a white surface. Slots 3–5 sit below 3:1 contrast, so charts that use them
keep visible labels or legends.
"""

PRIMARY = "#1f5fae"
CATEGORICAL = ["#1f5fae", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEQUENTIAL_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
POSITIVE = "#008300"
NEGATIVE = "#e34948"
NEUTRAL = "#8a94a6"
TEXT = "#0f172a"
TEXT_MUTED = "#526077"
GRID = "#e3e8ef"
SURFACE = "#ffffff"
FONT_STACK = ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans", "sans-serif"]


def apply_matplotlib():
    try:
        import matplotlib as mpl
        from cycler import cycler
    except Exception:
        return
    mpl.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.family": "sans-serif",
        "font.sans-serif": FONT_STACK,
        "font.size": 10,
        "text.color": TEXT,
        "axes.labelcolor": TEXT_MUTED,
        "axes.titlesize": 12,
        "axes.titleweight": "semibold",
        "axes.titlecolor": TEXT,
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "axes.edgecolor": GRID,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": TEXT_MUTED,
        "ytick.color": TEXT_MUTED,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.prop_cycle": cycler(color=CATEGORICAL),
        "lines.linewidth": 2,
        "patch.edgecolor": SURFACE,
        "patch.linewidth": 1,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "image.cmap": "Blues",
        "figure.titleweight": "semibold",
        "figure.titlesize": 13,
    })


def apply_plotly():
    try:
        import plotly.graph_objects as go
        import plotly.io as pio
    except Exception:
        return
    axis = dict(gridcolor=GRID, linecolor=GRID, zerolinecolor=GRID, tickfont=dict(color=TEXT_MUTED),
                title=dict(font=dict(color=TEXT_MUTED)))
    template = go.layout.Template(pio.templates["plotly_white"])
    template.layout.update(
        colorway=CATEGORICAL,
        font=dict(family=", ".join(FONT_STACK), size=12, color=TEXT),
        title=dict(font=dict(size=16, color=TEXT), x=0.02, xanchor="left"),
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        xaxis=axis,
        yaxis=axis,
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        colorscale=dict(sequential=[[i / (len(SEQUENTIAL_BLUE) - 1), c] for i, c in enumerate(SEQUENTIAL_BLUE)]),
        bargap=0.15,
    )
    pio.templates["extrabrain"] = template
    pio.templates.default = "extrabrain"


def apply():
    apply_matplotlib()
    apply_plotly()
