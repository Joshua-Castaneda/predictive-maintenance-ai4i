"""Shared chart style: one neutral ink, one structural slate, one accent."""
import matplotlib

matplotlib.use("Agg")  # no display needed; makes runs identical on every machine
import matplotlib.pyplot as plt  # noqa: E402

INK = "#222222"     # text
SLATE = "#6B7680"   # default data color
LIGHT = "#C9CED3"   # secondary / context data
ACCENT = "#B3122E"  # the one thing to look at (failures, the chosen model)
GRID = "#E6E8EA"

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelcolor": INK,
    "axes.edgecolor": LIGHT,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "legend.frameon": False,
})


def save(fig, path) -> None:
    """Save a figure without the software-version stamp, then close it."""
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
