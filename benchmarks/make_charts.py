"""
Read results/results.csv and draw the report charts (PNG files in results/).

Usage:
    python3 benchmarks/make_charts.py
"""

import csv
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")

# Fixed color per version (colorblind-checked palette, fixed order).
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GRAY, TEXT = "#9c9c9c", "#333333"
MARKERS = {"o": BLUE, "s": ORANGE, "^": AQUA, "D": YELLOW}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRAY,
    "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
})


def load():
    data = defaultdict(lambda: defaultdict(dict))
    with open(os.path.join(RESULTS, "results.csv")) as f:
        for row in csv.DictReader(f):
            data[row["experiment"]][row["version"]][int(row["size"])] = float(row["seconds"])
    return data


def line(ax, xs, ys, label, color, marker, dy=0):
    ax.plot(xs, ys, color=color, lw=2, marker=marker, ms=8,
            markeredgecolor="white", markeredgewidth=1.5, label=label)
    # Direct label at the end of each line, in text color.
    ax.annotate(label, (xs[-1], ys[-1]), xytext=(8, dy), textcoords="offset points",
                va="center", fontsize=9, color=TEXT)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, name), dpi=200)
    plt.close(fig)
    print("saved", name)


def chart_containers(d):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    # dy nudges the end labels of the two lines that finish close together.
    series = [("linked_shuffled", "Linked list (shuffled links)", ORANGE, "s", 0),
              ("linked_sequential", "Linked list (sequential links)", YELLOW, "D", 7),
              ("python_list", "Python list", AQUA, "^", -7),
              ("numpy_array", "NumPy array (contiguous)", BLUE, "o", 0)]
    for key, label, color, marker, dy in series:
        xs = sorted(d[key])
        line(ax, xs, [d[key][x] * 1e3 for x in xs], label, color, marker, dy)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Number of elements (N)"); ax.set_ylabel("Time to sum all elements (ms, log scale)")
    ax.set_xlim(right=max(xs) * 12)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    save(fig, "fig_e1_containers.png")


def chart_particles(d):
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    for key, label, color, marker in [("aos_objects", "AoS: list of Particle objects", ORANGE, "s"),
                                      ("soa_numpy", "SoA: one NumPy array per field", BLUE, "o")]:
        xs = sorted(d[key])
        line(ax, xs, [d[key][x] * 1e3 for x in xs], label, color, marker)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Number of particles (N)"); ax.set_ylabel("Time per update step (ms, log scale)")
    ax.set_xlim(right=max(xs) * 15)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    save(fig, "fig_e2_particles.png")


def chart_access(d3a, d3b):
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    mb_a = sorted(d3a["row_wise"])
    xa = [n * n * 8 / 2**20 for n in mb_a]
    ya = [d3a["column_wise"][n] / d3a["row_wise"][n] for n in mb_a]
    nb = sorted(d3b["sequential"])
    xb = [n * 8 / 2**20 for n in nb]
    yb = [d3b["random"][n] / d3b["sequential"][n] for n in nb]
    line(ax, xa, ya, "Column-wise vs. row-wise", ORANGE, "s")
    line(ax, xb, yb, "Random vs. sequential order", BLUE, "o")
    ax.axhline(1, color=GRAY, lw=1, ls="--")
    ax.annotate("1x = no penalty", (xb[0], 1), xytext=(0, -12), textcoords="offset points",
                fontsize=8, color=TEXT)
    ax.set_xscale("log")
    ax.set_xlabel("Data size (MB, log scale)")
    ax.set_ylabel("Slowdown from poor locality (x)")
    ax.set_xlim(right=max(xa + xb) * 25)
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    save(fig, "fig_e3_access_patterns.png")


def diagram_layouts():
    """Concept figure: how each layout sits in memory."""
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 4.6))
    # --- Top: linked list vs. array ---
    ax = axes[0]
    ax.set_xlim(0, 16); ax.set_ylim(0, 4); ax.axis("off")
    ax.set_title("(a) Linked list (scattered nodes) vs. contiguous array", fontsize=10, loc="left")
    spots = [(0.3, 2.6), (6.5, 3.1), (3.1, 2.4), (10.2, 2.9), (8.0, 2.3), (13.0, 2.7)]
    for i, (x, y) in enumerate(spots):
        ax.add_patch(plt.Rectangle((x, y), 1.5, 0.7, fc="#fde3d6", ec=ORANGE, lw=1.5))
        ax.text(x + 0.75, y + 0.35, f"v{i}", ha="center", va="center", fontsize=8)
        if i + 1 < len(spots):
            nx, ny = spots[i + 1]
            ax.annotate("", (nx, ny + 0.35), (x + 1.5, y + 0.35),
                        arrowprops=dict(arrowstyle="->", color=GRAY, lw=1))
    for i in range(12):
        ax.add_patch(plt.Rectangle((0.3 + i * 1.0, 0.4), 1.0, 0.7, fc="#d6e7fb", ec=BLUE, lw=1.5))
        ax.text(0.8 + i, 0.75, f"v{i}", ha="center", va="center", fontsize=8)
    ax.text(12.6, 0.75, "one cache line = 8 values", va="center", fontsize=8, color=TEXT)
    ax.plot([0.3, 8.3], [0.25, 0.25], color=BLUE, lw=2)

    # --- Bottom: AoS vs. SoA ---
    ax = axes[1]
    ax.set_xlim(0, 16); ax.set_ylim(0, 4); ax.axis("off")
    ax.set_title("(b) Array of Structures (AoS) vs. Structure of Arrays (SoA)", fontsize=10, loc="left")
    fields = ["x", "y", "z", "vx", "vy", "vz", "m"]
    for p in range(2):
        for j, f in enumerate(fields):
            hot = f == "x"
            ax.add_patch(plt.Rectangle((0.3 + (p * 7 + j) * 0.75, 2.6), 0.75, 0.7,
                                       fc="#fde3d6" if hot else "white", ec=ORANGE, lw=1.2))
            ax.text(0.675 + (p * 7 + j) * 0.75, 2.95, f"{f}{p}", ha="center", va="center", fontsize=6.5)
    ax.text(11.2, 2.95, "AoS: x values are far apart", va="center", fontsize=8, color=TEXT)
    for row, f in enumerate(["x", "vx"]):
        for i in range(8):
            ax.add_patch(plt.Rectangle((0.3 + i * 1.0, 1.3 - row * 0.95), 1.0, 0.7,
                                       fc="#d6e7fb" if f == "x" else "white", ec=BLUE, lw=1.2))
            ax.text(0.8 + i, 1.65 - row * 0.95, f"{f}{i}", ha="center", va="center", fontsize=7)
    ax.text(8.6, 1.65, "SoA: all x values side by side", va="center", fontsize=8, color=TEXT)
    ax.text(8.6, 0.7, "(one array per field)", va="center", fontsize=8, color=TEXT)
    save(fig, "fig_layout_diagram.png")


def main():
    d = load()
    chart_containers(d["E1_containers"])
    chart_particles(d["E2_particles"])
    chart_access(d["E3a_traversal"], d["E3b_gather"])
    diagram_layouts()
    chart_study_taxonomy()



def chart_study_taxonomy():
    """Figure of the root-cause shares reported by Azad et al. (2023)."""
    cats = ["Inefficient algorithm /\ndata structure", "Inefficient code for\nmicro-architecture",
            "Missing or inefficient\nparallelism", "Inefficient memory\nmanagement",
            "Inefficient concurrency\ncontrol", "Other"]
    pct = [39.3, 31.2, 14.5, 7.0, 3.8, 4.2]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    y = list(range(len(cats)))[::-1]
    ax.set_axisbelow(True)
    ax.barh(y, pct, color=BLUE, height=0.6)
    for yi, p in zip(y, pct):
        ax.text(p + 0.6, yi, f"{p:.1f}%", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(y); ax.set_yticklabels(cats, fontsize=9)
    ax.set_xlabel("Share of the 186 performance bugs (%)")
    ax.set_xlim(0, 45); ax.grid(axis="y", visible=False)
    save(fig, "fig_study_taxonomy.png")


if __name__ == "__main__":
    main()
