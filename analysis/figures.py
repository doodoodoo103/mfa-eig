"""Plot the fidelity, tree accuracy, and correlated-block experiments."""

import argparse
import os
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from analysis.aggregate import B90_METHODS, CORRELATIONS, DELTAS, DEPTHS, T3, Results


FIG1_METHODS = B90_METHODS[:2] + ("Matched-diagonal order",) + B90_METHODS[2:]
FIG1_STYLES = (
    ("#666666", "--"), ("#8f561a", ":"), ("#c68139", "-."),
    ("#644b9f", "--"), ("#b23a73", ":"), ("#207b67", "--"),
    ("#478b9c", "-."), ("#244db3", "-"), ("#ab251d", "-"),
)
DATASET_NAMES = {
    "IndianPines": "Indian Pines", "PaviaU": "Pavia University",
    "lung": "Lung", "Prostate_GE": "Prostate-GE",
}


def save(fig, directory, name):
    for ext in ("png", "pdf"):
        fig.savefig(directory / f"{name}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def fidelity(store, directory):
    fig, axes = plt.subplots(3, 3, figsize=(13, 8.5), sharey=True, layout="constrained")
    for ax, dataset in zip(axes.flat, T3):
        any_curves = False
        for method, (color, style) in zip(FIG1_METHODS, FIG1_STYLES):
            values = [store.method(method, dataset, seed) for seed in range(3)]
            available = [curve for curve in values if curve is not None]
            if not available:
                continue
            curve = np.mean(available, axis=0)
            ax.plot(np.arange(1, len(curve) + 1), curve, color=color, linestyle=style,
                    linewidth=2.2 if method.startswith("MFA-EIG") else 1.4)
            any_curves = True
        if not any_curves:
            ax.text(.5, .5, "No results", transform=ax.transAxes, ha="center", va="center")
        ax.set_title(DATASET_NAMES.get(dataset, dataset))
        ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
        ax.set_ylim(0, 1.03)
        ax.grid(alpha=.2)
    handles = [Line2D([], [], label=m, color=c, linestyle=s)
               for m, (c, s) in zip(FIG1_METHODS, FIG1_STYLES)]
    fig.legend(handles=handles, loc="outside upper center", ncols=3, frameon=False)
    fig.supxlabel("Features acquired")
    fig.supylabel("Fidelity to the full-feature MFA decision")
    save(fig, directory, "fig1_fidelity")


def tree(store, directory):
    fig, axes = plt.subplots(3, 3, figsize=(12.5, 8.5), sharey=True, layout="constrained")
    methods = (
        ("adaptive_eig", "Greedy MFA-EIG", "#244db3", "-"),
        ("static_eig", "Static EIG", "#ab251d", "--"),
        ("tree_search", "Tree search", "#207b67", "-."),
    )
    for i, depth in enumerate(DEPTHS):
        for j, delta in enumerate(DELTAS):
            ax = axes[i, j]
            rows = [store.tree(depth, delta, seed) for seed in range(3)]
            rows = [row for row in rows if row]
            B = rows[0]["D"] if rows else 2 * (2**depth - 1)
            steps = np.arange(1, B + 1)
            ax.plot(steps, np.minimum(1, .5 + steps / (2**depth)),
                    color="#555555", linestyle=":", linewidth=1.1)
            for key, _, color, style in methods:
                values = [row["curves"][key] for row in rows if key in row["curves"]]
                if values:
                    ax.plot(steps, np.mean(values, axis=0), color=color, linestyle=style, linewidth=1.7)
            if not rows:
                ax.text(.5, .45, "No results", transform=ax.transAxes, ha="center", va="center")
            ax.axvline(depth, color="#888888", linewidth=.8)
            ax.set_title(f"$L={depth}$, $\\Delta={delta:g}$")
            ax.set_ylim(0, 1.03)
            ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
            ax.grid(alpha=.2)
    handles = [Line2D([], [], color=c, linestyle=s, label=label) for _, label, c, s in methods]
    handles.append(Line2D([], [], color="#555555", linestyle=":", label="Static accuracy bound"))
    fig.legend(handles=handles, loc="outside upper center", ncols=4, frameon=False)
    fig.supxlabel("Features acquired")
    fig.supylabel("Clustering accuracy")
    save(fig, directory, "fig2_tree")


def correlated(store, directory):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for m, color, marker in zip(CORRELATIONS, ("#244db3", "#ab251d", "#207b67"), ("o", "s", "^")):
        x, y, sd = [], [], []
        for rho in CORRELATIONS[m]:
            rows = [store.corr(m, rho, seed) for seed in range(3)]
            losses = [np.mean(row["fid_mfa"]) - np.mean(row["fid_diag_order"]) for row in rows if row]
            if losses:
                x.append(rho)
                y.append(np.mean(losses))
                sd.append(np.std(losses))
        if x:
            axes[0].plot(x, y, color=color, marker=marker, label=f"$m={m}$")
            axes[1].errorbar(1 + (m - 1) * np.asarray(x), y, yerr=sd, color=color,
                             marker=marker, capsize=3, label=f"$m={m}$")
    for ax, xlabel in zip(axes, (r"Within-block correlation $\rho$", r"Redundancy $\kappa$")):
        ax.set_xlabel(xlabel)
        ax.axhline(0, color="#999999", linewidth=.8)
        ax.grid(alpha=.2)
        handles, _ = ax.get_legend_handles_labels()
        if handles:
            ax.legend(frameon=False)
        else:
            ax.text(.5, .5, "No results", transform=ax.transAxes, ha="center", va="center")
    axes[0].set_ylabel("Fidelity AUC loss of the diagonal order")
    save(fig, directory, "fig3_correlated")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="?", type=Path,
                        default=Path(os.environ.get("MFAEIG_ROOT", ".")) / "results")
    args = parser.parse_args()
    directory = args.results / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    store = Results(args.results)
    fidelity(store, directory)
    tree(store, directory)
    correlated(store, directory)
    print(f"Saved Figures 1–3 to {directory}")


if __name__ == "__main__":
    main()
