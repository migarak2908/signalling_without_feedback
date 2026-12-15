"""Matplotlib figures for both stages (NumPy inputs, outside jit)."""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Categorical colours for q (fixed order) and an ordinal blue ramp for sigma.
Q_COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
BLUE_RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e"]
TEXT = "#333333"

plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#999999", "axes.labelcolor": TEXT,
    "xtick.color": "#666666", "ytick.color": "#666666",
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
    "lines.linewidth": 2, "legend.frameon": False, "figure.dpi": 110,
})


def _ramp(n):
    """n ordinal colours from the blue ramp, light to dark."""
    return [BLUE_RAMP[i] for i in np.linspace(0, len(BLUE_RAMP) - 1, n).round().astype(int)]


def _save(fig, out_dir, name):
    path = os.path.join(out_dir, name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_stage_a(result, out_dir):
    """Best fitness per generation for each q (seeds faint, seed mean bold)."""
    summary = result["summary"]
    best = result["best_fitness_history"]  # [G, Q, K]
    gens = np.arange(best.shape[0])
    fig, ax = plt.subplots(figsize=(7, 4))
    for qi, entry in enumerate(summary["per_q"]):
        colour = Q_COLOURS[qi % len(Q_COLOURS)]
        ax.plot(gens, best[:, qi, :], color=colour, alpha=0.2, linewidth=1)
        ax.plot(gens, best[:, qi, :].mean(axis=1), color=colour, label=f"q = {entry['q']:g}")
        ax.axhline(entry["optimal_fitness"], color=colour, linestyle=":", linewidth=1)
    ax.set_xlabel("generation")
    ax.set_ylabel("best fitness (mean log ρ[r])")
    ax.set_title("Stage A: evolution of attention (dotted: Bayes optimum)", color=TEXT)
    ax.legend()
    return [_save(fig, out_dir, "stage_a_fitness.png")]


def plot_stage_b(result, out_dir):
    """G and V over rounds (one panel per q, one line per sigma), and final G vs sigma."""
    s = result["settings"]
    rounds = result["measure_rounds"]
    qs, sigmas = np.unique(s["q"]), np.unique(s["sigma"])
    colours = _ramp(len(sigmas))
    paths = []

    for metric, label in [("G", "communicative gain G"), ("V", "variability V")]:
        values = result[metric]  # [n_settings, n_runs, T]
        fig, axes = plt.subplots(1, len(qs), figsize=(4.2 * len(qs), 3.6),
                                 sharey=True, squeeze=False)
        for ax, q in zip(axes[0], qs):
            for colour, sigma in zip(colours, sigmas):
                rows = np.where((s["q"] == q) & (s["sigma"] == sigma))[0]
                for k in rows:  # several rows if eta/delta/tau are also swept
                    mean, sd = values[k].mean(axis=0), values[k].std(axis=0)
                    ax.fill_between(rounds, mean - sd, mean + sd, color=colour, alpha=0.15,
                                    linewidth=0)
                    ax.plot(rounds, mean, color=colour, label=f"σ = {sigma:g}")
            ax.set_title(f"q = {q:g}", color=TEXT)
            ax.set_xlabel("round")
        axes[0, 0].set_ylabel(label)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        unique = dict(zip(labels, handles))
        fig.legend(unique.values(), unique.keys(), loc="upper center",
                   ncol=len(unique), bbox_to_anchor=(0.5, 1.08))
        paths.append(_save(fig, out_dir, f"stage_b_{metric}_over_rounds.png"))

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for qi, q in enumerate(qs):
        colour = Q_COLOURS[qi % len(Q_COLOURS)]
        rows = np.where(s["q"] == q)[0]
        final_G = result["G"][rows, :, -1]
        axes[0].errorbar(s["sigma"][rows], final_G.mean(axis=1), yerr=final_G.std(axis=1),
                         color=colour, marker="o", markersize=6, capsize=3, label=f"q = {q:g}")
        axes[1].scatter(result["Gamma"][rows, :, -1].ravel(), final_G.ravel(), color=colour,
                        s=24, edgecolors="white", linewidths=0.8, label=f"q = {q:g}")
    axes[0].set_xlabel("shared fraction σ")
    axes[0].set_ylabel("final G (mean ± sd over runs)")
    axes[1].set_xlabel("final Γ")
    axes[1].set_ylabel("final G")
    axes[0].legend()
    fig.suptitle("Stage B: convention at the end of the run", color=TEXT)
    paths.append(_save(fig, out_dir, "stage_b_final.png"))
    return paths
