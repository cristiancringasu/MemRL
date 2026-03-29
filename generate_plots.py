#!/usr/bin/env python3
"""
Generate all figures for the MEMRL paper.

Reads results/paper_mapping/{metrics.csv, learning_curve.csv} and produces
publication-quality figures in figures/.

Usage:
    python generate_plots.py
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import csv

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
RESULTS_DIR = Path("results/paper_mapping")
FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)

# Consistent styling
METHOD_STYLE = {
    "store_all":          {"color": "#d62728", "marker": "s", "label": "Store-All (RAG)"},
    "store_none":         {"color": "#7f7f7f", "marker": "x", "label": "Store-None"},
    "heuristic_novelty":  {"color": "#ff7f0e", "marker": "^", "label": "Heuristic (Novelty)"},
    "learned":            {"color": "#1f77b4", "marker": "o", "label": "Learned (REINFORCE)"},
}
METHOD_ORDER = ["store_all", "heuristic_novelty", "learned", "store_none"]

plt.rcParams.update({
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
    "lines.linewidth": 1.5,
    "lines.markersize": 6,
})

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------

def load_metrics() -> list[dict]:
    rows = []
    with open(RESULTS_DIR / "metrics.csv") as f:
        reader = csv.DictReader(f)
        for r in reader:
            for k in ["accuracy_mean", "accuracy_std", "mem_cost_mean",
                       "mem_cost_std", "objective_mean", "objective_std",
                       "items_mean"]:
                r[k] = float(r[k])
            r["seed"] = int(r["seed"])
            r["lambda"] = float(r["lambda"])
            rows.append(r)
    return rows


def load_curves() -> list[dict]:
    rows = []
    with open(RESULTS_DIR / "learning_curve.csv") as f:
        reader = csv.DictReader(f)
        for r in reader:
            for k in ["episode", "exam_score", "memory_cost", "memory_items",
                       "objective", "grad_norm", "baseline"]:
                r[k] = float(r[k])
            r["seed"] = int(r["seed"])
            r["lambda"] = float(r["lambda"])
            rows.append(r)
    return rows


def aggregate_over_seeds(metrics: list[dict]) -> dict:
    """Group by (method, lambda) and compute mean ± std across seeds."""
    groups: dict[tuple, list[dict]] = {}
    for r in metrics:
        key = (r["method"], r["lambda"])
        groups.setdefault(key, []).append(r)

    agg = {}
    for key, rows in groups.items():
        agg[key] = {}
        for col in ["accuracy_mean", "mem_cost_mean", "objective_mean", "items_mean"]:
            vals = [r[col] for r in rows]
            agg[key][col + "_avg"] = np.mean(vals)
            agg[key][col + "_std"] = np.std(vals)
    return agg


# ---------------------------------------------------------------------------
# Figure 1: Objective vs Lambda (line plot, all methods)
# ---------------------------------------------------------------------------

def plot_objective_vs_lambda(metrics: list[dict]):
    agg = aggregate_over_seeds(metrics)
    lambdas_set = sorted(set(r["lambda"] for r in metrics))

    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for method in METHOD_ORDER:
        style = METHOD_STYLE[method]
        xs, ys, errs = [], [], []
        for lam in lambdas_set:
            key = (method, lam)
            if key in agg:
                xs.append(lam)
                ys.append(agg[key]["objective_mean_avg"])
                errs.append(agg[key]["objective_mean_std"])
        ax.errorbar(xs, ys, yerr=errs, label=style["label"],
                    color=style["color"], marker=style["marker"],
                    capsize=3, capthick=1)

    ax.set_xlabel(r"Storage penalty $\lambda$")
    ax.set_ylabel(r"Objective $J = \mathrm{Acc} - \lambda \cdot \mathrm{Cost}/C$")
    ax.set_title("Objective vs. Storage Penalty")
    ax.legend(loc="best", framealpha=0.9)
    ax.axhline(0, color="black", linewidth=0.5, linestyle="--", alpha=0.3)
    ax.grid(True, alpha=0.2)
    fig.savefig(FIG_DIR / "fig1_objective_vs_lambda.pdf")
    fig.savefig(FIG_DIR / "fig1_objective_vs_lambda.png")
    plt.close(fig)
    print("  -> fig1_objective_vs_lambda")


# ---------------------------------------------------------------------------
# Figure 2: Accuracy vs Memory Cost (Pareto front)
# ---------------------------------------------------------------------------

def plot_accuracy_vs_cost(metrics: list[dict]):
    agg = aggregate_over_seeds(metrics)
    lambdas_set = sorted(set(r["lambda"] for r in metrics))

    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for method in METHOD_ORDER:
        style = METHOD_STYLE[method]
        xs, ys, xerrs, yerrs = [], [], [], []
        for lam in lambdas_set:
            key = (method, lam)
            if key in agg:
                xs.append(agg[key]["mem_cost_mean_avg"])
                ys.append(agg[key]["accuracy_mean_avg"])
                xerrs.append(agg[key]["mem_cost_mean_std"])
                yerrs.append(agg[key]["accuracy_mean_std"])
        ax.errorbar(xs, ys, xerr=xerrs, yerr=yerrs,
                    label=style["label"],
                    color=style["color"], marker=style["marker"],
                    capsize=3, capthick=1, linestyle="none")

    ax.set_xlabel("Memory Cost (tokens)")
    ax.set_ylabel("Exam Accuracy")
    ax.set_title("Accuracy vs. Memory Cost (across $\\lambda$)")
    ax.legend(loc="lower right", framealpha=0.9)
    ax.set_xlim(left=-10)
    ax.set_ylim(-0.05, 1.08)
    ax.grid(True, alpha=0.2)
    fig.savefig(FIG_DIR / "fig2_accuracy_vs_cost.pdf")
    fig.savefig(FIG_DIR / "fig2_accuracy_vs_cost.png")
    plt.close(fig)
    print("  -> fig2_accuracy_vs_cost")


# ---------------------------------------------------------------------------
# Figure 3: Memory cost vs Lambda (bar chart)
# ---------------------------------------------------------------------------

def plot_memory_cost_vs_lambda(metrics: list[dict]):
    agg = aggregate_over_seeds(metrics)
    lambdas_set = sorted(set(r["lambda"] for r in metrics))
    methods_to_show = ["store_all", "heuristic_novelty", "learned"]

    fig, ax = plt.subplots(figsize=(6, 3.5))
    n_methods = len(methods_to_show)
    bar_width = 0.22
    x_pos = np.arange(len(lambdas_set))

    for i, method in enumerate(methods_to_show):
        style = METHOD_STYLE[method]
        means, stds = [], []
        for lam in lambdas_set:
            key = (method, lam)
            if key in agg:
                means.append(agg[key]["mem_cost_mean_avg"])
                stds.append(agg[key]["mem_cost_mean_std"])
            else:
                means.append(0)
                stds.append(0)
        offset = (i - n_methods / 2 + 0.5) * bar_width
        ax.bar(x_pos + offset, means, bar_width, yerr=stds,
               label=style["label"], color=style["color"],
               capsize=2, alpha=0.85, edgecolor="white", linewidth=0.5)

    ax.set_xlabel(r"Storage penalty $\lambda$")
    ax.set_ylabel("Memory Cost (tokens)")
    ax.set_title("Memory Usage by Method and $\\lambda$")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([str(l) for l in lambdas_set])
    ax.legend(loc="upper right", framealpha=0.9)
    ax.grid(True, alpha=0.15, axis="y")
    fig.savefig(FIG_DIR / "fig3_memory_cost_bars.pdf")
    fig.savefig(FIG_DIR / "fig3_memory_cost_bars.png")
    plt.close(fig)
    print("  -> fig3_memory_cost_bars")


# ---------------------------------------------------------------------------
# Figure 4: Learning curves (smoothed)
# ---------------------------------------------------------------------------

def _smooth(values, window=20):
    """Simple moving average."""
    if len(values) < window:
        return values
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")


def plot_learning_curves(curves: list[dict]):
    # Pick a representative lambda (0.3 = strongest differentiation)
    target_lambda = 0.3
    seeds = sorted(set(r["seed"] for r in curves))

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), sharex=True)
    ax_acc, ax_cost, ax_obj = axes

    all_acc, all_cost, all_obj = [], [], []
    for seed in seeds:
        episode_data = sorted(
            [r for r in curves if r["seed"] == seed and r["lambda"] == target_lambda],
            key=lambda r: r["episode"],
        )
        if not episode_data:
            continue
        eps = [r["episode"] for r in episode_data]
        acc = [r["exam_score"] for r in episode_data]
        cost = [r["memory_cost"] for r in episode_data]
        obj = [r["objective"] for r in episode_data]
        all_acc.append(acc)
        all_cost.append(cost)
        all_obj.append(obj)

    if not all_acc:
        plt.close(fig)
        print("  -> (skipped learning curves, no data for lambda=0.3)")
        return

    # Average across seeds then smooth
    min_len = min(len(a) for a in all_acc)
    avg_acc = np.mean([a[:min_len] for a in all_acc], axis=0)
    avg_cost = np.mean([a[:min_len] for a in all_cost], axis=0)
    avg_obj = np.mean([a[:min_len] for a in all_obj], axis=0)

    eps_smooth = range(len(_smooth(avg_acc)))

    ax_acc.plot(eps_smooth, _smooth(avg_acc), color="#1f77b4", linewidth=1.2)
    ax_acc.set_ylabel("Exam Accuracy")
    ax_acc.set_title("(a) Accuracy")
    ax_acc.set_ylim(-0.05, 1.05)

    ax_cost.plot(eps_smooth, _smooth(avg_cost), color="#2ca02c", linewidth=1.2)
    ax_cost.set_ylabel("Memory Cost (tokens)")
    ax_cost.set_title("(b) Memory Cost")

    ax_obj.plot(eps_smooth, _smooth(avg_obj), color="#9467bd", linewidth=1.2)
    ax_obj.set_ylabel(r"Objective $J$")
    ax_obj.set_title("(c) Objective")

    for ax in axes:
        ax.set_xlabel("Training Episode")
        ax.grid(True, alpha=0.2)

    fig.suptitle(f"Learning Curves (Learned Policy, $\\lambda={target_lambda}$)",
                 y=1.04, fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_learning_curves.pdf")
    fig.savefig(FIG_DIR / "fig4_learning_curves.png")
    plt.close(fig)
    print("  -> fig4_learning_curves")


# ---------------------------------------------------------------------------
# Figure 5: Items stored vs Lambda
# ---------------------------------------------------------------------------

def plot_items_vs_lambda(metrics: list[dict]):
    agg = aggregate_over_seeds(metrics)
    lambdas_set = sorted(set(r["lambda"] for r in metrics))
    methods_to_show = ["store_all", "heuristic_novelty", "learned"]

    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    for method in methods_to_show:
        style = METHOD_STYLE[method]
        xs, ys, errs = [], [], []
        for lam in lambdas_set:
            key = (method, lam)
            if key in agg:
                xs.append(lam)
                ys.append(agg[key]["items_mean_avg"])
                errs.append(agg[key]["items_mean_std"])
        ax.errorbar(xs, ys, yerr=errs, label=style["label"],
                    color=style["color"], marker=style["marker"],
                    capsize=3, capthick=1)

    ax.set_xlabel(r"Storage penalty $\lambda$")
    ax.set_ylabel("Items Stored")
    ax.set_title("Number of Memory Items vs. $\\lambda$")
    ax.axhline(24, color="green", linewidth=0.8, linestyle=":",
               alpha=0.5, label="Optimal (24 definitions)")
    ax.legend(loc="best", framealpha=0.9)
    ax.grid(True, alpha=0.2)
    fig.savefig(FIG_DIR / "fig5_items_vs_lambda.pdf")
    fig.savefig(FIG_DIR / "fig5_items_vs_lambda.png")
    plt.close(fig)
    print("  -> fig5_items_vs_lambda")


# ---------------------------------------------------------------------------
# Figure 6: Policy weights visualisation
# ---------------------------------------------------------------------------

def plot_policy_weights():
    import json

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    feature_names = ["Novelty", "Step Frac", "Mem Frac", "Item Length", "Has Def."]
    target_lambdas = [0.0, 0.1, 0.3]

    for ax, lam in zip(axes, target_lambdas):
        all_w = []
        for seed in range(5):
            path = RESULTS_DIR / f"policy_s{seed}_l{lam}.json"
            if path.exists():
                data = json.loads(path.read_text())
                all_w.append(data["w"])
        if not all_w:
            ax.set_title(f"$\\lambda={lam}$ (no data)")
            continue

        avg_w = np.mean(all_w, axis=0)
        std_w = np.std(all_w, axis=0)
        colors = ["#2ca02c" if v > 0 else "#d62728" for v in avg_w]
        bars = ax.barh(range(len(feature_names)), avg_w, xerr=std_w,
                       color=colors, capsize=3, alpha=0.8, edgecolor="white")
        ax.set_yticks(range(len(feature_names)))
        ax.set_yticklabels(feature_names if lam == 0.0 else [""] * len(feature_names))
        ax.set_title(f"$\\lambda = {lam}$")
        ax.axvline(0, color="black", linewidth=0.5)
        ax.grid(True, alpha=0.15, axis="x")
        ax.set_xlabel("Weight")

    axes[0].set_yticklabels(feature_names)
    fig.suptitle("Learned Policy Weights (avg ± std over 5 seeds)", y=1.02, fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_policy_weights.pdf")
    fig.savefig(FIG_DIR / "fig6_policy_weights.png")
    plt.close(fig)
    print("  -> fig6_policy_weights")


# ---------------------------------------------------------------------------
# Table data export (for LaTeX)
# ---------------------------------------------------------------------------

def export_latex_table(metrics: list[dict]):
    """Export a summary table as CSV that can be directly pasted into LaTeX."""
    agg = aggregate_over_seeds(metrics)
    lambdas_set = sorted(set(r["lambda"] for r in metrics))

    rows = []
    for lam in lambdas_set:
        for method in METHOD_ORDER:
            key = (method, lam)
            if key not in agg:
                continue
            a = agg[key]
            rows.append({
                "lambda": lam,
                "method": METHOD_STYLE[method]["label"],
                "accuracy": f"{a['accuracy_mean_avg']:.3f} ± {a['accuracy_mean_std']:.3f}",
                "mem_cost": f"{a['mem_cost_mean_avg']:.0f} ± {a['mem_cost_mean_std']:.0f}",
                "objective": f"{a['objective_mean_avg']:.3f} ± {a['objective_mean_std']:.3f}",
                "items": f"{a['items_mean_avg']:.1f}",
            })

    outpath = FIG_DIR / "table_summary.csv"
    with open(outpath, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["lambda", "method", "accuracy", "mem_cost", "objective", "items"])
        w.writeheader()
        w.writerows(rows)
    print(f"  -> table_summary.csv ({len(rows)} rows)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("Loading data...")
    metrics = load_metrics()
    curves = load_curves()
    print(f"  {len(metrics)} metric rows, {len(curves)} training rows\n")

    print("Generating figures:")
    plot_objective_vs_lambda(metrics)
    plot_accuracy_vs_cost(metrics)
    plot_memory_cost_vs_lambda(metrics)
    plot_learning_curves(curves)
    plot_items_vs_lambda(metrics)
    plot_policy_weights()
    export_latex_table(metrics)

    print(f"\nAll figures saved to {FIG_DIR}/")
    for f in sorted(FIG_DIR.iterdir()):
        print(f"  {f.name}")


if __name__ == "__main__":
    main()
