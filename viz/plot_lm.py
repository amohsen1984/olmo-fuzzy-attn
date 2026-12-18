"""Generate comparison plots for the OLMo-mini language modelling experiments.

Reads results/lm/<variant>/metrics.csv for all three variants and produces:
  1. results/lm/lm_perplexity.png  — val PPL curves side-by-side
  2. results/lm/lm_loss.png        — train + val loss
  3. results/lm/lm_sigma.png       — learned σ / width per head (fuzzy variants)
  4. results/lm/lm_summary.png     — combined 2×2 panel

Usage:
    python -m viz.plot_lm --results results/lm
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd

VARIANTS = ["standard", "fuzzy_gaussian", "fuzzy_triangular"]
LABELS   = {
    "standard":        "Standard (baseline)",
    "fuzzy_gaussian":  "FSA-G (Gaussian)",
    "fuzzy_triangular": "FSA-T (Triangular)",
}
COLORS = {
    "standard":        "#4C72B0",
    "fuzzy_gaussian":  "#DD8452",
    "fuzzy_triangular":"#55A868",
}
MARKERS = {"standard": "o", "fuzzy_gaussian": "s", "fuzzy_triangular": "^"}


def load_metrics(results_dir: Path) -> dict[str, pd.DataFrame]:
    dfs = {}
    for v in VARIANTS:
        csv = results_dir / v / "metrics.csv"
        if csv.exists():
            dfs[v] = pd.read_csv(csv)
    return dfs


def load_fuzzy_params(results_dir: Path) -> dict[str, dict]:
    out = {}
    for v in ["fuzzy_gaussian", "fuzzy_triangular"]:
        fp = results_dir / v / "fuzzy_params.json"
        if fp.exists():
            with open(fp) as f:
                out[v] = json.load(f)
    return out


def plot_ppl(dfs: dict, ax: plt.Axes):
    for v, df in dfs.items():
        ax.plot(df["epoch"], df["val_ppl"],
                label=LABELS[v], color=COLORS[v],
                marker=MARKERS[v], linewidth=2, markersize=6)
    ax.set_title("Validation Perplexity", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Perplexity (↓ better)")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())


def plot_loss(dfs: dict, ax: plt.Axes):
    for v, df in dfs.items():
        ax.plot(df["epoch"], df["train_loss"],
                label=f"{LABELS[v]} train",
                color=COLORS[v], linewidth=1.5, linestyle="--", alpha=0.6)
        ax.plot(df["epoch"], df["val_loss"],
                label=f"{LABELS[v]} val",
                color=COLORS[v], linewidth=2, marker=MARKERS[v], markersize=5)
    ax.set_title("Training & Validation Loss", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss (↓ better)")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3)


def plot_sigma(fuzzy_params: dict, ax: plt.Axes):
    """Bar chart of learned σ / width per layer × head."""
    if not fuzzy_params:
        ax.text(0.5, 0.5, "No fuzzy parameters found",
                ha="center", va="center", transform=ax.transAxes)
        return

    param_label = {"fuzzy_gaussian": "σ", "fuzzy_triangular": "w"}

    for v_idx, (v, layers) in enumerate(fuzzy_params.items()):
        n_heads   = len(next(iter(layers.values())))
        n_layers  = len(layers)
        x_base    = np.arange(n_heads)
        bar_width = 0.35 / n_layers
        label_sym = param_label.get(v, "param")

        for l_idx, (layer_name, vals) in enumerate(layers.items()):
            offset = (v_idx * n_layers + l_idx) * bar_width
            ax.bar(
                x_base + offset, vals, bar_width,
                label=f"{LABELS[v]} {layer_name} ({label_sym})",
                color=COLORS[v], alpha=0.5 + 0.3 * (l_idx / max(n_layers - 1, 1)),
            )

    ax.set_title("Learned Fuzzy Parameters per Head", fontsize=13, fontweight="bold")
    ax.set_xlabel("Head index")
    ax.set_ylabel("σ (FSA-G)  /  w (FSA-T)")
    ax.set_xticks(np.arange(n_heads) + bar_width * 1.5)
    ax.set_xticklabels([f"h{i}" for i in range(n_heads)])
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3, axis="y")
    ax.axhline(1.0, color="gray", linestyle=":", linewidth=1, label="σ=1 reference")


def plot_best_ppl_bar(dfs: dict, ax: plt.Axes):
    """Horizontal bar of best validation PPL per variant."""
    names, ppls, colors = [], [], []
    for v, df in dfs.items():
        names.append(LABELS[v])
        ppls.append(df["val_ppl"].min())
        colors.append(COLORS[v])

    bars = ax.barh(names, ppls, color=colors, alpha=0.85)
    for bar, val in zip(bars, ppls):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}", va="center", fontsize=10, fontweight="bold")
    ax.set_title("Best Validation Perplexity", fontsize=13, fontweight="bold")
    ax.set_xlabel("Perplexity (↓ better)")
    ax.set_xlim(0, max(ppls) * 1.15)
    ax.grid(True, alpha=0.3, axis="x")


def main(results_dir: str):
    rd = Path(results_dir)
    dfs          = load_metrics(rd)
    fuzzy_params = load_fuzzy_params(rd)

    if not dfs:
        print(f"No results found in {rd}. Run the experiments first.")
        return

    # --- Individual plots ---
    fig, ax = plt.subplots(figsize=(8, 5))
    plot_ppl(dfs, ax)
    fig.savefig(rd / "lm_perplexity.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {rd}/lm_perplexity.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    plot_loss(dfs, ax)
    fig.savefig(rd / "lm_loss.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {rd}/lm_loss.png")

    if fuzzy_params:
        fig, ax = plt.subplots(figsize=(10, 5))
        plot_sigma(fuzzy_params, ax)
        fig.savefig(rd / "lm_sigma.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved → {rd}/lm_sigma.png")

    # --- 2×2 summary panel ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        "OLMo-Mini on WikiText-2: Standard vs FSA-G vs FSA-T\n"
        "(RMSNorm · RoPE · SwiGLU · Causal Decoder)",
        fontsize=14, fontweight="bold", y=1.01,
    )
    plot_ppl(dfs, axes[0, 0])
    plot_loss(dfs, axes[0, 1])
    plot_sigma(fuzzy_params, axes[1, 0])
    plot_best_ppl_bar(dfs, axes[1, 1])

    plt.tight_layout()
    fig.savefig(rd / "lm_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {rd}/lm_summary.png")

    # --- Print summary table ---
    print("\n" + "="*65)
    print(f"{'Variant':<28} {'BestValPPL':>10} {'BestValLoss':>12} {'FinalEpoch':>10}")
    print("-"*65)
    for v, df in dfs.items():
        best_row = df.loc[df["val_ppl"].idxmin()]
        print(f"{LABELS[v]:<28} {best_row['val_ppl']:>10.2f} "
              f"{best_row['val_loss']:>12.4f} {int(best_row['epoch']):>10}")
    print("="*65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results/lm")
    args = parser.parse_args()
    main(args.results)
