"""Figures for the endsemester report."""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RES = json.load(open(ROOT / "analysis" / "metrics" / "endsem_results.json"))
FIG = ROOT / "figures"
VARIANTS = ["WT", "S99N", "I155L"]
MUT = ["S99N", "I155L"]
COL = {"WT": "#333333", "S99N": "#1f77b4", "I155L": "#d62728"}
RIDGE = [48, 52, 95, 137, 139, 140, 160, 164, 165, 168, 169]

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 200, "savefig.bbox": "tight",
})


def save(fig, sub, name):
    d = FIG / sub
    d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / name)
    plt.close(fig)
    print("  ", d / name)


def panel_label(ax, s):
    ax.text(-0.14, 1.06, s, transform=ax.transAxes,
            fontsize=10, fontweight="bold", va="bottom")


# ------------------------------------------------- Fig 1: global conservation
def fig_global():
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3))

    ax = axes[0]
    types = ["contact", "hybrid", "dccm"]
    labels = ["Contact", "Hybrid", "DCCM"]
    x = np.arange(len(types))
    w = 0.36
    for i, v in enumerate(MUT):
        vals = [RES["jaccard"][f"{t}|{v}"]["mean"] for t in types]
        err = [RES["jaccard"][f"{t}|{v}"]["sd"] for t in types]
        ax.bar(x + (i - 0.5) * w, vals, w, yerr=err, capsize=2,
               color=COL[v], label=v, edgecolor="white", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("WT-relative Jaccard similarity")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    panel_label(ax, "A")

    ax = axes[1]
    for v in MUT:
        t = RES["turnover"][v]
        res = sorted(int(k) for k in t)
        ax.plot(res, [t[str(r)] for r in res], color=COL[v], lw=0.8, label=v)
    for a, b in [(16, 27), (66, 90)]:
        ax.axvspan(a, b, color="#f0c000", alpha=0.25, lw=0)
    ax.set_xlabel("Residue (construct numbering)")
    ax.set_ylabel("WT-relative contact turnover")
    ax.set_xlim(1, 219)
    ax.legend(frameon=False)
    panel_label(ax, "B")

    ax = axes[2]
    rows = RES["global_windows"]
    for v in VARIANTS:
        r = [x for x in rows if x["variant"] == v]
        ax.plot([x["window"] for x in r], [x["mean_degree"] for x in r],
                "o-", ms=2.5, lw=0.9, color=COL[v], label=v)
    ax.set_xlabel("Window (100 ns)")
    ax.set_ylabel("Mean degree")
    ax.legend(frameon=False)
    panel_label(ax, "C")

    fig.tight_layout()
    save(fig, "14_global", "global_conservation.png")


# ----------------------------------------------------- Fig 2: mutation sites
def fig_local():
    metrics = [("degree", "Degree"), ("coreness", "Coreness"),
               ("participation", "Participation"), ("zscore", "Within-module z")]
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.0))
    x = np.arange(2)
    w = 0.26
    for ax, (key, title) in zip(axes, metrics):
        for i, v in enumerate(VARIANTS):
            vals = [RES["mutation_sites"][v][s][key] for s in ("99", "155")]
            ax.bar(x + (i - 1) * w, vals, w, color=COL[v], label=v,
                   edgecolor="white", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(["Res 99", "Res 155"])
        ax.set_title(title)
        ax.axhline(0, color="0.6", lw=0.6)
    axes[0].set_ylabel("Window mean")
    axes[-1].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    save(fig, "15_local", "mutation_site_roles.png")


# ------------------------------------------------------- Fig 3: ridge nulls
def fig_ridge():
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6))

    for ax, name, title in [
            (axes[0, 0], "participation", "Participation coefficient"),
            (axes[0, 1], "turnover", "WT-relative contact turnover")]:
        draws = RES["null_draws"][name]
        obs = RES["ridge_tests"][name]["ridge"]
        bins = np.histogram_bin_edges(
            draws["unrestricted"] + draws["matched"], bins=55)
        ax.hist(draws["unrestricted"], bins=bins, color="#bbbbbb",
                label="Unrestricted", density=True)
        ax.hist(draws["matched"], bins=bins, color="#1f77b4", alpha=0.65,
                label="Spatially matched", density=True)
        ax.axvline(obs, color="#d62728", lw=1.4, label="Ridge")
        t = RES["ridge_tests"][name]
        ax.set_title(f"{title}\nunrestricted p = {t['p_unrestricted']:.4f}, "
                     f"matched p = {t['p_matched']:.4f}")
        ax.set_xlabel("Set mean")
        ax.set_ylabel("Density")
        ax.legend(frameon=False)
    panel_label(axes[0, 0], "A")
    panel_label(axes[0, 1], "B")

    ax = axes[1, 0]
    sens = RES["community_sensitivity"]
    names = list(sens)
    pretty = {"louvain": "Louvain", "greedy_modularity": "Greedy\nmodularity",
              "label_propagation": "Label\npropagation"}
    x = np.arange(len(names))
    w = 0.36
    ax.bar(x - w / 2, [sens[n]["p_unrestricted"] for n in names], w,
           color="#bbbbbb", label="Unrestricted")
    ax.bar(x + w / 2, [sens[n]["p_matched"] for n in names], w,
           color="#1f77b4", label="Spatially matched")
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 2.0)
    ax.axhline(0.05, color="#d62728", ls="--", lw=0.9)
    ax.text(len(names) - 0.45, 0.065, "p = 0.05", color="#d62728", fontsize=6.5,
            ha="right")
    ax.set_xticks(x)
    ax.set_xticklabels([pretty[n] for n in names])
    ax.set_ylabel("Empirical p (participation)")
    ax.set_title("Community-detection sensitivity")
    ax.legend(frameon=False)
    panel_label(ax, "C")

    ax = axes[1, 1]
    rr = RES["removal"]
    bins = np.histogram_bin_edges(
        rr["matched_auc"] + rr["unrestricted_auc"], bins=35)
    ax.hist(rr["unrestricted_auc"], bins=bins, color="#bbbbbb",
            label="Unrestricted", density=True)
    ax.hist(rr["matched_auc"], bins=bins, color="#1f77b4", alpha=0.65,
            label="Spatially matched", density=True)
    ax.axvline(rr["ridge_auc"], color="#d62728", lw=1.4, label="Ridge")
    ax.set_title(f"Node-removal efficiency AUC\nmatched p = {rr['p_matched']:.3f}, "
                 f"unrestricted p = {rr['p_unrestricted']:.3f}")
    ax.set_xlabel("AUC of global efficiency")
    ax.set_ylabel("Density")
    ax.legend(frameon=False)
    panel_label(ax, "D")

    fig.tight_layout()
    save(fig, "16_ridge", "ridge_null_models.png")


# -------------------------------------------- Fig 4: spatial matching check
def fig_matching():
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    vals = [RES["ridge_mean_pairdist"], RES["matched_mean_pairdist"],
            RES["unrestricted_mean_pairdist"]]
    ax.bar(["Ridge", "Spatially\nmatched", "Unrestricted"], vals,
           color=["#d62728", "#1f77b4", "#bbbbbb"], edgecolor="white")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.4, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_ylabel(r"Mean pairwise C$\alpha$ distance ($\mathrm{\AA}$)")
    ax.set_ylim(0, max(vals) * 1.18)
    fig.tight_layout()
    save(fig, "16_ridge", "spatial_matching.png")


if __name__ == "__main__":
    print("figures:")
    fig_global()
    fig_local()
    fig_ridge()
    fig_matching()
