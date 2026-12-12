import json
from pathlib import Path

import matplotlib.pyplot as plt
from aquarel import load_theme
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, PercentFormatter, ScalarFormatter

FEDERATED_STYLES = ["-", ":", "-."]
LOCAL_STYLE = "--"
ALGORITHMS = {"fedavg": "FedAvg"}
FEDERATED_COLOR = "#8FBCBB"
SITE_COLORS = ["#BF616A", "#A3BE8C", "#D08770", "#B48EAD"]


def save(fig, name: str) -> None:
    Path("figures").mkdir(exist_ok=True)
    for extension in ("pdf", "png"):
        path = f"figures/{name}.{extension}"
        fig.savefig(path, facecolor="white", transparent=False, bbox_inches="tight", dpi=200)
        print(f"Saved {path}")


def plot_loss(theme, results: dict, federated: dict[str, tuple], colors: dict) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    curves = [
        (name, FEDERATED_COLOR, FEDERATED_STYLES[i % len(FEDERATED_STYLES)], labels[1], 3)
        for i, (name, labels) in enumerate(federated.items())
    ] + [
        (f"site_{site}", color, LOCAL_STYLE, f"Hospital {site} (local)", 2)
        for site, color in colors.items() if f"site_{site}" in results
    ]
    for name, color, style, text, zorder in curves:
        losses = results[name]["validation_loss"]
        best = results[name]["best_round"]
        ax.plot(range(len(losses)), losses, color=color, linestyle=style, zorder=zorder, label=text)
        ax.plot(best, losses[best], "o", color=color, markersize=7, zorder=4)
    ax.set_title("Validation Loss, Local vs Federated")
    ax.set_xlabel("Rounds")
    ax.set_ylabel("Loss (BCE)")
    ax.set_ylim(bottom=0)
    ax.set_xlim(0, max(60, *(len(results[curve[0]]["validation_loss"]) - 1 for curve in curves)))
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.xaxis.set_minor_locator(MultipleLocator(2))
    ax.legend(loc="upper right")
    theme.apply_transforms()
    save(fig, "loss")


def plot_roc(theme, results: dict, federated: dict[str, tuple], colors: dict) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.plot([0, 1], [0, 1], color=plt.rcParams["text.color"], linewidth=0.5, alpha=0.5)
    for i, (name, labels) in enumerate(federated.items()):
        roc = results[name]["roc_all"]
        ax.plot(roc["False_positive_rate"], roc["True_positive_rate"], color=FEDERATED_COLOR,
                linestyle=FEDERATED_STYLES[i % len(FEDERATED_STYLES)], linewidth=1.2, zorder=3,
                label=f"{labels[1]}  AUC {roc['AUC']:.3f}")
    for site, color in colors.items():
        if f"site_{site}" not in results:
            continue
        roc = results[f"site_{site}"]["roc"][site]
        text = f"Hospital {site} (local)  AUC {roc['AUC']:.3f}"
        at_site = ", ".join(
            f"{labels[0]} {results[name]['roc'][site]['AUC']:.3f}"
            for name, labels in federated.items() if site in results[name]["roc"]
        )
        if at_site:
            text += f"  ({at_site})"
        ax.plot(roc["False_positive_rate"], roc["True_positive_rate"], color=color,
                linestyle=LOCAL_STYLE, linewidth=1.2, zorder=2, label=text)
    ax.set_title("ROC Curves, Local vs Federated")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_aspect("equal")
    ticks = [0, 0.25, 0.5, 0.75, 1]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.legend(loc="lower right")
    theme.apply_transforms()
    save(fig, "roc")


def plot_privacy(theme, results: dict, colors: dict) -> None:
    private = [run for name, run in results.items() if run.get("noise") and "allsites" in name]
    if not private:
        return
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for site, color in colors.items():
        points = sorted((run["epsilon"][site], run["roc"][site]["AUC"]) for run in private)
        ax.plot(*zip(*points), "o-", color=color, markersize=5, zorder=3, label=f"Hospital {site}")
        for name, run in results.items():
            if "allsites" in name and not run.get("noise"):
                ax.axhline(run["roc"][site]["AUC"], color=color, linestyle=":", zorder=2)
    handles = ax.get_legend_handles_labels()[0]
    grey = plt.rcParams["text.color"]
    handles.append(Line2D([], [], color=grey, linestyle=":", label="No noise"))
    ax.set_title("Test AUC vs Privacy Budget, FedAvg")
    ax.set_xlabel("Privacy budget ε (smaller is more private)")
    ax.set_ylabel("AUC")
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.legend(handles=handles, loc="lower right")
    theme.apply_transforms()
    save(fig, "privacy")


if __name__ == "__main__":
    results = json.loads(Path("site_metrics.json").read_text())

    theme = load_theme("arctic_light")
    theme.apply()
    plt.rcParams.update({
        "xaxis.labellocation": "right",
        "yaxis.labellocation": "top",
        "axes.labelpad": 8,
        "legend.frameon": True,
        "legend.framealpha": 1,
        "axes.facecolor": "#F6F8FB",
    })

    federated = {}
    for name in results:
        if not name.startswith("site_") and not results[name].get("noise"):
            algorithm, members = name.split("_")[0], name.split("_")[-1]
            algorithm = ALGORITHMS.get(algorithm, algorithm)
            if members == "allsites":
                federated[name] = (algorithm, f"Aggregated ({algorithm}, all sites)")
            else:
                members = "+".join(members)
                federated[name] = (
                    f"{algorithm} ({members})", f"Aggregated ({algorithm}, sites {members})"
                )
    sites = sorted({site for run in results.values() for site in run["roc"]})
    colors = dict(zip(sites, SITE_COLORS))

    plot_loss(theme, results, federated, colors)
    plot_roc(theme, results, federated, colors)
    plot_privacy(theme, results, colors)
