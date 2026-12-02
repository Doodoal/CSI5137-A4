import os
import pandas as pd
import matplotlib
matplotlib.use("Agg") 
import matplotlib.pyplot as plt
from tqdm import tqdm
from utils import extract_boolean_response, extract_expected_answer


def assert_response(response, row):
    boolean_response = extract_boolean_response(response)
    expected_answer = extract_expected_answer(row)

    if boolean_response is None:
        tqdm.write("Error: Boolean response is None.")
        return None

    if expected_answer is None:
        tqdm.write("Error: Expected answer is None.")
        return None

    result = {
        "passed": boolean_response == expected_answer,
        "predicted": boolean_response,
        "actual": expected_answer,
        "index": row.name,
        "requirement": row['Requirement'],
        "raw_response": response
    }

    return result


def add_result_to_csv_file(result, filename):
    df = pd.DataFrame([result])
    if not os.path.exists(filename):
        df.to_csv(filename, index=False)
    else:
        df.to_csv(filename, mode='a', header=False, index=False)


def compute_confusion_matrix(results):
    """Count TP/FP/FN/TN, treating True ("Req") as the positive class."""
    tp = sum(1 for r in results if r["actual"] and r["predicted"])
    fp = sum(1 for r in results if not r["actual"] and r["predicted"])
    fn = sum(1 for r in results if r["actual"] and not r["predicted"])
    tn = sum(1 for r in results if not r["actual"] and not r["predicted"])
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def compute_metrics(results):
    cm = compute_confusion_matrix(results)
    tp, fp, fn, tn = cm["tp"], cm["fp"], cm["fn"], cm["tn"]
    total = tp + fp + fn + tn

    accuracy = (tp + tn) / total if total > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    stats = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
        **cm,
        "total": total,
    }
    return stats


def plot_confusion_matrix(cm, path, title="Confusion Matrix"):
    matrix = [[cm["tp"], cm["fn"]],
              [cm["fp"], cm["tn"]]]
    labels = ["Req", "Not Req"]

    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(im, ax=ax)

    ax.set_xticks([0, 1], labels=labels)
    ax.set_yticks([0, 1], labels=labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)

    max_val = max(max(row) for row in matrix) or 1
    for i in range(2):
        for j in range(2):
            value = matrix[i][j]
            color = "white" if value > max_val / 2 else "black"
            ax.text(j, i, str(value), ha="center", va="center", color=color, fontsize=14)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_metrics(metrics, path, title="Classification Metrics"):
    names = ["accuracy", "precision", "recall", "f1_score"]
    values = [metrics[n] for n in names]

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(["Accuracy", "Precision", "Recall", "F1"], values, color="#4C72B0")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title(title)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def print_metrics(metrics):
    tqdm.write(f"Accuracy:  {metrics['accuracy']:.3f}")
    tqdm.write(f"Precision: {metrics['precision']:.3f}")
    tqdm.write(f"Recall:    {metrics['recall']:.3f}")
    tqdm.write(f"F1 score:  {metrics['f1_score']:.3f}")
    tqdm.write("Confusion matrix (rows = actual, cols = predicted):")
    tqdm.write(f"              Req   Not Req")
    tqdm.write(f"  Req      {metrics['tp']:>6} {metrics['fn']:>9}")
    tqdm.write(f"  Not Req  {metrics['fp']:>6} {metrics['tn']:>9}")


# ---------- Comparison plots (used by ExperimentGrid) ----------

METRICS = ["accuracy", "precision", "recall", "f1_score"]
METRIC_LABELS = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1_score": "F1"}
# Fixed-order categorical palette (colour-blind friendly order)
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600",
                 "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT_SECONDARY = "#666666"


def _style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#bbbbbb")
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT_SECONDARY)
    ax.set_axisbelow(True)


def plot_comparison_bars(summary_df, path):
    """Grouped horizontal bars: one group per experiment, one bar per metric."""
    df = summary_df.iloc[::-1]  # first experiment at the top
    n = len(df)
    bar_h = 0.8 / len(METRICS)

    fig, ax = plt.subplots(figsize=(9, max(3, 0.9 * n + 1.5)))
    for k, metric in enumerate(METRICS):
        y = [i - (k - (len(METRICS) - 1) / 2) * bar_h for i in range(n)]  # legend order top-down
        ax.barh(y, df[metric], height=bar_h * 0.85, color=SERIES_COLORS[k],
                label=METRIC_LABELS[metric])

    ax.set_yticks(range(n), labels=df["name"])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Score")
    ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
    ax.legend(ncol=len(METRICS), loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False)
    ax.set_title("Metrics by experiment", loc="left", pad=30)
    _style_axes(ax)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_comparison_heatmap(summary_df, path):
    """Experiments x metrics table, shaded by score (single-hue blue), with values printed."""
    values = summary_df[METRICS].to_numpy(dtype=float)
    n = len(summary_df)

    fig, ax = plt.subplots(figsize=(8, max(2.5, 0.5 * n + 1.5)))
    ax.imshow(values, cmap="Blues", vmin=0, vmax=1, aspect="auto")  # values are printed, so no colorbar

    ax.set_xticks(range(len(METRICS)), labels=[METRIC_LABELS[m] for m in METRICS])
    ax.set_yticks(range(n), labels=summary_df["name"])
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    for i in range(n):
        for j in range(len(METRICS)):
            v = values[i, j]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center",
                    color="white" if v > 0.6 else "black", fontsize=9)
    # mark the best experiment per metric
    best = values.argmax(axis=0)
    for j, i in enumerate(best):
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="#222222", linewidth=1.5))

    fig.suptitle("Metric comparison", x=0.02, ha="left")
    fig.text(0.02, 0.005, "Outlined cell = best experiment for that metric",
             color=TEXT_SECONDARY, fontsize=8, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_parameter_sweep(summary_df, param, path, other_params=()):
    """One line per (prompt, model) showing how each metric changes with `param`.
    Works for numeric values (temperature) and labels (reasoning_effort = low/high)."""
    df = summary_df.copy()
    df["config"] = (df["prompt"].map(lambda p: os.path.splitext(os.path.basename(p))[0])
                    + " | " + df["model"].map(lambda m: m.split("/")[-1]))
    configs = list(dict.fromkeys(df["config"]))  # stable order of first appearance

    for other in other_params:  # keep lines comparable: hold every other swept param fixed
        if other != param and other in df and df[other].nunique() > 1:
            df = df[df[other] == df[other].iloc[0]]

    numeric = pd.api.types.is_numeric_dtype(df[param])
    levels = sorted(df[param].unique()) if numeric else list(dict.fromkeys(df[param]))  # grid order
    position = {v: i for i, v in enumerate(levels)}

    fig, axes = plt.subplots(1, len(METRICS), figsize=(4 * len(METRICS), 3.8), sharey=True)
    for ax, metric in zip(axes, METRICS):
        for k, config in enumerate(configs):
            sub = df[df["config"] == config]
            x = sub[param] if numeric else sub[param].map(position)
            sub = sub.assign(_x=x).sort_values("_x")
            ax.plot(sub["_x"], sub[metric], marker="o", markersize=7, linewidth=2,
                    color=SERIES_COLORS[k % len(SERIES_COLORS)], label=config)
        ax.set_title(METRIC_LABELS[metric], loc="left")
        ax.set_xlabel(param)
        if not numeric:
            ax.set_xticks(range(len(levels)), labels=[str(v) for v in levels])
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        _style_axes(ax)
    axes[0].set_ylabel("Score")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(configs), 3), frameon=False)
    fig.tight_layout(rect=(0, 0.06 + 0.04 * ((len(configs) - 1) // 3), 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_comparison(summary_df, output_dir, sweep_params=("temperature", "top_p")):
    """Save every comparison plot that makes sense for this grid. Returns the paths written.
    A sweep plot is made for each param in sweep_params that takes more than one value."""
    paths = [os.path.join(output_dir, "comparison_bars.png"),
             os.path.join(output_dir, "comparison_heatmap.png")]
    plot_comparison_bars(summary_df, paths[0])
    plot_comparison_heatmap(summary_df, paths[1])

    for param in sweep_params:
        if param in summary_df and summary_df[param].nunique() > 1:
            path = os.path.join(output_dir, f"sweep_{param}.png")
            plot_parameter_sweep(summary_df, param, path, other_params=sweep_params)
            paths.append(path)
    return paths
