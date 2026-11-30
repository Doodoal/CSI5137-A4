"""Compare prompts across every grid run in the results folder.

Finds every summary.csv under RESULTS_DIR and ranks prompts per metric three ways:
  - pooled:   TP/FP/FN/TN summed over all runs, metrics recomputed (larger runs count more)
  - mean:     average of the per-run scores (every run counts equally), with std
  - win rate: share of head-to-head comparisons won. A comparison is one grid run with a
              fixed model/temperature/top_p, where every prompt saw the same rows.

Usage (from src/):  python analyze_results.py
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from evaluation import METRIC_LABELS, METRICS, SERIES_COLORS, _style_axes

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
OUTPUT_CSV = os.path.join(RESULTS_DIR, "prompt_comparison.csv")
OUTPUT_PNG = os.path.join(RESULTS_DIR, "prompt_comparison.png")
COMPARISON_KEYS = ["run", "model", "temperature", "top_p"]


def load_summaries(results_dir):
    frames = []
    for path in sorted(glob.glob(os.path.join(results_dir, "**", "summary.csv"), recursive=True)):
        df = pd.read_csv(path)
        df["run"] = os.path.relpath(os.path.dirname(path), results_dir)
        frames.append(df)
    if not frames:
        raise SystemExit(f"No summary.csv found under {os.path.abspath(results_dir)}")

    data = pd.concat(frames, ignore_index=True)
    # "../prompts\\context-zero-shot.txt" -> "context-zero-shot"
    data["prompt_name"] = data["prompt"].map(
        lambda p: os.path.splitext(os.path.basename(str(p).replace("\\", "/")))[0])
    return data


def metrics_from_counts(tp, fp, fn, tn):
    total = tp + fp + fn + tn
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    return {
        "accuracy": (tp + tn) / total if total else 0,
        "precision": precision,
        "recall": recall,
        "f1_score": 2 * precision * recall / (precision + recall) if precision + recall else 0,
    }


def pooled_metrics(data):
    counts = data.groupby("prompt_name")[["tp", "fp", "fn", "tn"]].sum()
    pooled = pd.DataFrame([metrics_from_counts(*row) for row in counts.itertuples(index=False)],
                          index=counts.index)
    pooled["samples"] = counts.sum(axis=1)
    return pooled


def mean_metrics(data):
    grouped = data.groupby("prompt_name")[METRICS]
    stats = grouped.mean().add_suffix("_mean").join(grouped.std().add_suffix("_std"))
    stats["runs"] = grouped.size()
    return stats


def win_rates(data):
    """Within each comparison group, the best prompt wins; ties split the win."""
    wins = {m: {} for m in METRICS}
    played = {}
    for _, group in data.groupby(COMPARISON_KEYS):
        if group["prompt_name"].nunique() < 2:
            continue  # nothing to compare against
        for prompt in group["prompt_name"].unique():
            played[prompt] = played.get(prompt, 0) + 1
        for metric in METRICS:
            best = group[group[metric] == group[metric].max()]["prompt_name"].unique()
            for prompt in best:
                wins[metric][prompt] = wins[metric].get(prompt, 0) + 1 / len(best)

    table = pd.DataFrame({f"{m}_winrate": {p: wins[m].get(p, 0) / n for p, n in played.items()}
                          for m in METRICS})
    table["comparisons"] = pd.Series(played)
    return table


def best_of(series):
    """Name(s) of the top scorer; ties are joined with ' = '."""
    top = series.max()
    return " = ".join(series[(series - top).abs() < 1e-9].index)


def print_report(data, pooled, means, wins):
    print(f"Found {data['run'].nunique()} runs, {len(data)} experiments, "
          f"{data['prompt_name'].nunique()} prompts, models: {', '.join(data['model'].unique())}\n")

    missing = {p: data["run"].nunique() - n for p, n in data.groupby("prompt_name")["run"].nunique().items()}
    for prompt, n in missing.items():
        if n:
            print(f"Note: '{prompt}' is missing from {n} run(s); compare it mainly by win rate.")

    for metric in METRICS:
        label = METRIC_LABELS[metric]
        table = pd.DataFrame({
            "pooled": pooled[metric],
            "mean": means[f"{metric}_mean"],
            "std": means[f"{metric}_std"],
            "win rate": wins[f"{metric}_winrate"] if not wins.empty else float("nan"),
        }).sort_values(["pooled", "mean"], ascending=False)
        print(f"\n=== {label} ===")
        print(table.to_string(float_format=lambda v: f"{v:.3f}"))
        print(f"Best (pooled): {best_of(pooled[metric])}")

    print("\n=== Best prompt per metric ===")
    for metric in METRICS:
        print(f"{METRIC_LABELS[metric]}:")
        print(f"  pooled:   {best_of(pooled[metric])}")
        print(f"  mean:     {best_of(means[f'{metric}_mean'])}")
        if not wins.empty:
            print(f"  win rate: {best_of(wins[f'{metric}_winrate'])}")


def plot_pooled(pooled, means, path):
    prompts = list(pooled.sort_values("f1_score", ascending=False).index)
    width = 0.8 / len(prompts)

    fig, ax = plt.subplots(figsize=(max(7, 1.8 * len(METRICS) + 1.2 * len(prompts)), 4.5))
    for k, prompt in enumerate(prompts):
        x = [j + (k - (len(prompts) - 1) / 2) * width for j in range(len(METRICS))]
        ax.bar(x, [pooled.loc[prompt, m] for m in METRICS], width=width * 0.9,
               yerr=[means.loc[prompt, f"{m}_std"] for m in METRICS], capsize=3,
               error_kw={"elinewidth": 1, "ecolor": "#555555"},
               color=SERIES_COLORS[k % len(SERIES_COLORS)], label=prompt)

    ax.set_xticks(range(len(METRICS)), labels=[METRIC_LABELS[m] for m in METRICS])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score (pooled over all runs)")
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=min(len(prompts), 3), frameon=False)
    ax.set_title("Prompt comparison across all runs", loc="left", pad=30 + 18 * ((len(prompts) - 1) // 3))
    fig.text(0.01, 0.01, "Error bars: std of per-run scores", color="#666666", fontsize=8)
    _style_axes(ax)

    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    data = load_summaries(RESULTS_DIR)
    pooled = pooled_metrics(data)
    means = mean_metrics(data)
    wins = win_rates(data)

    print_report(data, pooled, means, wins)

    combined = pooled.add_prefix("pooled_").join(means).join(wins)
    combined.to_csv(OUTPUT_CSV)
    plot_pooled(pooled, means, OUTPUT_PNG)
    print(f"\nSaved {os.path.abspath(OUTPUT_CSV)}\nSaved {os.path.abspath(OUTPUT_PNG)}")


if __name__ == "__main__":
    main()
