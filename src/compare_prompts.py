"""Compare prompts across every grid run in the results folder.

Finds every summary.csv under RESULTS_DIR and ranks prompts per metric three ways.
Runs evaluate different numbers of rows, so every ranking is weighted by rows:
  - pooled:   TP/FP/FN/TN summed over all runs, metrics recomputed (each row counts once),
              with a 95% bootstrap confidence interval that is wider when fewer rows were seen
  - mean:     per-run scores averaged with each run weighted by its row count, with weighted std
  - win rate: share of head-to-head comparisons won, each comparison weighted by its row count.
              A comparison is one grid run with a fixed model/temperature/top_p, where every
              prompt saw the same rows.

Usage (from src/):  python compare_prompts.py
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluation import METRIC_LABELS, METRICS, SERIES_COLORS, _style_axes

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "prompt_selection_phase")
OUTPUT_CSV = os.path.join(RESULTS_DIR, "prompt_comparison.csv")
OUTPUT_PNG = os.path.join(RESULTS_DIR, "prompt_comparison.png")
# "params" holds extra model params (e.g. reasoning_effort) as JSON, so a high-reasoning
# experiment is never compared head-to-head with a no-reasoning one.
COMPARISON_KEYS = ["run", "model", "temperature", "top_p", "params"]
BOOTSTRAP_SAMPLES = 5000
CI_LEVEL = 0.95


def load_summaries(results_dir):
    frames = []
    for path in sorted(glob.glob(os.path.join(results_dir, "**", "summary.csv"), recursive=True)):
        df = pd.read_csv(path)
        df["run"] = os.path.relpath(os.path.dirname(path), results_dir)
        frames.append(df)
    if not frames:
        raise SystemExit(f"No summary.csv found under {os.path.abspath(results_dir)}")

    data = pd.concat(frames, ignore_index=True)
    # Summaries from before custom params existed have no "params" column: treat as no params.
    data["params"] = data["params"].fillna("{}") if "params" in data else "{}"
    data["rows"] = data[["tp", "fp", "fn", "tn"]].sum(axis=1)  # rows actually evaluated
    data = data[data["rows"] > 0]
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


def bootstrap_ci(tp, fp, fn, tn, rng):
    """95% CI for each metric: resample the confusion matrix from its observed proportions."""
    n = tp + fp + fn + tn
    draws = rng.multinomial(n, np.array([tp, fp, fn, tn]) / n, size=BOOTSTRAP_SAMPLES)
    btp, bfp, bfn, btn = draws.T.astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(btp + bfp > 0, btp / (btp + bfp), 0)
        recall = np.where(btp + bfn > 0, btp / (btp + bfn), 0)
        samples = {
            "accuracy": (btp + btn) / n,
            "precision": precision,
            "recall": recall,
            "f1_score": np.where(precision + recall > 0,
                                 2 * precision * recall / (precision + recall), 0),
        }
    alpha = (1 - CI_LEVEL) / 2
    ci = {}
    for metric, values in samples.items():
        ci[f"{metric}_lo"], ci[f"{metric}_hi"] = np.quantile(values, [alpha, 1 - alpha])
    return ci


def pooled_metrics(data, seed=0):
    rng = np.random.default_rng(seed)
    counts = data.groupby("prompt_name")[["tp", "fp", "fn", "tn"]].sum()
    pooled = pd.DataFrame([{**metrics_from_counts(*row), **bootstrap_ci(*row, rng)}
                           for row in counts.itertuples(index=False)], index=counts.index)
    pooled["rows"] = counts.sum(axis=1)
    return pooled


def mean_metrics(data):
    """Per-run scores averaged with each run weighted by how many rows it evaluated."""
    stats = {}
    for prompt, group in data.groupby("prompt_name"):
        w = group["rows"].to_numpy(dtype=float)
        row = {"runs": len(group)}
        for metric in METRICS:
            x = group[metric].to_numpy(dtype=float)
            mean = np.average(x, weights=w)
            row[f"{metric}_mean"] = mean
            row[f"{metric}_std"] = np.sqrt(np.average((x - mean) ** 2, weights=w)) if len(x) > 1 else np.nan
        stats[prompt] = row
    return pd.DataFrame.from_dict(stats, orient="index")


def win_rates(data):
    """The best prompt in each comparison wins (ties split it); each comparison weighs its row count."""
    wins = {m: {} for m in METRICS}
    played = {}
    comparisons = {}
    for _, group in data.groupby(COMPARISON_KEYS):
        if group["prompt_name"].nunique() < 2:
            continue  # nothing to compare against
        weight = group["rows"].min()  # rows every prompt in this comparison was scored on
        for prompt in group["prompt_name"].unique():
            played[prompt] = played.get(prompt, 0) + weight
            comparisons[prompt] = comparisons.get(prompt, 0) + 1
        for metric in METRICS:
            best = group[group[metric] == group[metric].max()]["prompt_name"].unique()
            for prompt in best:
                wins[metric][prompt] = wins[metric].get(prompt, 0) + weight / len(best)

    table = pd.DataFrame({f"{m}_winrate": {p: wins[m].get(p, 0) / n for p, n in played.items()}
                          for m in METRICS})
    table["comparisons"] = pd.Series(comparisons)
    return table


def clearly_best(pooled, metric):
    """True if the leader's CI lies entirely above every other prompt's CI."""
    ranked = pooled.sort_values(metric, ascending=False)
    if len(ranked) < 2:
        return True
    leader_lo = ranked[f"{metric}_lo"].iloc[0]
    return bool((ranked[f"{metric}_hi"].iloc[1:] < leader_lo).all())


def best_of(series):
    """Name(s) of the top scorer; ties are joined with ' = '."""
    top = series.max()
    return " = ".join(series[(series - top).abs() < 1e-9].index)


def print_report(data, pooled, means, wins):
    print(f"Found {data['run'].nunique()} runs, {len(data)} experiments, "
          f"{data['prompt_name'].nunique()} prompts, models: {', '.join(data['model'].unique())}\n")

    rows = pooled["rows"]
    if rows.nunique() > 1:
        print(f"Rows evaluated per prompt range from {rows.min()} to {rows.max()}; "
              "prompts with fewer rows have wider confidence intervals.")
    missing = {p: data["run"].nunique() - n for p, n in data.groupby("prompt_name")["run"].nunique().items()}
    for prompt, n in missing.items():
        if n:
            print(f"Note: '{prompt}' is missing from {n} run(s), so it was scored on different rows; "
                  "compare it mainly by win rate.")

    for metric in METRICS:
        label = METRIC_LABELS[metric]
        table = pd.DataFrame({
            "rows": pooled["rows"],
            "pooled": pooled[metric],
            "95% CI": [f"[{lo:.3f}, {hi:.3f}]" for lo, hi in
                       zip(pooled[f"{metric}_lo"], pooled[f"{metric}_hi"])],
            "w.mean": means[f"{metric}_mean"],
            "w.std": means[f"{metric}_std"],
            "win rate": wins[f"{metric}_winrate"] if not wins.empty else float("nan"),
        }).sort_values(["pooled", "w.mean"], ascending=False)
        print(f"\n=== {label} ===")
        print(table.to_string(float_format=lambda v: f"{v:.3f}"))
        verdict = "clearly ahead" if clearly_best(pooled, metric) else "CIs overlap, not a clear winner"
        print(f"Best (pooled): {best_of(pooled[metric])}  ({verdict})")

    print("\n=== Best prompt per metric ===")
    for metric in METRICS:
        print(f"{METRIC_LABELS[metric]}:")
        verdict = "" if clearly_best(pooled, metric) else "  (not significant)"
        print(f"  pooled:   {best_of(pooled[metric])}{verdict}")
        print(f"  w.mean:   {best_of(means[f'{metric}_mean'])}")
        if not wins.empty:
            print(f"  win rate: {best_of(wins[f'{metric}_winrate'])}")


def plot_pooled(pooled, path):
    prompts = list(pooled.sort_values("f1_score", ascending=False).index)
    width = 0.8 / len(prompts)

    fig, ax = plt.subplots(figsize=(max(7, 1.8 * len(METRICS) + 1.2 * len(prompts)), 4.5))
    for k, prompt in enumerate(prompts):
        x = [j + (k - (len(prompts) - 1) / 2) * width for j in range(len(METRICS))]
        values = [pooled.loc[prompt, m] for m in METRICS]
        yerr = [[v - pooled.loc[prompt, f"{m}_lo"] for v, m in zip(values, METRICS)],
                [pooled.loc[prompt, f"{m}_hi"] - v for v, m in zip(values, METRICS)]]
        ax.bar(x, values, width=width * 0.9, yerr=yerr, capsize=3,
               error_kw={"elinewidth": 1, "ecolor": "#555555"},
               color=SERIES_COLORS[k % len(SERIES_COLORS)],
               label=f"{prompt} (n={pooled.loc[prompt, 'rows']})")

    ax.set_xticks(range(len(METRICS)), labels=[METRIC_LABELS[m] for m in METRICS])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score (pooled over all runs)")
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=min(len(prompts), 3), frameon=False)
    ax.set_title("Prompt comparison across all runs", loc="left", pad=30 + 18 * ((len(prompts) - 1) // 3))
    fig.text(0.01, 0.01, "Error bars: 95% bootstrap confidence interval (wider = fewer rows evaluated)",
             color="#666666", fontsize=8)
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
    plot_pooled(pooled, OUTPUT_PNG)
    print(f"\nSaved {os.path.abspath(OUTPUT_CSV)}\nSaved {os.path.abspath(OUTPUT_PNG)}")


if __name__ == "__main__":
    main()
