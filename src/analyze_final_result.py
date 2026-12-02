"""In-depth statistical report on the final test (results/final_test).

Every experiment classified the same 1534 PURE test rows, so all comparisons are *paired*
(same items), which gives far more power than comparing summary numbers.

What it computes
  1. Extended metrics per experiment (accuracy, precision, recall, specificity, F1, balanced
     accuracy, MCC, Cohen's kappa vs. truth) with 95% paired-bootstrap confidence intervals,
     next to two baselines: "always Req" and a modal-verb keyword rule (shall/must/should/will).
  2. Omnibus test: Cochran's Q - do the experiments differ at all in which rows they get right?
  3. Pairwise tests: exact McNemar on correctness (Holm-corrected) + bootstrap CIs on the
     F1 / MCC / accuracy difference for every pair.
  4. Factor effects: every pair of experiments that differs in exactly one factor (prompt,
     model, reasoning effort) is a controlled contrast of that factor.
  5. Error profile: precision-recall trade-off (FP vs FN).
  6. Agreement: pairwise Cohen's kappa between experiments, Fleiss' kappa, how many experiments
     get each row right, majority-vote ensemble and oracle upper bound.
  7. Breakdowns: by source document, by requirement length, by presence of modal verbs.
  8. Hard items: rows every experiment got wrong (for qualitative error analysis).

Outputs go to results/final_test/report/: report.html (self-contained, figures embedded),
the figures as PNG files, and CSV tables.

Usage (from src/):  python analyze_final_result.py
"""
import base64
import glob
import html
import json
import math
import os
import re
from fractions import Fraction
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator

from evaluation import SERIES_COLORS, TEXT_SECONDARY, _style_axes

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "..", "results", "final_test")
TEST_CSV = os.path.join(HERE, "..", "data", "PURE_test.csv")
OUT_DIR = os.path.join(RESULTS_DIR, "report")

BOOTSTRAP_SAMPLES = 5000
CI_LEVEL = 0.95
ALPHA = 0.05
SEED = 0

METRICS = ["accuracy", "precision", "recall", "specificity", "f1",
           "balanced_accuracy", "mcc", "kappa"]
LABELS = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
          "specificity": "Specificity", "f1": "F1", "balanced_accuracy": "Balanced acc.",
          "mcc": "MCC", "kappa": "Cohen's κ"}
FACTORS = ["prompt", "model", "reasoning_effort"]
# Short names for figures; prompts/models not listed keep their full name.
PROMPT_ALIASES = {"ai-generated-from-training-patterns": "AI-patterns", "naive-zero-shot": "naive"}
MODEL_PREFIX_TO_DROP = "gemini-"
MODAL_RE = re.compile(r"\b(?:shall|must|should|will)\b", re.IGNORECASE)

GRID = "#e5e5e5"
BASELINE_INK = "#888888"
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#ec4647", "#efefef", "#257de0"])
SEQUENTIAL = LinearSegmentedColormap.from_list("blues", ["#f4f8fe", "#9dc8f7", "#2370cd", "#0e3d7e"])


# ---------------------------------------------------------------- statistics helpers

def metrics_from_counts(tp, fp, fn, tn):
    """All metrics from confusion counts. Works on scalars and on numpy arrays (bootstrap)."""
    tp, fp, fn, tn = (np.asarray(v, dtype=float) for v in (tp, fp, fn, tn))
    n = tp + fp + fn + tn
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        recall = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        specificity = np.where(tn + fp > 0, tn / (tn + fp), 0.0)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
        denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        mcc = np.where(denom > 0, (tp * tn - fp * fn) / denom, 0.0)
        po = (tp + tn) / n
        pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2
        kappa = np.where(pe < 1, (po - pe) / (1 - pe), 0.0)
    out = {"accuracy": po, "precision": precision, "recall": recall, "specificity": specificity,
           "f1": f1, "balanced_accuracy": (recall + specificity) / 2, "mcc": mcc, "kappa": kappa}
    return {k: (float(v) if np.ndim(v) == 0 else v) for k, v in out.items()}


def counts(pred, y, axis=-1):
    return ((pred & y).sum(axis), (pred & ~y).sum(axis), (~pred & y).sum(axis), (~pred & ~y).sum(axis))


def wilson_ci(k, n, level=CI_LEVEL):
    if n == 0:
        return (np.nan, np.nan)
    z = _z(level)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def _z(level):
    # inverse normal CDF by bisection on erf (no scipy needed)
    target = 1 - (1 - level) / 2
    lo, hi = 0.0, 10.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if 0.5 * (1 + math.erf(mid / math.sqrt(2))) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value from the discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1))
    return float(min(Fraction(1), Fraction(2 * tail, 2 ** n)))


def chi2_sf(x, df):
    """Survival function of the chi-square distribution (regularized upper gamma), via series."""
    if x <= 0:
        return 1.0
    a, z = df / 2, x / 2
    # lower regularized gamma P(a, z) = z^a e^-z / Gamma(a+1) * sum_n z^n / ((a+1)...(a+n))
    term, total, n = 1.0, 1.0, 0
    while term > 1e-17 * total and n < 10000:
        n += 1
        term *= z / (a + n)
        total += term
    log_p = a * math.log(z) - z - math.lgamma(a + 1) + math.log(total)
    return max(0.0, 1.0 - math.exp(log_p)) if log_p < 0 else 0.0


def cochran_q(correct):
    """correct: (k experiments, n items) boolean. Returns (Q, df, p)."""
    x = correct.astype(float)
    k = x.shape[0]
    col = x.sum(axis=1)       # per experiment
    row = x.sum(axis=0)       # per item
    total = x.sum()
    denom = k * total - (row ** 2).sum()
    q = (k - 1) * (k * (col ** 2).sum() - total ** 2) / denom if denom > 0 else 0.0
    return q, k - 1, chi2_sf(q, k - 1)


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def cohen_kappa(a, b):
    po = (a == b).mean()
    pa, pb = a.mean(), b.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def fleiss_kappa(preds):
    """preds: (raters, items) boolean, two categories."""
    m, _ = preds.shape
    n_true = preds.sum(axis=0)
    counts_ = np.stack([n_true, m - n_true], axis=1).astype(float)
    p_items = ((counts_ ** 2).sum(axis=1) - m) / (m * (m - 1))
    p_bar = p_items.mean()
    p_cat = counts_.sum(axis=0) / counts_.sum()
    pe = (p_cat ** 2).sum()
    return (p_bar - pe) / (1 - pe)


def fmt_p(p):
    if p < 1e-4:
        return "<0.0001"
    return f"{p:.4f}"


def p_eq(p):
    """'p = 0.0123' or 'p < 0.0001'."""
    text = fmt_p(p)
    return f"p < {text[1:]}" if text.startswith("<") else f"p = {text}"


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


# ---------------------------------------------------------------- loading

def load():
    summary = pd.read_csv(os.path.join(RESULTS_DIR, "summary.csv"))
    test = pd.read_csv(TEST_CSV)
    y = (test["Req/Not Req"] == "Req").to_numpy()

    experiments = []
    for _, row in summary.iterrows():
        res = pd.read_csv(os.path.join(RESULTS_DIR, row["name"], "results.csv"))
        res = res.set_index("index").reindex(range(len(test)))
        if res["predicted"].isna().any():
            missing = int(res["predicted"].isna().sum())
            raise SystemExit(f"{row['name']}: {missing} test rows have no prediction; "
                             "this report needs every experiment scored on every row.")
        actual = res["actual"].astype(bool).to_numpy()
        if not (actual == y).all():
            raise SystemExit(f"{row['name']}: 'actual' column does not match {TEST_CSV}")

        params = json.loads(row["params"]) if isinstance(row.get("params"), str) else {}
        prompt = os.path.splitext(os.path.basename(str(row["prompt"]).replace("\\", "/")))[0]
        model = row["model"].split("/")[-1]
        effort = params.get("reasoning_effort", "default")
        experiments.append({
            "name": row["name"],
            "prompt": prompt,
            "model": model,
            "reasoning_effort": effort,
            "label": f"{prompt} | {model} | re={effort}",
            "pred": res["predicted"].astype(bool).to_numpy(),
            "response_chars": res["raw_response"].astype(str).str.len().to_numpy(),
        })
    for k, e in enumerate(experiments):
        e["color"] = SERIES_COLORS[k % len(SERIES_COLORS)]
    return test, y, experiments


def short_labels(experiments):
    """Drop the label parts that every experiment shares, to keep figures readable."""
    varying = [f for f in FACTORS if len({e[f] for e in experiments}) > 1] or FACTORS
    for e in experiments:
        e["short"] = " | ".join(
            (f"re={e[f]}" if f == "reasoning_effort" else short_level(f, e[f])) for f in varying)


def short_level(factor, value):
    if factor == "prompt":
        return PROMPT_ALIASES.get(value, value)
    if factor == "model":
        return str(value).removeprefix(MODEL_PREFIX_TO_DROP)
    return str(value)


# ---------------------------------------------------------------- analyses

def bootstrap(y, experiments, rng):
    """Paired bootstrap: the same resampled rows for every experiment, so differences are paired."""
    n = len(y)
    idx = rng.integers(0, n, size=(BOOTSTRAP_SAMPLES, n))
    yb = y[idx]
    boot = {}
    for e in experiments:
        pb = e["pred"][idx]
        boot[e["name"]] = metrics_from_counts(*counts(pb, yb, axis=1))
    return boot, idx


def percentile_ci(samples):
    a = (1 - CI_LEVEL) / 2
    lo, hi = np.quantile(samples, [a, 1 - a])
    return float(lo), float(hi)


def metric_table(y, experiments, boot, baselines):
    rows = []
    for e in experiments:
        tp, fp, fn, tn = (int(v) for v in counts(e["pred"], y))
        point = metrics_from_counts(tp, fp, fn, tn)
        row = {"experiment": e["label"], "tp": tp, "fp": fp, "fn": fn, "tn": tn,
               "median_response_chars": float(np.median(e["response_chars"]))}
        for m in METRICS:
            row[m] = point[m]
            row[f"{m}_lo"], row[f"{m}_hi"] = percentile_ci(boot[e["name"]][m])
        rows.append(row)
    for name, pred in baselines.items():
        tp, fp, fn, tn = (int(v) for v in counts(pred, y))
        point = metrics_from_counts(tp, fp, fn, tn)
        rows.append({"experiment": f"[baseline] {name}", "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                     **point})
    return pd.DataFrame(rows)


def pairwise_tests(y, experiments, boot):
    rows = []
    for a, b in combinations(experiments, 2):
        ca, cb = a["pred"] == y, b["pred"] == y
        only_a, only_b = int((ca & ~cb).sum()), int((~ca & cb).sum())
        row = {"A": a["label"], "B": b["label"], "A_short": a["short"], "B_short": b["short"],
               "A_only_correct": only_a, "B_only_correct": only_b,
               "mcnemar_p": mcnemar_exact(only_a, only_b)}
        for m in ("accuracy", "f1", "mcc"):
            diff = boot[a["name"]][m] - boot[b["name"]][m]
            point = metrics_from_counts(*counts(a["pred"], y))[m] - metrics_from_counts(*counts(b["pred"], y))[m]
            row[f"delta_{m}"] = point
            row[f"delta_{m}_lo"], row[f"delta_{m}_hi"] = percentile_ci(diff)
            row[f"delta_{m}_p_boot"] = float(min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean())))
        rows.append(row)
    df = pd.DataFrame(rows)
    df["mcnemar_p_holm"] = holm(df["mcnemar_p"])
    df["significant"] = df["mcnemar_p_holm"] < ALPHA
    return df


def factor_contrasts(y, experiments, boot):
    """Pairs of experiments that differ in exactly one factor = controlled effect of that factor."""
    first_seen = {f: list(dict.fromkeys(e[f] for e in experiments)) for f in FACTORS}
    rows = []
    for a, b in combinations(experiments, 2):
        diff = [f for f in FACTORS if a[f] != b[f]]
        if len(diff) != 1:
            continue
        factor = diff[0]
        # orient consistently per factor: the level that appears first in summary.csv
        # (i.e. in the better-ranked experiment) is always on the left of the minus sign
        if first_seen[factor].index(a[factor]) > first_seen[factor].index(b[factor]):
            a, b = b, a
        held = ", ".join(f"{f}={short_level(f, a[f])}" for f in FACTORS if f != factor)
        ca, cb = a["pred"] == y, b["pred"] == y
        row = {"factor": factor, "contrast": f"{short_level(factor, a[factor])} − {short_level(factor, b[factor])}",
               "held_fixed": held,
               "mcnemar_p": mcnemar_exact(int((ca & ~cb).sum()), int((~ca & cb).sum()))}
        pa, pb = metrics_from_counts(*counts(a["pred"], y)), metrics_from_counts(*counts(b["pred"], y))
        for m in ("accuracy", "precision", "recall", "f1", "mcc"):
            d = boot[a["name"]][m] - boot[b["name"]][m]
            row[f"delta_{m}"] = pa[m] - pb[m]
            row[f"delta_{m}_lo"], row[f"delta_{m}_hi"] = percentile_ci(d)
        rows.append(row)
    df = pd.DataFrame(rows)
    if not df.empty:
        df["mcnemar_p_holm"] = holm(df["mcnemar_p"])
    return df


def agreement(y, experiments):
    preds = np.stack([e["pred"] for e in experiments])
    k = len(experiments)
    kappa = np.ones((k, k))
    for i, j in combinations(range(k), 2):
        kappa[i, j] = kappa[j, i] = cohen_kappa(preds[i], preds[j])
    n_correct = (preds == y).sum(axis=0)
    vote = preds.sum(axis=0) * 2 >= k     # ties (even k) go to "Req"
    oracle = n_correct > 0
    return {
        "kappa": kappa,
        "fleiss": fleiss_kappa(preds),
        "n_correct": n_correct,
        "vote": vote,
        "vote_metrics": metrics_from_counts(*counts(vote, y)),
        "oracle_accuracy": float(oracle.mean()),
        "unanimous_share": float(((preds.sum(axis=0) == 0) | (preds.sum(axis=0) == k)).mean()),
    }


def by_group(y, experiments, groups, group_name):
    rows = []
    for g in groups.dropna().unique():
        mask = (groups == g).to_numpy()
        n = int(mask.sum())
        for e in experiments:
            k = int(((e["pred"] == y) & mask).sum())
            lo, hi = wilson_ci(k, n)
            rows.append({group_name: g, "experiment": e["label"], "short": e["short"], "n": n,
                         "req_share": float(y[mask].mean()), "accuracy": k / n,
                         "accuracy_lo": lo, "accuracy_hi": hi})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures

def _legend_handles(experiments):
    return [plt.Line2D([], [], marker="o", linestyle="", markersize=8, color=e["color"],
                       label=e["short"]) for e in experiments]


def fig_metrics_ci(table, experiments, path):
    exp_rows = table[~table["experiment"].str.startswith("[baseline]")].reset_index(drop=True)
    base_rows = table[table["experiment"].str.startswith("[baseline]")]
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.6))
    for ax, m in zip(axes.flat, METRICS):
        for i, e in enumerate(experiments):
            r = exp_rows.iloc[i]
            yy = len(experiments) - 1 - i
            ax.plot([r[f"{m}_lo"], r[f"{m}_hi"]], [yy, yy], color=e["color"], linewidth=2,
                    solid_capstyle="round")
            ax.plot(r[m], yy, "o", color=e["color"], markersize=8,
                    markeredgecolor="white", markeredgewidth=2)
        for style, (_, b) in zip(["--", ":"], base_rows.iterrows()):
            ax.axvline(b[m], color=BASELINE_INK, linestyle=style, linewidth=1)
        lo = min(exp_rows[f"{m}_lo"].min(), base_rows[m].min())
        hi = max(exp_rows[f"{m}_hi"].max(), base_rows[m].max())
        pad = (hi - lo) * 0.08 + 0.005
        ax.set_xlim(lo - pad, min(1.0, hi + pad) if hi < 1 else 1.01)
        ax.set_yticks([])
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.set_title(LABELS[m], loc="left", fontsize=11)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        _style_axes(ax)
        ax.spines["left"].set_visible(False)
    handles = _legend_handles(experiments)
    handles += [plt.Line2D([], [], color=BASELINE_INK, linestyle=s, label=b.replace("[baseline] ", "Baseline: "))
                for s, b in zip(["--", ":"], base_rows["experiment"])]
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 4), frameon=False)
    fig.suptitle("Metrics with 95% paired-bootstrap confidence intervals", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.1, 1, 0.97))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_pairwise(pairs, experiments, path, metric="f1"):
    k = len(experiments)
    idx = {e["label"]: i for i, e in enumerate(experiments)}
    delta = np.zeros((k, k))
    pmat = np.ones((k, k))
    for _, r in pairs.iterrows():
        i, j = idx[r["A"]], idx[r["B"]]
        delta[i, j], delta[j, i] = r[f"delta_{metric}"], -r[f"delta_{metric}"]
        pmat[i, j] = pmat[j, i] = r["mcnemar_p_holm"]
    lim = max(abs(delta).max(), 1e-6)
    fig, ax = plt.subplots(figsize=(1.6 * k + 3.5, 1.1 * k + 2))
    ax.imshow(delta, cmap=DIVERGING, vmin=-lim, vmax=lim)
    names = [e["short"] for e in experiments]
    ax.set_xticks(range(k), labels=names, rotation=30, ha="right")
    ax.set_yticks(range(k), labels=names)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(k):
        for j in range(k):
            if i == j:
                ax.text(j, i, "—", ha="center", va="center", color=TEXT_SECONDARY)
                continue
            ax.text(j, i, f"{delta[i, j]:+.3f}\n{stars(pmat[i, j])}", ha="center", va="center",
                    fontsize=9, color="#222222")
    ax.set_title(f"Δ {LABELS[metric]} (row − column)", loc="left")
    fig.text(0.01, 0.01, "Stars: exact McNemar test on correctness, Holm-corrected "
             "(* p<.05, ** p<.01, *** p<.001)", fontsize=8, color=TEXT_SECONDARY)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_factor_effects(contrasts, path):
    shown = ["accuracy", "precision", "recall", "f1", "mcc"]
    n = len(contrasts)
    fig, axes = plt.subplots(1, len(shown), figsize=(3.2 * len(shown) + 3, 0.7 * n + 2), sharey=True)
    labels = [f"{r['factor']}: {r['contrast']}\n({r['held_fixed']})" for _, r in contrasts.iterrows()]
    factor_color = {f: SERIES_COLORS[-1 - i] for i, f in enumerate(FACTORS)}
    for ax, m in zip(axes, shown):
        for i, (_, r) in enumerate(contrasts.iterrows()):
            yy = n - 1 - i
            c = factor_color[r["factor"]]
            ax.plot([r[f"delta_{m}_lo"], r[f"delta_{m}_hi"]], [yy, yy], color=c, linewidth=2)
            ax.plot(r[f"delta_{m}"], yy, "o", color=c, markersize=8, markeredgecolor="white",
                    markeredgewidth=2)
        ax.axvline(0, color=BASELINE_INK, linewidth=1)
        ax.set_title(f"Δ {LABELS[m]}", loc="left", fontsize=11)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        _style_axes(ax)
    axes[0].set_yticks(range(n), labels=labels[::-1], fontsize=8)
    fig.suptitle("Controlled factor effects (pairs differing in one factor), 95% bootstrap CI",
                 x=0.01, ha="left")
    fig.text(0.01, 0.01, "A CI that does not cross 0 indicates a reliable effect on that metric.",
             fontsize=8, color=TEXT_SECONDARY)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_precision_recall(table, experiments, path):
    exp_rows = table[~table["experiment"].str.startswith("[baseline]")].reset_index(drop=True)
    base_rows = table[table["experiment"].str.startswith("[baseline]")]
    fig, ax = plt.subplots(figsize=(7.5, 6))
    lo = min(exp_rows["recall_lo"].min(), exp_rows["precision_lo"].min(), base_rows["precision"].min()) - 0.03
    grid = np.linspace(0.01, 1, 300)
    for f in np.arange(0.70, 0.96, 0.05):    # iso-F1 curves
        r = grid
        p = f * r / (2 * r - f)
        ok = (p > 0) & (p <= 1.0)
        ax.plot(r[ok], p[ok], color=GRID, linewidth=1, zorder=0)
        y_end = f / (2 - f)
        if y_end < lo:
            continue
        ax.text(1.0, y_end, f" F1={f:.2f}", fontsize=7, color=TEXT_SECONDARY, va="center")
    for i, e in enumerate(experiments):
        r = exp_rows.iloc[i]
        ax.plot([r["recall_lo"], r["recall_hi"]], [r["precision"]] * 2, color=e["color"], linewidth=2)
        ax.plot([r["recall"]] * 2, [r["precision_lo"], r["precision_hi"]], color=e["color"], linewidth=2)
        ax.plot(r["recall"], r["precision"], "o", color=e["color"], markersize=9,
                markeredgecolor="white", markeredgewidth=2, zorder=3)
    for marker, (_, b) in zip(["s", "D"], base_rows.iterrows()):
        ax.plot(b["recall"], b["precision"], marker, color=BASELINE_INK, markersize=7)
    ax.set_xlim(lo, 1.0)
    ax.set_ylim(lo, 1.0)
    ax.set_xlabel("Recall (share of real requirements found)")
    ax.set_ylabel("Precision (share of 'Req' predictions that are right)")
    _style_axes(ax)
    handles = _legend_handles(experiments) + [
        plt.Line2D([], [], marker=m, linestyle="", color=BASELINE_INK, label=b.replace("[baseline] ", "Baseline: "))
        for m, b in zip(["s", "D"], base_rows["experiment"])]
    ax.legend(handles=handles, loc="lower left", frameon=False, fontsize=8)
    ax.set_title("Precision-recall trade-off (crosshairs: 95% CI)", loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_agreement(agree, experiments, path):
    k = len(experiments)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 0.9 * k + 3), gridspec_kw={"width_ratios": [1.2, 1]})
    kap = agree["kappa"]
    off_diag = kap[~np.eye(k, dtype=bool)]
    vmin = max(-1.0, np.floor((off_diag.min() - 0.1) * 10) / 10)
    ax1.imshow(kap, cmap=SEQUENTIAL, vmin=vmin, vmax=1)
    names = [e["short"] for e in experiments]
    ax1.set_xticks(range(k), labels=names, rotation=30, ha="right", fontsize=8)
    ax1.set_yticks(range(k), labels=names, fontsize=8)
    ax1.tick_params(length=0)
    for s in ax1.spines.values():
        s.set_visible(False)
    for i in range(k):
        for j in range(k):
            v = kap[i, j]
            ax1.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                     color="white" if (v - vmin) / (1 - vmin) > 0.55 else "#222222")
    ax1.set_title(f"Prediction agreement (Cohen's κ)  ·  Fleiss' κ = {agree['fleiss']:.3f}", loc="left", fontsize=10)

    nc = agree["n_correct"]
    values = np.bincount(nc, minlength=k + 1)
    bars = ax2.bar(range(k + 1), values, color=SERIES_COLORS[0], width=0.8)
    for b, v in zip(bars, values):
        ax2.text(b.get_x() + b.get_width() / 2, v, f"{v}\n({v / len(nc):.0%})", ha="center",
                 va="bottom", fontsize=8, color=TEXT_SECONDARY)
    ax2.set_xticks(range(k + 1))
    ax2.set_xlabel(f"Number of experiments (of {k}) that classified the row correctly")
    ax2.set_ylabel("Rows")
    ax2.set_ylim(0, values.max() * 1.18)
    ax2.grid(axis="y", color=GRID, linewidth=0.8)
    _style_axes(ax2)
    ax2.set_title("How hard is each row?", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_group_heatmap(df, experiments, group_name, order, row_labels, path, title):
    pivot = df.pivot(index=group_name, columns="experiment", values="accuracy")
    pivot = pivot.loc[order, [e["label"] for e in experiments]]
    vals = pivot.to_numpy()
    fig, ax = plt.subplots(figsize=(1.7 * len(experiments) + 4, 0.55 * len(order) + 2.2))
    vmin = max(0.0, np.floor(vals.min() * 10) / 10 - 0.05)
    ax.imshow(vals, cmap=SEQUENTIAL, vmin=vmin, vmax=1, aspect="auto")
    ax.set_xticks(range(len(experiments)), labels=[e["short"] for e in experiments],
                  rotation=25, ha="right", fontsize=8)
    ax.set_yticks(range(len(order)), labels=row_labels, fontsize=8)
    ax.xaxis.tick_top()
    plt.setp(ax.get_xticklabels(), ha="left", rotation=25)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=9,
                    color="white" if (v - vmin) / (1 - vmin) > 0.55 else "#222222")
    fig.suptitle(title, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_length(df, experiments, order, path):
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(order))
    for e in experiments:
        sub = df[df["experiment"] == e["label"]].set_index("length_bin").loc[order]
        err = 1 - sub["accuracy"]
        ax.plot(x, err, marker="o", markersize=8, linewidth=2, color=e["color"], label=e["short"],
                markeredgecolor="white", markeredgewidth=2)
    ax.set_xticks(x, labels=order)
    ax.set_xlabel("Requirement length (words, quintiles)")
    ax.set_ylabel("Error rate")
    ax.set_ylim(0, None)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    _style_axes(ax)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.18), ncol=2, frameon=False, fontsize=8)
    ax.set_title("Error rate by requirement length", loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_modal(df, experiments, order, path):
    fig, ax = plt.subplots(figsize=(9, 0.9 * len(order) + 2.5))
    k = len(experiments)
    offsets = np.linspace(0.25, -0.25, k)  # first experiment on top, as in the legend
    for off, e in zip(offsets, experiments):
        sub = df[df["experiment"] == e["label"]].set_index("subset").loc[order]
        yy = np.arange(len(order))[::-1] + off
        ax.errorbar(sub["accuracy"], yy,
                    xerr=[sub["accuracy"] - sub["accuracy_lo"], sub["accuracy_hi"] - sub["accuracy"]],
                    fmt="o", color=e["color"], markersize=7, elinewidth=1.5, capsize=0,
                    markeredgecolor="white", markeredgewidth=1.5, label=e["short"])
    n = df.drop_duplicates("subset").set_index("subset").loc[order, "n"]
    ax.set_yticks(np.arange(len(order))[::-1], labels=[f"{s}\n(n={c})" for s, c in zip(order, n)], fontsize=9)
    ax.set_xlabel("Accuracy (95% Wilson CI)")
    ax.set_xlim(0, 1.02)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    _style_axes(ax)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.15), ncol=2, frameon=False, fontsize=8)
    ax.set_title("Do the models lean on modal verbs (shall / must / should / will)?", loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- report (HTML)

CSS = """
:root { --ink:#1f2328; --muted:#5f6670; --line:#e3e6ea; --soft:#f6f8fa; --accent:#257de0;
        --good:#0f7b3f; --good-bg:#e3f4ea; --neutral-bg:#eef0f3; }
* { box-sizing:border-box; }
body { margin:0; font:15px/1.6 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; color:var(--ink); background:#fff; }
.layout { display:grid; grid-template-columns:230px minmax(0,1fr); max-width:1400px; margin:0 auto; }
nav { position:sticky; top:0; align-self:start; height:100vh; overflow:auto; padding:32px 20px; border-right:1px solid var(--line); font-size:14px; }
nav .title { font-weight:600; margin-bottom:12px; }
nav a { display:block; color:var(--muted); text-decoration:none; padding:4px 0; }
nav a:hover { color:var(--accent); }
main { padding:32px 48px 80px; min-width:0; }
h1 { font-size:28px; margin:0 0 4px; }
h2 { font-size:21px; margin:48px 0 12px; padding-top:12px; border-top:1px solid var(--line); }
h3 { font-size:17px; margin:28px 0 8px; }
.subtitle { color:var(--muted); margin:0 0 24px; max-width:80ch; }
p, li { max-width:85ch; }
code { font:13px ui-monospace,SFMono-Regular,Consolas,monospace; background:var(--soft); padding:1px 5px; border-radius:4px; }
.tiles { display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:12px; margin:16px 0 24px; }
.tile { border:1px solid var(--line); border-radius:8px; padding:14px 16px; }
.tile .label { color:var(--muted); font-size:13px; }
.tile .value { font-size:26px; font-weight:600; font-variant-numeric:tabular-nums; }
.tile .detail { color:var(--muted); font-size:13px; }
figure { margin:20px 0; }
figure img { max-width:100%; height:auto; border:1px solid var(--line); border-radius:8px; }
figcaption { color:var(--muted); font-size:13px; margin-top:6px; max-width:85ch; }
.table-wrap { overflow-x:auto; margin:12px 0 20px; }
table { border-collapse:collapse; font-size:13.5px; }
th, td { padding:6px 12px; border-bottom:1px solid var(--line); text-align:left; vertical-align:top; }
th { background:var(--soft); font-weight:600; white-space:nowrap; }
td.num { text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; }
tr.baseline td { color:var(--muted); font-style:italic; }
tr.best td { font-weight:600; }
.badge { display:inline-block; padding:1px 8px; border-radius:10px; font-size:12px; font-weight:600; white-space:nowrap; }
.badge.sig { background:var(--good-bg); color:var(--good); }
.badge.ns { background:var(--neutral-bg); color:var(--muted); }
ul.findings li { margin-bottom:6px; }
details { margin:12px 0; }
summary { cursor:pointer; color:var(--accent); }
.note { color:var(--muted); font-size:14px; }
@media (max-width:900px) { .layout { grid-template-columns:1fr; } nav { display:none; } main { padding:24px; } }
@media print { nav { display:none; } .layout { display:block; } figure { break-inside:avoid; } }
"""


class Markup(str):
    """A string that is already safe HTML (not escaped by html_table)."""


def esc(v):
    return html.escape(str(v))


def html_table(df, num_cols=(), row_class=None, floatfmt="{:.3f}"):
    head = "".join(f"<th>{esc(c)}</th>" for c in df.columns)
    body = []
    for i, (_, r) in enumerate(df.iterrows()):
        cells = []
        for c in df.columns:
            v = r[c]
            if isinstance(v, Markup):
                text = str(v)
            elif isinstance(v, (float, np.floating)):
                text = esc(floatfmt.format(v))
            else:
                text = esc(v)
            numeric = c in num_cols or (isinstance(v, (int, float, np.integer, np.floating))
                                        and not isinstance(v, (bool, np.bool_)))
            cells.append(f'<td class="num">{text}</td>' if numeric else f"<td>{text}</td>")
        cls = row_class(i, r) if row_class else ""
        body.append(f'<tr class="{cls}">' + "".join(cells) + "</tr>")
    return (f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def badge(p):
    return Markup(f'<span class="badge {"sig" if p < ALPHA else "ns"}">{stars(p)}</span>')


def figure(filename, caption):
    """Embed the PNG as base64 so report.html is a single self-contained file."""
    with open(os.path.join(OUT_DIR, filename), "rb") as f:
        data = base64.b64encode(f.read()).decode("ascii")
    alt = re.sub(r"<[^>]+>", "", caption)
    return (f'<figure><img src="data:image/png;base64,{data}" alt="{esc(alt)}">'
            f"<figcaption>{caption}</figcaption></figure>")


def ci(r, m, signed=False):
    f = "{:+.3f}" if signed else "{:.3f}"
    return f"{f.format(r[m])} [{f.format(r[f'{m}_lo'])}, {f.format(r[f'{m}_hi'])}]"


def write_report(path, test, y, experiments, table, q, pairs, contrasts, agree, docs, lengths,
                 modal, hard, length_order, modal_order):
    n, n_req = len(y), int(y.sum())
    exp_rows = table[~table["experiment"].str.startswith("[baseline]")].reset_index(drop=True)
    base_rows = table[table["experiment"].str.startswith("[baseline]")]
    always = base_rows.iloc[0]
    best_f1 = exp_rows.loc[exp_rows["f1"].idxmax()]
    best_mcc = exp_rows.loc[exp_rows["mcc"].idxmax()]
    vm = agree["vote_metrics"]
    n_hard = int((agree["n_correct"] == 0).sum())
    sig = pairs[pairs["significant"]]
    order = [e["short"] for e in experiments]

    sections = [("findings", "Key findings"), ("data", "1. Test set"), ("metrics", "2. Metrics"),
                ("tests", "3. Significance tests"), ("factors", "4. Factor effects"),
                ("agreement", "5. Agreement"), ("errors", "6. Where errors happen"),
                ("hard", "7. Rows every run got wrong"), ("method", "Method notes")]
    H = []

    # ---- header + headline tiles
    H.append("<h1>Final test: statistical report</h1>")
    H.append(f'<p class="subtitle">{len(experiments)} experiments, each scored on the same {n} PURE test rows, '
             f"so all comparisons are paired. Intervals are {CI_LEVEL:.0%} percentile intervals from "
             f"{BOOTSTRAP_SAMPLES:,} paired bootstrap resamples. Generated by "
             "<code>src/analyze_final_result.py</code>.</p>")
    H.append('<div class="tiles">')
    for label, value, detail in [
        ("Best F1", f"{best_f1['f1']:.3f}",
         f"{esc(best_f1['experiment'])}<br>CI [{best_f1['f1_lo']:.3f}, {best_f1['f1_hi']:.3f}]"),
        ("Best MCC", f"{best_mcc['mcc']:.3f}",
         f"{esc(best_mcc['experiment'])}<br>CI [{best_mcc['mcc_lo']:.3f}, {best_mcc['mcc_hi']:.3f}]"),
        ("Cochran's Q", f"{q[0]:.1f}", f"df = {q[1]}, {p_eq(q[2])}"),
        ("Significant pairs", f"{len(sig)} / {len(pairs)}", "exact McNemar, Holm-corrected"),
        ("Wrong in every run", f"{n_hard}", f"{n_hard / n:.1%} of rows"),
    ]:
        H.append(f'<div class="tile"><div class="label">{label}</div><div class="value">{value}</div>'
                 f'<div class="detail">{detail}</div></div>')
    H.append("</div>")

    # ---- key findings
    H.append('<h2 id="findings">Key findings</h2><ul class="findings">')
    H.append(f"<li><strong>Best F1:</strong> {esc(best_f1['experiment'])}: {ci(best_f1, 'f1')}.</li>")
    H.append(f"<li><strong>Best MCC</strong> (robust to the {n_req / n:.0%} / {1 - n_req / n:.0%} class "
             f"imbalance): {esc(best_mcc['experiment'])}: {ci(best_mcc, 'mcc')}.</li>")
    H.append(f"<li><strong>Omnibus:</strong> Cochran's Q = {q[0]:.2f} (df = {q[1]}), {p_eq(q[2])}: the "
             "experiments " + ("<strong>do</strong> differ in which rows they get right." if q[2] < ALPHA
                               else "show <strong>no</strong> detectable difference in correctness.") + "</li>")
    H.append(f"<li><strong>Pairwise:</strong> {len(sig)} of {len(pairs)} pairs differ significantly in accuracy "
             f"(exact McNemar, Holm-corrected, α = {ALPHA}).</li>")
    for _, r in contrasts.iterrows():
        lo, hi = r["delta_f1_lo"], r["delta_f1_hi"]
        verdict = "CI excludes 0" if lo > 0 or hi < 0 else "CI crosses 0, not reliable"
        H.append(f"<li><strong>{esc(r['factor'])}</strong> ({esc(r['contrast'])}, with {esc(r['held_fixed'])}): "
                 f"ΔF1 = {ci(r, 'delta_f1', signed=True)} ({verdict}); "
                 f"Δprecision = {r['delta_precision']:+.3f}, Δrecall = {r['delta_recall']:+.3f}.</li>")
    H.append(f"<li><strong>Ensemble:</strong> a majority vote of all {len(experiments)} experiments reaches "
             f"accuracy {vm['accuracy']:.3f} / F1 {vm['f1']:.3f}; an oracle that picks the right experiment per "
             f"row would reach accuracy {agree['oracle_accuracy']:.3f}. {n_hard} rows ({n_hard / n:.1%}) are "
             "wrong in every experiment.</li>")
    H.append("</ul>")

    # ---- data
    H.append('<h2 id="data">1. Test set</h2>')
    H.append(f"<p>{n} rows: {n_req} <code>Req</code> ({n_req / n:.1%}) and {n - n_req} <code>Not_Req</code> "
             f"({1 - n_req / n:.1%}). Because the classes are imbalanced, accuracy alone is misleading: "
             f"predicting <code>Req</code> for everything already scores {always['accuracy']:.3f} accuracy and "
             f"{always['f1']:.3f} F1. MCC, balanced accuracy and Cohen's κ correct for this "
             "(0 = chance level).</p>")
    doc_counts = test.groupby("Name of Doc")["Req/Not Req"].agg(
        rows="size", req_share=lambda s: (s == "Req").mean()).sort_values("rows", ascending=False).reset_index()
    doc_counts["req_share"] = doc_counts["req_share"].map(lambda v: f"{v:.1%}")
    H.append(html_table(doc_counts.rename(columns={"Name of Doc": "Document", "rows": "Rows",
                                                   "req_share": "Req share"}), num_cols={"Req share"}))

    # ---- metrics
    H.append('<h2 id="metrics">2. Metrics with confidence intervals</h2>')
    H.append(figure("fig1_metrics_ci.png", "Dots are point estimates, bars are 95% paired-bootstrap CIs. "
                    "Gray lines are the two fixed-rule baselines."))
    best_i = exp_rows["f1"].idxmax()
    t = pd.DataFrame({"Experiment": exp_rows["experiment"],
                      **{LABELS[m]: [ci(r, m) for _, r in exp_rows.iterrows()]
                         for m in ["accuracy", "precision", "recall", "specificity", "f1", "mcc"]}})
    H.append(html_table(t, num_cols=set(t.columns) - {"Experiment"},
                        row_class=lambda i, r: "best" if i == best_i else ""))
    H.append("<h3>Confusion counts and baselines</h3>")
    H.append('<p class="note">Baselines are fixed rules, so they have no CIs. TP = real requirement predicted '
             "as <code>Req</code>; FP = non-requirement predicted as <code>Req</code>. Longer median responses "
             "mean the model wrote out its reasoning before giving the label.</p>")
    cols = ["experiment", "tp", "fp", "fn", "tn", "accuracy", "f1", "balanced_accuracy", "mcc", "kappa",
            "median_response_chars"]
    ct = table[cols].copy()
    ct["median_response_chars"] = ct["median_response_chars"].map(lambda v: "" if pd.isna(v) else f"{v:.0f}")
    ct = ct.rename(columns={**LABELS, "experiment": "Experiment", "tp": "TP", "fp": "FP", "fn": "FN",
                            "tn": "TN", "median_response_chars": "Median response chars"})
    H.append(html_table(ct, num_cols={"Median response chars"},
                        row_class=lambda i, r: "baseline" if str(r["Experiment"]).startswith("[baseline]") else ""))
    H.append(figure("fig4_precision_recall.png", "Further up and right is better. Gray curves are iso-F1 lines: "
                    "experiments on the same curve reach the same F1 by trading false positives for false "
                    "negatives differently."))

    # ---- tests
    H.append('<h2 id="tests">3. Are the differences real?</h2>')
    H.append(f"<p><strong>Cochran's Q</strong> tests whether all {len(experiments)} experiments have the same "
             f"probability of being correct on a row: Q = {q[0]:.2f}, df = {q[1]}, {p_eq(q[2])}.</p>")
    H.append("<p><strong>Pairwise exact McNemar tests</strong> look only at the rows where two experiments "
             "disagree on correctness. The Holm correction controls the family-wise error rate across all "
             "pairs.</p>")
    H.append(figure("fig2_pairwise_f1.png", "Cell = F1 of the row experiment minus F1 of the column experiment. "
                    "Stars come from the McNemar test on correctness (* p&lt;.05, ** p&lt;.01, *** p&lt;.001)."))
    pt = pd.DataFrame({
        "A": pairs["A_short"], "B": pairs["B_short"],
        "Only A right": pairs["A_only_correct"], "Only B right": pairs["B_only_correct"],
        "Δ accuracy [CI]": [ci(r, "delta_accuracy", True) for _, r in pairs.iterrows()],
        "Δ F1 [CI]": [ci(r, "delta_f1", True) for _, r in pairs.iterrows()],
        "Δ MCC [CI]": [ci(r, "delta_mcc", True) for _, r in pairs.iterrows()],
        "McNemar p": pairs["mcnemar_p"].map(fmt_p),
        "Holm p": pairs["mcnemar_p_holm"].map(fmt_p),
        "Sig.": [badge(p) for p in pairs["mcnemar_p_holm"]],
    })
    H.append(html_table(pt, num_cols=set(pt.columns) - {"A", "B", "Sig."}))
    H.append('<p class="note">McNemar tests accuracy (right vs. wrong). Two experiments can have similar '
             "accuracy yet differ in F1 or MCC because they make different kinds of errors, so check the "
             "bootstrap CIs on Δ F1 and Δ MCC as well.</p>")

    # ---- factors
    H.append('<h2 id="factors">4. Factor effects</h2>')
    H.append("<p>Each row compares two experiments that differ in <strong>exactly one</strong> factor, so the "
             "difference can be attributed to that factor.</p>")
    if not contrasts.empty:
        H.append(figure("fig3_factor_effects.png",
                        "A CI that does not cross the zero line indicates a reliable effect on that metric."))
        ft = pd.DataFrame({
            "Factor": contrasts["factor"], "Contrast": contrasts["contrast"],
            "Held fixed": contrasts["held_fixed"],
            **{f"Δ {LABELS[m]} [CI]": [ci(r, f"delta_{m}", True) for _, r in contrasts.iterrows()]
               for m in ["accuracy", "precision", "recall", "f1", "mcc"]},
            "McNemar p (Holm)": contrasts["mcnemar_p_holm"].map(fmt_p),
            "Sig.": [badge(p) for p in contrasts["mcnemar_p_holm"]],
        })
        H.append(html_table(ft, num_cols={c for c in ft.columns if c.startswith(("Δ", "McNemar"))}))

    # ---- agreement
    H.append('<h2 id="agreement">5. Agreement between experiments</h2>')
    H.append(figure("fig5_agreement.png", "Left: Cohen's κ between the predictions of each pair of experiments. "
                    "Right: for each row, how many experiments classified it correctly."))
    H.append("<ul>")
    H.append(f"<li>Fleiss' κ across all experiments' predictions: <strong>{agree['fleiss']:.3f}</strong>.</li>")
    H.append(f"<li>All experiments give the same prediction on {agree['unanimous_share']:.1%} of rows.</li>")
    H.append(f"<li>Majority-vote ensemble: accuracy {vm['accuracy']:.3f}, precision {vm['precision']:.3f}, "
             f"recall {vm['recall']:.3f}, F1 {vm['f1']:.3f}, MCC {vm['mcc']:.3f}.</li>")
    H.append(f"<li>Oracle upper bound (a row counts as right if any experiment got it right): accuracy "
             f"{agree['oracle_accuracy']:.3f}.</li></ul>")
    H.append("<p>Rows that every configuration gets wrong are shared errors: changing the prompt or model alone "
             "does not fix them, and they are worth reading for ambiguity or label noise (section 7).</p>")

    # ---- breakdowns
    H.append('<h2 id="errors">6. Where do the errors happen?</h2>')
    H.append("<h3>By source document</h3>")
    worst = docs.groupby("document")["accuracy"].mean().idxmin()
    H.append(figure("fig6_per_document.png", f"Accuracy per document and experiment. The hardest document on "
                    f"average is <strong>{esc(worst)}</strong>. Wilson CIs are in <code>per_document.csv</code>."))
    H.append("<h3>By requirement length</h3>")
    H.append(figure("fig7_length.png", "Rows split into five equal-sized groups by word count."))
    lt = 1 - lengths.pivot(index="length_bin", columns="short", values="accuracy").loc[length_order, order]
    H.append('<p class="note">Error rate per length group:</p>'
             + html_table(lt.reset_index().rename(columns={"length_bin": "Words"})))
    H.append("<h3>Modal verbs</h3>")
    H.append("<p>Requirements are conventionally written with <em>shall / must / should / will</em>. A model "
             "that relies on that surface cue does well on <code>Req</code> rows that contain a modal and on "
             "<code>Not_Req</code> rows that do not, and badly on the two subsets that go against the cue "
             "(bottom two rows of the chart).</p>")
    H.append(figure("fig8_modal_verbs.png", "Accuracy per subset with 95% Wilson intervals."))
    mt = modal.pivot(index="subset", columns="short", values="accuracy")
    mt = mt.loc[[s for s in modal_order if s in mt.index], order]
    mt.insert(0, "Rows", modal.drop_duplicates("subset").set_index("subset")["n"].loc[mt.index].astype(int))
    H.append('<p class="note">Accuracy per subset:</p>'
             + html_table(mt.reset_index().rename(columns={"subset": "Subset"})))

    # ---- hard items
    H.append('<h2 id="hard">7. Rows every experiment got wrong</h2>')
    H.append(f"<p>{len(hard)} rows, also saved as <code>hard_items.csv</code>. "
             f"{int((hard['label'] == 'Req').sum())} are labelled <code>Req</code> (missed by every experiment) "
             f"and {int((hard['label'] != 'Req').sum())} are labelled <code>Not_Req</code> (flagged by every "
             "experiment).</p>")
    show = hard[["row", "Name of Doc", "label", "Requirement"]].rename(
        columns={"row": "Row", "Name of Doc": "Document", "label": "True label"})
    H.append(html_table(show.head(15), num_cols={"Row"}))
    if len(show) > 15:
        H.append(f"<details><summary>Show all {len(show)} rows</summary>"
                 + html_table(show, num_cols={"Row"}) + "</details>")

    # ---- method
    H.append('<h2 id="method">Method notes</h2><ul>')
    for item in [
        "<strong>Positive class</strong> is <code>Req</code>. Specificity is recall on <code>Not_Req</code>.",
        "<strong>MCC</strong> (Matthews correlation) and <strong>Cohen's κ</strong> range from −1 to 1, with 0 "
        "at chance level. Both account for class imbalance, unlike accuracy and F1.",
        "<strong>Paired bootstrap</strong>: rows are resampled with replacement, and the same resample is "
        "applied to every experiment, so CIs on differences account for the pairing.",
        "<strong>Exact McNemar</strong>: two-sided binomial test on the discordant rows (one experiment right, "
        "the other wrong).",
        "<strong>Cochran's Q</strong>: extension of McNemar to more than two related samples.",
        "<strong>Holm</strong>: step-down multiple-comparison correction, less conservative than Bonferroni.",
        "<strong>Wilson interval</strong>: used for per-subset accuracies, where subsets can be small.",
        "<strong>Keyword baseline</strong>: predicts <code>Req</code> if and only if the text contains "
        "shall / must / should / will.",
    ]:
        H.append(f"<li>{item}</li>")
    H.append("</ul>")
    H.append('<p class="note">Tables and per-row predictions are saved as CSV files next to this report.</p>')

    nav = "".join(f'<a href="#{sid}">{esc(title)}</a>' for sid, title in sections)
    page = ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            f"<title>Final test: statistical report</title><style>{CSS}</style></head><body>"
            f'<div class="layout"><nav><div class="title">Contents</div>{nav}</nav>'
            f'<main>{"".join(H)}</main></div></body></html>')
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)


# ---------------------------------------------------------------- main

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)
    test, y, experiments = load()
    short_labels(experiments)
    print(f"Loaded {len(experiments)} experiments x {len(y)} rows")

    text = test["Requirement"].astype(str)
    has_modal = text.str.contains(MODAL_RE).to_numpy()
    baselines = {"always Req": np.ones_like(y), "modal-verb keyword rule": has_modal}

    boot, _ = bootstrap(y, experiments, rng)
    table = metric_table(y, experiments, boot, baselines)
    q = cochran_q(np.stack([e["pred"] == y for e in experiments]))
    pairs = pairwise_tests(y, experiments, boot)
    contrasts = factor_contrasts(y, experiments, boot)
    agree = agreement(y, experiments)

    docs = by_group(y, experiments, test["Name of Doc"], "document")
    words = text.str.split().str.len()
    length_bin = pd.qcut(words, 5, duplicates="drop")
    length_order = [f"{int(iv.left) + 1}–{int(iv.right)}" for iv in length_bin.cat.categories]
    length_bin = length_bin.cat.rename_categories(length_order).astype(str)
    lengths = by_group(y, experiments, length_bin, "length_bin")

    subset = pd.Series(np.where(has_modal, "has modal", "no modal"), index=test.index) + " · " + \
        pd.Series(np.where(y, "Req", "Not_Req"), index=test.index)
    modal_order = ["has modal · Req", "no modal · Not_Req", "no modal · Req", "has modal · Not_Req"]
    modal = by_group(y, experiments, subset, "subset")

    hard = test.loc[agree["n_correct"] == 0, ["Requirement", "Name of Doc", "Req/Not Req"]] \
        .rename(columns={"Req/Not Req": "label"}).reset_index(names="row")

    # ---- CSVs
    table.to_csv(os.path.join(OUT_DIR, "metrics_ci.csv"), index=False)
    pairs.to_csv(os.path.join(OUT_DIR, "pairwise_tests.csv"), index=False)
    contrasts.to_csv(os.path.join(OUT_DIR, "factor_effects.csv"), index=False)
    docs.to_csv(os.path.join(OUT_DIR, "per_document.csv"), index=False)
    lengths.to_csv(os.path.join(OUT_DIR, "per_length.csv"), index=False)
    modal.to_csv(os.path.join(OUT_DIR, "modal_verbs.csv"), index=False)
    hard.to_csv(os.path.join(OUT_DIR, "hard_items.csv"), index=False)
    per_item = test[["Requirement", "Name of Doc", "Req/Not Req"]].copy()
    for e in experiments:
        per_item[e["label"]] = e["pred"]
    per_item["n_correct"] = agree["n_correct"]
    per_item.to_csv(os.path.join(OUT_DIR, "per_item_predictions.csv"), index_label="row")
    pd.DataFrame(agree["kappa"], index=[e["label"] for e in experiments],
                 columns=[e["label"] for e in experiments]).to_csv(os.path.join(OUT_DIR, "agreement_kappa.csv"))

    # ---- figures
    fig_metrics_ci(table, experiments, os.path.join(OUT_DIR, "fig1_metrics_ci.png"))
    fig_pairwise(pairs, experiments, os.path.join(OUT_DIR, "fig2_pairwise_f1.png"))
    if not contrasts.empty:
        fig_factor_effects(contrasts, os.path.join(OUT_DIR, "fig3_factor_effects.png"))
    fig_precision_recall(table, experiments, os.path.join(OUT_DIR, "fig4_precision_recall.png"))
    fig_agreement(agree, experiments, os.path.join(OUT_DIR, "fig5_agreement.png"))
    doc_order = list(test["Name of Doc"].value_counts().index)
    doc_info = docs.drop_duplicates("document").set_index("document")
    doc_labels = [f"{d}  (n={doc_info.loc[d, 'n']}, {doc_info.loc[d, 'req_share']:.0%} Req)" for d in doc_order]
    fig_group_heatmap(docs, experiments, "document", doc_order, doc_labels,
                      os.path.join(OUT_DIR, "fig6_per_document.png"), "Accuracy by source document")
    fig_length(lengths, experiments, length_order, os.path.join(OUT_DIR, "fig7_length.png"))
    fig_modal(modal, experiments, modal_order, os.path.join(OUT_DIR, "fig8_modal_verbs.png"))

    report = os.path.join(OUT_DIR, "report.html")
    write_report(report, test, y, experiments, table, q, pairs, contrasts, agree, docs, lengths,
                 modal, hard, length_order, modal_order)

    # ---- console summary
    print(f"\nCochran's Q = {q[0]:.2f} (df={q[1]}), {p_eq(q[2])}")
    print("\n" + table[["experiment", "accuracy", "f1", "mcc", "f1_lo", "f1_hi"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nPairwise (Holm-corrected McNemar):")
    print(pairs[["A_short", "B_short", "delta_accuracy", "delta_f1", "mcnemar_p_holm"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nReport written to {os.path.abspath(report)}")


if __name__ == "__main__":
    main()
