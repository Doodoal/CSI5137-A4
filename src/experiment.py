import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from itertools import product

import pandas as pd
from tqdm import tqdm

from evaluation import (
    add_result_to_csv_file,
    assert_response,
    compute_metrics,
    plot_comparison,
    plot_confusion_matrix,
    plot_metrics,
    print_metrics,
)
from model import ask_model
from utils import load_dataset, load_prompt

RESULTS_DIR = "../results"
DEFAULT_TEMPERATURE = 0
DEFAULT_TOP_P = 0.9
DEFAULT_WORKERS = 4  # concurrent API requests; lower it if you keep hitting rate limits


def _timestamp():
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


class Experiment:
    def __init__(self, model: str, prompt_file: str, df: pd.DataFrame, name: str = None,
                 temperature: float = DEFAULT_TEMPERATURE, top_p: float = DEFAULT_TOP_P,
                 results_dir: str = None):
        prompt_name = os.path.splitext(os.path.basename(prompt_file))[0]
        model_name = model.split("/")[-1]
        self.name = name or f"{prompt_name}_{model_name}_t{temperature}_p{top_p}"
        self.model = model
        self.prompt_file = prompt_file
        self.df = df
        self.temperature = temperature
        self.top_p = top_p
        self.results = []
        self.skipped = []

        results_dir = results_dir or os.path.join(RESULTS_DIR, _timestamp())
        self.output_dir = os.path.join(results_dir, self.name)
        os.makedirs(self.output_dir, exist_ok=True)

    def _evaluate_row(self, row):
        """Runs in a worker thread: prompt the model and grade its answer."""
        prompt = load_prompt(self.prompt_file, row)
        response = ask_model(self.model, prompt, temperature=self.temperature, top_p=self.top_p)
        return assert_response(response, row)

    def run(self, n: int = None, verbose: bool = False, max_workers: int = DEFAULT_WORKERS):
        """Run the model on n random rows (or every row if n is None), max_workers requests at a time."""
        rows = self.df.sample(n=n) if n else self.df
        partial_csv = os.path.join(self.output_dir, "results_partial.csv")
        order = {index: pos for pos, index in enumerate(rows.index)}
        passed = 0

        # Only API calls run in threads; results are recorded here in the main
        # thread, so the lists, CSV and progress bar need no locking.
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(self._evaluate_row, row): index for index, row in rows.iterrows()}
            progress = tqdm(as_completed(futures), total=len(futures), desc=self.name, unit="req")
            for future in progress:
                index = futures[future]
                try:
                    result = future.result()
                except Exception as e:  # unexpected API error: skip the row, keep the run going
                    tqdm.write(f"Row {index}: {type(e).__name__}: {e}")
                    result = None

                if result is None:
                    self.skipped.append(index)
                    tqdm.write(f"Row {index}: skipped (no valid response)")
                else:
                    self.results.append(result)
                    add_result_to_csv_file(result, partial_csv)  # survives a crash mid-run
                    passed += result["passed"]
                    if verbose:
                        tqdm.write(f"Row {index}: passed={result['passed']}")

                progress.set_postfix(acc=f"{passed / max(len(self.results), 1):.2f}",
                                     skipped=len(self.skipped))

        # Requests finish out of order; restore the sampled row order.
        self.results.sort(key=lambda r: order[r["index"]])
        self.skipped.sort(key=order.get)
        return self.results

    def save(self):
        pd.DataFrame(self.results).to_csv(os.path.join(self.output_dir, "results.csv"), index=False)

        metrics = compute_metrics(self.results)
        metrics["skipped"] = len(self.skipped)
        pd.DataFrame([metrics]).to_csv(os.path.join(self.output_dir, "metrics.csv"), index=False)

        plot_confusion_matrix(metrics, os.path.join(self.output_dir, "confusion_matrix.png"),
                              title=f"Confusion Matrix - {self.name}")
        plot_metrics(metrics, os.path.join(self.output_dir, "metrics.png"),
                     title=f"Metrics - {self.name}")

        with open(os.path.join(self.output_dir, "info.txt"), "w") as f:
            f.write(f"Name: {self.name}\n"
                    f"Prompt: {self.prompt_file}\n"
                    f"Model: {self.model}\n"
                    f"Temperature: {self.temperature}\n"
                    f"Top-p: {self.top_p}\n"
                    f"Evaluated: {len(self.results)}\n"
                    f"Skipped rows: {self.skipped}\n")

        partial_csv = os.path.join(self.output_dir, "results_partial.csv")
        if os.path.exists(partial_csv):
            os.remove(partial_csv)

        print_metrics(metrics)
        print(f"Skipped: {len(self.skipped)}")
        print(f"Results saved to {self.output_dir}")
        return metrics


class ExperimentGrid:
    """Run an Experiment for every combination of prompt, model, temperature and top_p."""

    def __init__(self, dataset_file: str, prompt_files: list, models: list,
                 temperatures: list = None, top_ps: list = None, n: int = None,
                 max_workers: int = DEFAULT_WORKERS):
        self.dataset_file = dataset_file
        self.prompt_files = prompt_files
        self.models = models
        self.temperatures = temperatures or [DEFAULT_TEMPERATURE]
        self.top_ps = top_ps or [DEFAULT_TOP_P]
        self.max_workers = max_workers

        df = load_dataset(dataset_file)
        self.df = df.sample(n=n) if n else df

        self.output_dir = os.path.join(RESULTS_DIR, _timestamp())
        self.summary = []

    def run(self):
        combos = list(product(self.prompt_files, self.models, self.temperatures, self.top_ps))
        for i, (prompt_file, model, temperature, top_p) in enumerate(combos, start=1):
            print(f"\n=== Experiment {i}/{len(combos)} ===")
            experiment = Experiment(model, prompt_file, self.df, temperature=temperature,
                                    top_p=top_p, results_dir=self.output_dir)
            experiment.run(max_workers=self.max_workers)
            metrics = experiment.save()
            self.summary.append({
                "name": experiment.name,
                "prompt": prompt_file,
                "model": model,
                "temperature": temperature,
                "top_p": top_p,
                **metrics,
            })
            self.save_summary()

        return self.summary

    def save_summary(self):
        """Write summary.csv and the comparison plots (rerun after each experiment)."""
        summary_df = pd.DataFrame(self.summary)
        path = os.path.join(self.output_dir, "summary.csv")
        summary_df.to_csv(path, index=False)
        plot_comparison(summary_df, self.output_dir)
        return path
