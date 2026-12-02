import json
import os
import re
import time
import threading
from concurrent.futures import FIRST_COMPLETED, Future, wait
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
from model import FATAL_ERRORS, RetriesExhausted, ask_model
from utils import load_dataset, load_prompt

RESULTS_DIR = "../results"
DEFAULT_TEMPERATURE = 0
DEFAULT_TOP_P = 1
DEFAULT_WORKERS = 200  # concurrent API requests; lower it if you keep hitting rate limits
RETRY_PASSES = 2       # extra passes over rows the model was too busy to answer
RETRY_PASS_WAIT = 60   # seconds to wait before each retry pass
ROW_DEADLINE = 600     # a row still unanswered after this many seconds is abandoned and retried later
HEARTBEAT_INTERVAL = 5  # seconds between progress-bar refreshes while waiting for replies
# Wait times per request (timeouts, retries, backoff, requests per minute) are set in model.py.


# Short tags for experiment folder names; unknown params use their full name.
PARAM_TAGS = {"reasoning_effort": "re", "thinking_level": "tl", "max_tokens": "mt", "thinking": "th"}


class ExperimentAborted(Exception):
    """The request itself is invalid (e.g. a parameter the model rejects), so every row would fail."""


def _timestamp():
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def _short_error(error):
    """First useful line of a provider error (litellm errors embed long JSON bodies)."""
    text = str(error)
    match = re.search(r'"message"\s*:\s*"([^"]+)"', text)
    return match.group(1) if match else text.splitlines()[0][:200]


def _params_tag(params):
    """{"reasoning_effort": "high"} -> "_re-high" (for folder names)."""
    parts = []
    for key, value in sorted(params.items()):
        if isinstance(value, dict):  # e.g. thinking={"type": "enabled", "budget_tokens": 1024}
            value = "-".join(str(v) for v in value.values())
        parts.append(f"{PARAM_TAGS.get(key, key)}-{value}")
    return "".join(f"_{p}" for p in parts)


class Experiment:
    def __init__(self, model: str, prompt_file: str, df: pd.DataFrame, name: str = None,
                 temperature: float = DEFAULT_TEMPERATURE, top_p: float = DEFAULT_TOP_P,
                 params: dict = None, results_dir: str = None):
        """params: extra arguments for the model call, e.g. {"reasoning_effort": "high"}.
        A value of None means "don't send it" (use the provider default)."""
        self.params = {k: v for k, v in (params or {}).items() if v is not None}
        prompt_name = os.path.splitext(os.path.basename(prompt_file))[0]
        model_name = model.split("/")[-1]
        self.name = name or (f"{prompt_name}_{model_name}_t{temperature}_p{top_p}"
                             f"{_params_tag(self.params)}")
        self.model = model
        self.prompt_file = prompt_file
        self.df = df
        self.temperature = temperature
        self.top_p = top_p
        self.results = []
        self.skipped = []      # model answered, but the answer had no <TRUE>/<FALSE>
        self.unavailable = []  # model never answered (overloaded / rate limited)

        results_dir = results_dir or os.path.join(RESULTS_DIR, _timestamp())
        self.output_dir = os.path.join(results_dir, self.name)
        os.makedirs(self.output_dir, exist_ok=True)

    def _evaluate_row(self, row):
        """Runs in a worker thread: prompt the model and grade its answer."""
        index = row.name
        self._started[index] = time.monotonic()
        prompt = load_prompt(self.prompt_file, row)
        response = ask_model(self.model, prompt, temperature=self.temperature, top_p=self.top_p,
                             is_cancelled=lambda: index in self._abandoned, **self.params)
        return assert_response(response, row)

    def run(self, n: int = None, verbose: bool = False, max_workers: int = DEFAULT_WORKERS):
        """Run the model on n random rows (or every row if n is None), max_workers requests at a time.

        Rows the model was too busy to answer are retried in up to RETRY_PASSES extra passes.
        A request error that retrying can't fix (bad parameter, bad key) raises ExperimentAborted.
        """
        rows = self.df.sample(n=n) if n else self.df
        order = {index: pos for pos, index in enumerate(rows.index)}
        self._passed = 0

        pending = rows
        for attempt in range(RETRY_PASSES + 1):
            if attempt:
                tqdm.write(f"{len(pending)} row(s) got no answer because the model was busy; "
                           f"retry pass {attempt}/{RETRY_PASSES} in {RETRY_PASS_WAIT}s...")
                time.sleep(RETRY_PASS_WAIT)
            unavailable = self._run_pass(pending, max_workers, verbose,
                                         desc=self.name if not attempt else f"{self.name} (retry {attempt})")
            if not unavailable:
                break
            pending = rows.loc[unavailable]
        else:
            tqdm.write(f"{len(unavailable)} row(s) still unanswered after {RETRY_PASSES} retry passes.")
            self.unavailable.extend(unavailable)

        # Requests finish out of order; restore the sampled row order.
        self.results.sort(key=lambda r: order[r["index"]])
        self.skipped.sort(key=order.get)
        self.unavailable.sort(key=order.get)
        return self.results

    def _run_pass(self, rows, max_workers, verbose, desc):
        """Evaluate rows concurrently. Returns the indices the model didn't answer in time."""
        partial_csv = os.path.join(self.output_dir, "results_partial.csv")
        unavailable = []
        self._started = {}       # row index -> when its worker began (set by the worker thread)
        self._abandoned = set()  # rows past ROW_DEADLINE; their workers stop retrying

        # Each row runs in its own daemon thread, at most max_workers at a time.
        queue = list(rows.iterrows())
        active = {}  # future -> row index
        progress = tqdm(total=len(rows), desc=desc, unit="req")
        try:
            while queue or active:
                while queue and len(active) < max_workers:
                    index, row = queue.pop(0)
                    active[self._start_row(row)] = index

                # Wake up at least every HEARTBEAT_INTERVAL s, so stalls are visible and handled.
                done, _ = wait(active, timeout=HEARTBEAT_INTERVAL, return_when=FIRST_COMPLETED)
                for future in done:
                    index = active.pop(future)
                    self._record(future, index, unavailable, partial_csv, verbose)
                    progress.update(1)

                # Abandon rows stuck longer than ROW_DEADLINE so a stalled request can't block
                # the run. They are retried in the next pass.
                now = time.monotonic()
                for future, index in list(active.items()):
                    started = self._started.get(index, now)
                    if now - started > ROW_DEADLINE:
                        del active[future]
                        self._abandoned.add(index)
                        unavailable.append(index)
                        progress.update(1)
                        tqdm.write(f"Row {index}: no reply after {now - started:.0f}s, "
                                   f"abandoned; will retry later")

                ages = [now - self._started[i] for i in active.values() if i in self._started]
                progress.set_postfix(acc=f"{self._passed / max(len(self.results), 1):.2f}",
                                     skipped=len(self.skipped), busy=len(unavailable),
                                     waiting=len(ages), oldest=f"{max(ages):.0f}s" if ages else "-")
        finally:
            progress.close()
            # On abort/Ctrl+C: tell any still-running requests to stop retrying.
            self._abandoned.update(active.values())
        return unavailable

    def _start_row(self, row):
        """Evaluate one row in a daemon thread; returns a Future for its result."""
        future = Future()

        def work():
            try:
                future.set_result(self._evaluate_row(row))
            except BaseException as e:  # hand every error to the main thread
                future.set_exception(e)

        threading.Thread(target=work, daemon=True, name=f"row-{row.name}").start()
        return future

    def _record(self, future, index, unavailable, partial_csv, verbose):
        """Store one finished row's outcome."""
        try:
            result = future.result()
        except RetriesExhausted as e:
            unavailable.append(index)
            tqdm.write(f"Row {index}: no answer ({e}); will retry later")
            return
        except FATAL_ERRORS as e:
            raise ExperimentAborted(f"{type(e).__name__}: {_short_error(e)}") from e
        except Exception as e:  # anything unexpected: skip this row, keep the run going
            tqdm.write(f"Row {index}: {type(e).__name__}: {_short_error(e)}")
            result = None

        if result is None:
            self.skipped.append(index)
            tqdm.write(f"Row {index}: skipped (answer could not be parsed)")
        else:
            self.results.append(result)
            add_result_to_csv_file(result, partial_csv)  # survives a crash mid-run
            self._passed += result["passed"]
            if verbose:
                tqdm.write(f"Row {index}: passed={result['passed']}")

    def save(self):
        pd.DataFrame(self.results).to_csv(os.path.join(self.output_dir, "results.csv"), index=False)

        metrics = compute_metrics(self.results)
        metrics["skipped"] = len(self.skipped)
        metrics["unavailable"] = len(self.unavailable)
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
                    f"Params: {json.dumps(self.params)}\n"
                    f"Evaluated: {len(self.results)}\n"
                    f"Skipped rows (unparsable answer): {self.skipped}\n"
                    f"Unavailable rows (model busy): {self.unavailable}\n")

        partial_csv = os.path.join(self.output_dir, "results_partial.csv")
        if os.path.exists(partial_csv):
            os.remove(partial_csv)

        print_metrics(metrics)
        print(f"Skipped (unparsable): {len(self.skipped)}, unavailable (model busy): {len(self.unavailable)}")
        print(f"Results saved to {self.output_dir}")
        return metrics


# Keys an experiment spec may use; any other key is passed to the model as a parameter.
SPEC_KEYS = {"prompt", "prompt_file", "model", "temperature", "top_p", "name", "params"}


class ExperimentSuite:
    """Run a hand-picked list of experiments, all on the same sampled rows.

    Each experiment is a dict:
        {"prompt": "../prompts/naive-zero-shot.txt",   # required ("prompt_file" also works)
         "model": "gemini/gemini-4-neon",              # required
         "temperature": 0.5, "top_p": 1,               # optional, defaults as in Experiment
         "name": "my-label",                           # optional folder/summary name
         "reasoning_effort": "high",                   # any other key = model parameter
         "params": {"max_tokens": 2048}}               # ...or put them in "params"

    defaults: values applied to every experiment unless it sets them itself,
              e.g. {"model": "gemini/gemini-4-neon", "temperature": None}.
    """

    def __init__(self, dataset_file: str, experiments: list, n: int = None,
                 defaults: dict = None, max_workers: int = DEFAULT_WORKERS):
        self.dataset_file = dataset_file
        self.specs = [self._normalize({**(defaults or {}), **spec}) for spec in experiments]
        self.max_workers = max_workers
        # Every param any experiment sets: one summary column + sweep plot each.
        self.param_names = list(dict.fromkeys(k for spec in self.specs for k in spec["params"]))

        df = load_dataset(dataset_file)
        self.df = df.sample(n=n) if n else df  # sampled once: every experiment sees the same rows

        self.output_dir = os.path.join(RESULTS_DIR, _timestamp())
        self.summary = []
        self.failed = []

    @staticmethod
    def _normalize(spec):
        spec = dict(spec)
        prompt = spec.pop("prompt", None) or spec.pop("prompt_file", None)
        if not prompt or "model" not in spec:
            raise ValueError(f"Experiment spec needs a 'prompt' and a 'model': {spec}")
        params = {**spec.pop("params", {}), **{k: spec.pop(k) for k in list(spec) if k not in SPEC_KEYS}}
        return {
            "prompt": prompt,
            "model": spec["model"],
            "temperature": spec.get("temperature", DEFAULT_TEMPERATURE),
            "top_p": spec.get("top_p", DEFAULT_TOP_P),
            "name": spec.get("name"),
            "params": params,
        }

    def run(self):
        for i, spec in enumerate(self.specs, start=1):
            print(f"\n=== Experiment {i}/{len(self.specs)} ===")
            experiment = Experiment(spec["model"], spec["prompt"], self.df, name=spec["name"],
                                    temperature=spec["temperature"], top_p=spec["top_p"],
                                    params=spec["params"], results_dir=self.output_dir)
            try:
                experiment.run(max_workers=self.max_workers)
            except ExperimentAborted as e:
                print(f"ABORTED {experiment.name}: {e}\nMoving on to the next experiment.")
                self.failed.append({"name": experiment.name, "error": str(e)})
                if not os.listdir(experiment.output_dir):
                    os.rmdir(experiment.output_dir)
                continue
            if not experiment.results:
                print(f"No results for {experiment.name}; left out of the summary.")
                self.failed.append({"name": experiment.name, "error": "no rows evaluated"})
                continue
            metrics = experiment.save()
            self.summary.append({
                "name": experiment.name,
                "prompt": spec["prompt"],
                "model": spec["model"],
                "temperature": spec["temperature"],
                "top_p": spec["top_p"],
                # one column per param used anywhere in the suite ("default" = not sent),
                # plus this experiment's params as JSON
                **{k: ("default" if spec["params"].get(k) is None else spec["params"][k])
                   for k in self.param_names},
                "params": json.dumps(experiment.params, sort_keys=True),
                **metrics,
            })
            self.save_summary()

        if self.failed:
            print(f"\n{len(self.failed)} experiment(s) failed (see failed.csv):")
            for f in self.failed:
                print(f"  {f['name']}: {f['error']}")
        return self.summary

    def save_summary(self):
        """Write summary.csv and the comparison plots (rerun after each experiment)."""
        os.makedirs(self.output_dir, exist_ok=True)
        if self.failed:
            pd.DataFrame(self.failed).to_csv(os.path.join(self.output_dir, "failed.csv"), index=False)
        if not self.summary:
            return None
        summary_df = pd.DataFrame(self.summary)
        path = os.path.join(self.output_dir, "summary.csv")
        summary_df.to_csv(path, index=False)
        plot_comparison(summary_df, self.output_dir,
                        sweep_params=["temperature", "top_p", *self.param_names])
        return path


class ExperimentGrid(ExperimentSuite):
    """Run an Experiment for every combination of prompt, model, temperature, top_p and
    every value list in param_grid. (For a hand-picked list instead, use ExperimentSuite.)

    reasoning_efforts: shortcut for param_grid["reasoning_effort"], e.g. [None, "low", "high"]
                       (None = provider default, "disable" = reasoning off where supported).
                       Gemma 4 rejects this; use param_grid={"thinking_level": [None, "high"]}.
    param_grid:        any other model parameter to vary, e.g. {"max_tokens": [256, 1024]}.
    model_params:      fixed extra parameters per model, e.g.
                       {"gemini/gemma-4-26b-a4b-it": {"reasoning_effort": "high"}}.
                       Grid values override these when both set the same parameter.
    """

    def __init__(self, dataset_file: str, prompt_files: list, models: list,
                 temperatures: list = None, top_ps: list = None,
                 reasoning_efforts: list = None, param_grid: dict = None,
                 model_params: dict = None, n: int = None,
                 max_workers: int = DEFAULT_WORKERS):
        param_grid = dict(param_grid or {})
        if reasoning_efforts:
            param_grid["reasoning_effort"] = reasoning_efforts
        model_params = model_params or {}

        experiments = []
        for prompt, model, temperature, top_p, *values in product(
                prompt_files, models, temperatures or [DEFAULT_TEMPERATURE],
                top_ps or [DEFAULT_TOP_P], *param_grid.values()):
            experiments.append({
                "prompt": prompt, "model": model, "temperature": temperature, "top_p": top_p,
                "params": {**model_params.get(model, {}), **dict(zip(param_grid, values))},
            })
        super().__init__(dataset_file, experiments, n=n, max_workers=max_workers)
