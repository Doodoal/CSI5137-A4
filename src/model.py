import random
import threading
import time

import litellm
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

litellm.drop_params = True

RETRYABLE_ERRORS = (litellm.RateLimitError, litellm.ServiceUnavailableError)

# Shared across threads: when one request is rate limited, every thread calling
# the same model waits until the cooldown ends, instead of all retrying at once.
_cooldown_until = {}
_cooldown_lock = threading.Lock()


def _wait_for_cooldown(model):
    with _cooldown_lock:
        resume_at = _cooldown_until.get(model, 0)
    delay = resume_at - time.monotonic()
    if delay > 0:
        time.sleep(delay)


def _start_cooldown(model, seconds):
    with _cooldown_lock:
        resume_at = time.monotonic() + seconds
        # Never shorten a cooldown another thread already set.
        _cooldown_until[model] = max(_cooldown_until.get(model, 0), resume_at)


def ask_model(model, prompt, temperature=0.5, top_p=0.9,
              max_retries=5, initial_wait=2, max_wait=60):
    wait = initial_wait
    for attempt in range(max_retries + 1):
        _wait_for_cooldown(model)
        try:
            response = litellm.completion(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                top_p=top_p,
            )
            return response.choices[0].message.content
        except RETRYABLE_ERRORS as e:
            if attempt == max_retries:
                tqdm.write(f"Max retries reached. Failed to get response from model {model}.")
                return None
            delay = wait + random.uniform(0, wait / 2)  # jitter so threads don't retry in lockstep
            tqdm.write(f"{type(e).__name__} ({model}). Retry {attempt + 1}/{max_retries} in {delay:.1f}s...")
            _start_cooldown(model, delay)
            wait = min(wait * 2, max_wait)
