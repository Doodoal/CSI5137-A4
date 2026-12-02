import random
import re
import threading
import time

import httpx
import litellm
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()


litellm.drop_params = True
litellm.suppress_debug_info = True

MAX_RETRIES = 8             # retries per request before giving up on it
INITIAL_WAIT = 60            # seconds before the first retry
BACKOFF_FACTOR = 2          # each retry waits this many times longer than the last
MAX_WAIT = 120              # cap on a single wait, in seconds
JITTER = 0.5                # up to +50% random extra wait, so threads don't retry in lockstep
REQUESTS_PER_MINUTE = None  # pace requests per model (e.g. 15 for a free tier); None = no limit
REQUEST_TIMEOUT = 120
CONNECT_TIMEOUT = 15        # seconds to open the connection
TIMEOUT_RETRIES = 3         # retries after a timeout (separate from MAX_RETRIES)

OVERLOAD_ERRORS = (
    litellm.RateLimitError,          
    litellm.ServiceUnavailableError, 
    litellm.InternalServerError,     
)

CONNECTION_ERRORS = (
    litellm.Timeout,
    litellm.APIConnectionError,
)
RETRYABLE_ERRORS = OVERLOAD_ERRORS + CONNECTION_ERRORS

FATAL_ERRORS = (
    litellm.BadRequestError,          
    litellm.AuthenticationError,      
    litellm.PermissionDeniedError,    
    litellm.NotFoundError,           
)


class RetriesExhausted(Exception):
    """The model stayed unavailable through every retry. The row can be tried again later."""


# Shared across threads, per model:
#   _cooldown_until: after a 429/503, every thread waits until this time
#   _next_slot:      earliest time the next request may start (REQUESTS_PER_MINUTE pacing)
_cooldown_until = {}
_next_slot = {}
_lock = threading.Lock()


def _wait_for_turn(model):
    """Block until the model is out of cooldown and, if pacing is on, a request slot is free."""
    while True:
        with _lock:
            now = time.monotonic()
            resume_at = _cooldown_until.get(model, 0)
            if resume_at <= now:
                if not REQUESTS_PER_MINUTE:
                    return
                slot = max(now, _next_slot.get(model, 0))
                _next_slot[model] = slot + 60 / REQUESTS_PER_MINUTE
                delay = slot - now
                break
        time.sleep(resume_at - now)  # cooldown may be extended meanwhile, so check again
    if delay > 0:
        time.sleep(delay)


def _start_cooldown(model, seconds):
    """Pause all threads for this model. Returns True if this extended the current pause."""
    with _lock:
        resume_at = time.monotonic() + seconds
        if resume_at > _cooldown_until.get(model, 0):
            _cooldown_until[model] = resume_at
            return True
        return False


def _server_retry_delay(error):
    """Seconds the provider asked us to wait (Retry-After header or Gemini's retryDelay), if any."""
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None) or {}
    try:
        if headers.get("retry-after"):
            return float(headers["retry-after"])
    except (TypeError, ValueError):
        pass
    match = re.search(r'retryDelay"?\s*:\s*"?(\d+(?:\.\d+)?)s', str(error))
    return float(match.group(1)) if match else None


def _prepare_params(params):
    """Translate convenience params into what the provider expects.

    thinking_level="high" -> Gemini's thinkingConfig.thinkingLevel. Use this for Gemma 4,
    which rejects reasoning_effort / thinking budgets with a 400 error.
    """
    params = {k: v for k, v in params.items() if v is not None}
    level = params.pop("thinking_level", None)
    if level is not None:
        extra = dict(params.get("extra_body") or {})
        generation = dict(extra.get("generationConfig") or {})
        generation["thinkingConfig"] = {**generation.get("thinkingConfig", {}), "thinkingLevel": level}
        extra["generationConfig"] = generation
        params["extra_body"] = extra
    return params


def ask_model(model, prompt, temperature=0.5, top_p=0.9, is_cancelled=None, **params):
    """Call the model and return its text answer.

    Extra keywords (reasoning_effort="high", thinking_level="high", max_tokens=..., ...) are passed
    to litellm.completion; None values are not sent, so the provider default applies.

    Raises RetriesExhausted if the model stays overloaded/rate limited through MAX_RETRIES, or
    times out TIMEOUT_RETRIES + 1 times, and lets FATAL_ERRORS through immediately (they mean
    the request itself is wrong).

    is_cancelled: optional callable; when it returns True the call stops retrying and raises
    RetriesExhausted (used by Experiment to free the worker of an abandoned row).
    """
    call_params = _prepare_params({"temperature": temperature, "top_p": top_p, **params})
    # connect / write / pool limits stay short; read = how long to wait for the reply.
    timeout = httpx.Timeout(REQUEST_TIMEOUT, connect=CONNECT_TIMEOUT)

    wait = INITIAL_WAIT
    overloads = timeouts = 0
    while True:
        _wait_for_turn(model)
        if is_cancelled and is_cancelled():
            raise RetriesExhausted("abandoned by the experiment")
        try:
            response = litellm.completion(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                timeout=timeout,
                num_retries=0,  # retries are handled here, with the shared cooldown
                **call_params,
            )
            return response.choices[0].message.content
        except CONNECTION_ERRORS as e:
            # A stalled/dropped connection: only this request is affected, so retry it
            # after a short pause without slowing down the other threads.
            timeouts += 1
            if timeouts > TIMEOUT_RETRIES:
                raise RetriesExhausted(f"{type(e).__name__}: no reply after {timeouts} attempts") from e
            tqdm.write(f"{type(e).__name__} ({model}): no reply within {REQUEST_TIMEOUT}s, "
                       f"retrying (timeout {timeouts}/{TIMEOUT_RETRIES})")
            time.sleep(random.uniform(1, 3))
        except OVERLOAD_ERRORS as e:
            overloads += 1
            if overloads > MAX_RETRIES:
                raise RetriesExhausted(f"{type(e).__name__} after {MAX_RETRIES} retries") from e
            delay = _server_retry_delay(e) or wait
            delay += random.uniform(0, delay * JITTER)
            if _start_cooldown(model, delay):  # only the thread that extends the pause reports it
                tqdm.write(f"{type(e).__name__} ({model}): pausing {delay:.1f}s "
                           f"(retry {overloads}/{MAX_RETRIES})")
            wait = min(wait * BACKOFF_FACTOR, MAX_WAIT)
