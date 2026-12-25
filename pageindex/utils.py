import contextvars
import logging
import os
import textwrap
from datetime import datetime
import time
import json
import PyPDF2
import copy
import asyncio
import heapq
import sys
import threading
from contextlib import asynccontextmanager, contextmanager
from io import BytesIO
from dotenv import find_dotenv, load_dotenv
load_dotenv(find_dotenv(usecwd=True))
# litellm's import fetches its model map over the network unless told not to.
# A spawned worker inherits the value set below; the marker says it is ours.
_MAP_SET_BY_USER = os.environ.get("LITELLM_LOCAL_MODEL_COST_MAP") not in (
    None, os.environ.get("_PAGEINDEX_LOCAL_MODEL_MAP"))
if not _MAP_SET_BY_USER:
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = os.environ["_PAGEINDEX_LOCAL_MODEL_MAP"] = "True"
import logging
import yaml
from pathlib import Path
from types import SimpleNamespace as config
import re

# litellm is imported inside the functions that use it; eager import is slow
# and fetches a remote model-cost map.


# The indexing lane's connection overrides, scoped by LocalAPI around each
# indexing operation — a contextvar, so the value reaches this module's
# helpers and their asyncio tasks without threading it through every call.
_llm_backend: contextvars.ContextVar = contextvars.ContextVar(
    "pageindex_llm_backend", default=None)

# Same scope: per model the operation calls, the kwargs chosen_effort
# carries the backend's reasoning_effort to that model with.
_llm_effort: contextvars.ContextVar = contextvars.ContextVar(
    "pageindex_llm_effort", default=None)

# Same scope: the dict the token usage of every indexing model call is
# summed into, which LocalAPI returns from submit_document.
_llm_usage: contextvars.ContextVar = contextvars.ContextVar(
    "pageindex_llm_usage", default=None)

# Set by llm_priority: where a gate narrower than the indexing lanes queues
# their model calls (the claude-code/ route's cap), the highest goes first.
_llm_priority: contextvars.ContextVar = contextvars.ContextVar(
    "pageindex_llm_priority", default=0)


@contextmanager
def llm_priority(prio):
    token = _llm_priority.set(prio)
    try:
        yield
    finally:
        _llm_priority.reset(token)


def _add_usage(response) -> None:
    usage, counted = _llm_usage.get(), getattr(response, "usage", None)
    if usage is None or counted is None:
        return
    prompt = getattr(counted, "prompt_tokens", 0) or 0
    completion = getattr(counted, "completion_tokens", 0) or 0
    details = getattr(counted, "prompt_tokens_details", None)
    cached = getattr(details, "cached_tokens", 0)
    cache_write = getattr(details, "cache_write_tokens", 0)
    reasoning = getattr(getattr(counted, "completion_tokens_details", None),
                        "reasoning_tokens", 0)
    usage["prompt_tokens"] += prompt
    usage["completion_tokens"] += completion
    usage["total_tokens"] += prompt + completion
    usage["prompt_tokens_details"]["cached_tokens"] += cached or 0
    usage["prompt_tokens_details"]["cache_write_tokens"] += cache_write or 0
    usage["completion_tokens_details"]["reasoning_tokens"] += reasoning or 0


def _add_usage_counts(counts, usage=None) -> None:
    """Add a chat-shape usage dict (a claude-code/ run's) to the tally."""
    usage = _llm_usage.get() if usage is None else usage
    if usage is None:
        return
    for key, value in counts.items():
        if isinstance(value, dict):
            _add_usage_counts(value, usage.setdefault(key, {}))
        else:
            usage[key] = usage.get(key, 0) + (value or 0)


def _mute_litellm_bridge_usage_warning() -> None:
    """litellm's chat→Responses bridge (e.g. OpenAI gpt-5.4+ with function
    tools) logs a chat-shaped usage dict inside a ResponseAPIUsage field
    (litellm_logging._get_assembled_streaming_response, 1.97 through at
    least 1.105), and pydantic reports it on every streamed turn. Hide
    exactly that message; every other warning still surfaces."""
    import warnings
    warnings.filterwarnings(
        "ignore",
        message=r"Pydantic serializer warnings:\s+"
                r"(PydanticSerializationUnexpectedValue\()?Expected `ResponseAPIUsage`")


def _quiet_litellm() -> None:
    """Mute litellm's stdout "Provider List:" banner and default its loggers
    to LITELLM_LOG (ERROR unset); a level set elsewhere stays. Also maps
    Claude's stop at its context window to "length": LiteLLM reads a stop
    reason it doesn't know as "stop", and only warns, so a cut-off answer
    would pass as whole."""
    import litellm
    try:
        from litellm.litellm_core_utils.core_helpers import _FINISH_REASON_MAP
    except ImportError:
        pass  # LiteLLM moved it: the stop reads as "stop", as before
    else:
        _FINISH_REASON_MAP.setdefault("model_context_window_exceeded", "length")
    litellm.suppress_debug_info = True
    level = getattr(logging, os.environ.get("LITELLM_LOG", "ERROR").upper(),
                    logging.ERROR)
    for name in ("LiteLLM", "LiteLLM Router", "LiteLLM Proxy", "litellm"):
        logger = logging.getLogger(name)
        if logger.level == logging.NOTSET:
            logger.setLevel(level)


_PUBLISHED_MAP_URL = os.environ.get(
    "LITELLM_MODEL_COST_MAP_URL",
    "https://raw.githubusercontent.com/BerriAI/litellm/main/"
    "model_prices_and_context_window.json")
_published = None
_published_lock = threading.Lock()
_filled = False
_MAP_RETRY = 300  # seconds a failed download stands before the next may start
_retry_published_at = float("inf")


def _published_map():
    """LiteLLM's published model map as downloaded, a Future of its bytes:
    one download per process, on a daemon thread, that runs on any thread
    wait for together; a failed one, _MAP_RETRY on, gives way to another."""
    global _published, _retry_published_at
    with _published_lock:
        if _published is not None and time.monotonic() < _retry_published_at:
            return _published
        from concurrent.futures import Future
        future = _published = Future()
        _retry_published_at = float("inf")
        # running: a cancelled waiter can't cancel it for the others
        future.set_running_or_notify_cancel()

    def fetch():
        global _retry_published_at
        try:
            import httpx
            response = httpx.get(_PUBLISHED_MAP_URL, timeout=5)
            response.raise_for_status()
            future.set_result(response.content)
        except Exception as exc:
            _retry_published_at = time.monotonic() + _MAP_RETRY
            future.set_exception(exc)
    threading.Thread(target=fetch, daemon=True).start()
    return future


def _forget_published():
    # a forked child lacks the thread a pending download runs on
    global _published
    _published = None


def _drop_litellm_clients():
    # on its parent's pooled connections a forked child reads replies meant
    # for another process; created lazily, so only one LiteLLM already made
    litellm = sys.modules.get("litellm")
    cache = litellm and vars(litellm).get("in_memory_llm_clients_cache")
    if cache is not None:
        cache.flush_cache()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_published)
    os.register_at_fork(after_in_child=_drop_litellm_clients)


async def learn_published_models() -> bool:
    """LiteLLM takes the published map's entries its packaged map lacks;
    True once any are in. Never when the caller set
    LITELLM_LOCAL_MODEL_COST_MAP themselves."""
    global _filled
    if _MAP_SET_BY_USER:
        return False
    import litellm
    try:
        published = json.loads(await asyncio.wrap_future(_published_map()))
        new = {key: entry for key, entry in published.items()
               if key not in litellm.model_cost and isinstance(entry, dict)}
    except Exception:
        return False
    if new:
        litellm.register_model(new)
        _filled = True
    return _filled


_MAP_WAIT = 3  # seconds summaries wait on the download, which goes on past it


def _in_model_map(model):
    """Whether LiteLLM's map holds `model` itself, or the indexing backend's
    base_model LiteLLM reads it as, as LiteLLM's own lookup finds it
    (provider included); its fallback rules answer ids the map lacks with a
    key the map doesn't hold."""
    import litellm
    for name in filter(None, ((_llm_backend.get() or {}).get("base_model"), model)):
        try:
            if litellm.get_model_info(name).get("key") in litellm.model_cost:
                return True
        except Exception:
            pass
    return False


def _openai_format(model):
    """Whether `model`'s API takes OpenAI's own request fields: a provider on
    LiteLLM's list of OpenAI-compatible ones, less a Claude model there,
    which LiteLLM sends in Anthropic's (azure_ai/claude-...), and Azure
    OpenAI, OpenAI's own API under deployment names."""
    import litellm
    provider = model.split("/", 1)[0]
    return provider == "azure" or (provider in litellm.openai_compatible_providers
                                   and not _claude_routed(model))


def _effort_dropped_unmapped(model, effort=None):
    """LiteLLM's packaged map lacks `model` and LiteLLM so drops a
    reasoning_effort sent with it, or the level the caller chose (`effort`,
    else the indexing backend's: "xhigh" on openai/gpt-6.1-terra):
    drop_params drops it unseen, leaving no refusal to learn on. On an
    OpenAI-format API, where the effort is the API's own field and goes as
    is (summary_effort_ladder), only a chosen level LiteLLM drops even
    then ("xhigh" on azure/gpt-6.1-terra)."""
    import litellm
    model = _litellm_model(model)
    if _in_model_map(model):
        return False
    effort = effort or (_llm_backend.get() or {}).get("reasoning_effort")
    if _openai_format(model):
        return bool(effort) and "reasoning_effort" not in _sends(model, {
            "reasoning_effort": effort, "allowed_openai_params": ["reasoning_effort"]})
    provider, name = model.split("/", 1)
    if "reasoning_effort" not in (litellm.get_supported_openai_params(
            model=name, custom_llm_provider=provider) or []):
        return True
    return bool(effort) and _litellm_refuses(model, {"reasoning_effort": effort}) is not None


def start_learning_if_effort_dropped(model, effort=None) -> bool:
    """Starts the published map's download where
    learn_model_if_effort_dropped will want it, so the document is read
    meanwhile; True while it runs. The check runs here: a thread importing
    LiteLLM would leave a child forked meanwhile waiting on its import
    lock."""
    try:
        if not _MAP_SET_BY_USER and _effort_dropped_unmapped(model, effort):
            return not _published_map().done()
    except Exception:
        pass  # learn_model_if_effort_dropped meets it where it can raise
    return False


def learn_model_if_effort_dropped(model, effort=None) -> None:
    """learn_published_models where _effort_dropped_unmapped, waiting
    _MAP_WAIT at most for the download: past it the call goes on as without
    it (a summary's effort dropped, a chosen level checked against the
    packaged map), and a later document in the process learns it."""
    if _MAP_SET_BY_USER or not _effort_dropped_unmapped(model, effort):
        return
    from concurrent.futures import wait
    if wait([_published_map()], timeout=_MAP_WAIT).not_done:
        return
    run_off_loop(asyncio.run, learn_published_models())


_refusals = {}  # (model, base URL) -> what its server refused (HTTP 400 or 422), for the process


def _refused(model, base):
    """What `model` at `base` refused in this process, a set its callers
    read and add to: the request fields chat dropped, the summary efforts
    that gave way, indexing's prompt_cache_options."""
    return _refusals.setdefault((model, base), set())


def _base(sent):
    return sent.get("api_base") or sent.get("base_url")


_CACHE_CHOICES = ("prompt_cache_options", "prompt_cache_key", "prompt_cache_retention")


def _billed_cache_writes(model):
    """True where LiteLLM's own rule says `model` takes prompt_cache_options
    (its map's flag, else its GPT-5.6-on name rule) and the route's own map
    entry, or its bare name's, prices a cache write above input; an id the
    map lacks is taken at the rule's word. openrouter/openai/gpt-6-luna:nitro
    reads as openrouter/openai/gpt-6-luna."""
    import litellm
    try:
        from litellm.integrations.anthropic_cache_control_hook import (
            supports_openai_prompt_cache_breakpoint)
    except ImportError:
        return False  # LiteLLM moved it: indexing keeps the model's caching
    route, _, name = model.rpartition("/")
    name = name.split(":")[0]
    model = f"{route}/{name}" if route else name
    if not supports_openai_prompt_cache_breakpoint(model):
        return False
    entry = next((entry for entry in map(litellm.model_cost.get, (model, name))
                  if isinstance(entry, dict)), None)
    if entry is None:
        return True
    write = entry.get("cache_creation_input_token_cost")
    price = entry.get("input_cost_per_token")
    return bool(write and price and write > price)


def _cache_off(model, sent):
    """prompt_cache_options explicit, no breakpoints: no cache writes for a
    model that bills them above input (OpenAI's GPT-5.6 on write every
    prompt by default), which indexing reads back only where it sends a
    prompt again: a reply cut off or broken, or a document indexed again
    within the cache's lifetime. {} when the call
    makes a cache choice of its own, the server refused the option, or
    _billed_cache_writes says no for the model or the base_model LiteLLM
    prices it as. A saving never waits on downloading the published map,
    though entries chat or flash learned from it count."""
    if any(key in sent or key in (sent.get("extra_body") or {}) for key in _CACHE_CHOICES):
        return {}
    if "prompt_cache_options" in _refused(model, _base(sent)):
        return {}
    return ({"prompt_cache_options": {"mode": "explicit"}}
            if _billed_cache_writes(sent.get("base_model") or model) else {})


def _refuse_cache_off(model, sent):
    refused = _refused(model, _base(sent))
    if "prompt_cache_options" not in refused:
        refused.add("prompt_cache_options")
        logging.warning(f"{model} refused prompt_cache_options: indexing "
                        f"pays for its prompt cache writes")


def _refusal(error):
    """A refusal (400, or 422 from servers that so reject unknown fields) a
    field the request carries may cause: one LiteLLM puts on no cause, or on
    a param. Never one it names another cause for: a prompt too long for the
    model, a content filter, an image it can't fetch."""
    from litellm.exceptions import BadRequestError, UnsupportedParamsError
    return (getattr(error, "status_code", None) in (400, 422)
            and (type(error) is BadRequestError or not isinstance(error, BadRequestError)
                 or isinstance(error, UnsupportedParamsError)))

# Backward compatibility: support CHATGPT_API_KEY as alias for OPENAI_API_KEY
if not os.getenv("OPENAI_API_KEY") and os.getenv("CHATGPT_API_KEY"):
    import warnings
    warnings.warn("CHATGPT_API_KEY is deprecated — set OPENAI_API_KEY "
                  "instead.", FutureWarning)
    os.environ["OPENAI_API_KEY"] = os.getenv("CHATGPT_API_KEY")

def count_tokens(text, model=None):
    if not text:
        return 0
    import litellm
    try:
        return litellm.token_counter(model=model, text=text)
    except Exception:
        return litellm.token_counter(model=None, text=text)


def _strip_prefix(s, prefix):
    if s.startswith(prefix):
        return s[len(prefix):]
    return s


def run_off_loop(func, *args):
    """Run func now, or on a worker thread when this thread already runs an
    asyncio loop (func may itself call asyncio.run)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass  # called below, so its errors don't chain onto this one
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(func, *args).result()
    return func(*args)


def _litellm_model(model):
    """Normalize to LiteLLM's grammar (``litellm/`` strips, bare names get
    the ``openai/`` wire form — same as the chat lane) and refuse an
    unknown provider with the 404 the retry loop treats as unrecoverable.
    LiteLLM, which every caller then asks, goes quiet (_quiet_litellm).
    Credentials are LiteLLM's own call, made at the first completion."""
    _quiet_litellm()
    if not model:
        return model
    model = _strip_prefix(model, "litellm/")
    if "/" not in model:
        model = f"openai/{model}"
    import litellm
    provider = model.split("/", 1)[0]
    providers = getattr(litellm, "provider_list", None)
    # custom_provider_map providers join provider_list only at call time.
    custom = {entry.get("provider") for entry
              in getattr(litellm, "custom_provider_map", None) or []}
    if providers and provider not in providers and provider not in custom:
        raise litellm.NotFoundError(
            f"'{model}' routes through LiteLLM, but '{provider}' is not a "
            f"LiteLLM provider. For an OpenAI-compatible server serving "
            f"this model id, use 'openai/{model}' and point "
            f"OPENAI_BASE_URL at the server.",
            llm_provider=None, model=model)
    return model


# Misconfiguration: no retry can fix a rejected key or a model that does not
# exist, and every later call fails the same way.
_UNRECOVERABLE_STATUS = frozenset({401, 403, 404})

# A 400 (context_length_exceeded) is equally unfixable by retry — the prompt
# will not shrink — but it is per-prompt: the ladder raises it immediately
# and consumers absorb it instead of failing the run.
_NO_RETRY_STATUS = _UNRECOVERABLE_STATUS | frozenset({400})


class LLMRetriesExhausted(RuntimeError):
    """The retry ladder gave up; carries the last error's status_code."""

    def __init__(self, message, status_code=None):
        super().__init__(message)
        self.status_code = status_code


def _is_unrecoverable(exc: BaseException) -> bool:
    if isinstance(exc, LLMRetriesExhausted):
        # 400 carries context_length_exceeded, the per-prompt failure the
        # caller absorbs (see above); any other exhausted ladder is fatal.
        return exc.status_code != 400
    return getattr(exc, "status_code", None) in _UNRECOVERABLE_STATUS


# Claude's own ways to turn thinking off, then its lowest effort: the ladder
# down a Claude model's thinking, as LiteLLM below 1.110 sends no thinking
# field for reasoning_effort "none" (BerriAI/litellm#47924, #44298).
_CLAUDE_LADDER = ({"thinking": {"type": "disabled"}}, {"thinking": {"type": "between_tools"}},
                  {"reasoning_effort": "low"})
_CLAUDE_ROUTES = ("anthropic", "bedrock", "vertex_ai", "azure_ai", "databricks")
# Where that ladder starts on the Claude models that think by default, as the
# Anthropic Models API lists their switches: answers known, so no request
# finds them out. A name matches where no further version number follows
# it: claude-opus-5 is neither claude-opus-5-5 nor claude-opus-5-6, but is
# claude-opus-5-20261001.
_CLAUDE_NONE = (
    ("claude-sonnet-5-5", {"thinking": {"type": "between_tools"}}),
    ("claude-opus-5-5", {"reasoning_effort": "low"}),
    ("claude-fable-5-1", {"reasoning_effort": "low"}),
    ("claude-fable-5", {"reasoning_effort": "low"}),
    ("claude-haiku-5-5", {"thinking": {"type": "disabled"}}),
    ("claude-sonnet-5", {"thinking": {"type": "disabled"}}),
    ("claude-opus-5", {"thinking": {"type": "disabled"}}),
)


def _claude_row(model):
    """The model's _CLAUDE_NONE switch, where the table has its row: its id,
    less a snapshot date (Anthropic's -YYYYMMDD), names the row's version
    and no further one."""
    alias = re.sub(r"-\d{8}(?!\d)", "", model or "")
    return next((swap for name, swap in _CLAUDE_NONE
                 if re.search(rf"{re.escape(name)}(?![-._]?\d)", alias)), None)


def claude_none_switch(model):
    """What replaces reasoning_effort "none" on a Claude model, an id that
    says "claude": the first of its _claude_ladder. None for any other."""
    return _claude_ladder(model)[0] if "claude" in (model or "").lower() else None


def _claude_routed(model):
    """A Claude model on a route LiteLLM sends it to as Claude: Anthropic,
    Bedrock, Vertex, Foundry or Databricks, with "claude" in its id, as
    LiteLLM tells one there."""
    model = _strip_prefix(model or "", "litellm/")
    return model.split("/", 1)[0] in _CLAUDE_ROUTES and "claude" in model.lower()


def _claude_ladder(model):
    """_CLAUDE_LADDER for a Claude model: from its _CLAUDE_NONE row on, else
    all of it, less disabled where LiteLLM's map says the model always
    thinks (LiteLLM drops a disabled sent with one, unsent)."""
    row = _claude_row(model)
    if row is not None:
        return list(_CLAUDE_LADDER[_CLAUDE_LADDER.index(row):])
    import litellm
    _quiet_litellm()  # the Messages lane asks here, past _litellm_model
    try:
        always = litellm.get_model_info(model).get("thinking_always_on") is True
    except Exception:
        always = False
    return list(_CLAUDE_LADDER[1:] if always else _CLAUDE_LADDER)


def _claude_none(model):
    """claude_none_switch on a Claude model LiteLLM routes as Claude; None
    elsewhere."""
    return claude_none_switch(_strip_prefix(model, "litellm/")) if _claude_routed(model) else None


def thinking_stays_on(model):
    """True when reasoning_effort "none" can't turn the model's thinking off,
    as _CLAUDE_NONE knows; one that may try it, and refuse, raises then."""
    return "reasoning_effort" in (_claude_none(model) or {})


def _claude_none_kwargs(model, kwargs):
    """LiteLLM kwargs for `model` with a "none" effort swapped as
    _claude_none says; a caller's own thinking wins."""
    swap = (kwargs.get("reasoning_effort") == "none" and "thinking" not in kwargs
            and _claude_none(model))
    if not swap:
        return kwargs
    return {**{k: v for k, v in kwargs.items() if k != "reasoning_effort"}, **swap}


def _joined(*kwargs):
    """LiteLLM kwargs merged, later ones winning, allowed_openai_params joined."""
    merged = {key: value for each in kwargs for key, value in each.items()}
    allowed = [*dict.fromkeys(param for each in kwargs
                              for param in each.get("allowed_openai_params") or ())]
    if allowed:
        merged["allowed_openai_params"] = allowed
    return merged


def _call_kwargs(model, params):
    """An indexing call's kwargs: the backend's, what carries its
    reasoning_effort to `model` (_llm_effort) unless `params` set one,
    then `params`."""
    carry = {} if "reasoning_effort" in params else (_llm_effort.get() or {}).get(model, {})
    return _joined(_llm_backend.get() or {}, carry, params)


def llm_completion(model, prompt, chat_history=None, return_finish_reason=False):
    from .integrations.claude_agent_sdk import claude_code_complete, is_claude_code
    if is_claude_code(model):
        if chat_history or return_finish_reason:
            raise ValueError("claude-code/ models index in flash mode only; "
                             "standard mode needs an API model.")
        return run_off_loop(asyncio.run, claude_code_complete(model, prompt))
    messages = list(chat_history) + [{"role": "user", "content": prompt}] if chat_history else [{"role": "user", "content": prompt}]
    backend = _call_kwargs(model, {})
    model = _litellm_model(model)
    off = _cache_off(model, backend)
    try:
        return _completion(model, messages, {**off, **backend}, return_finish_reason)
    except Exception as e:
        if not (off and _refusal(e)):
            raise
    # the option is to blame only if the prompt goes through without it
    reply = _completion(model, messages, backend, return_finish_reason)
    _refuse_cache_off(model, backend)
    return reply


def _completion(model, messages, sent, return_finish_reason):
    from .retry import INDEX_MAX_DELAY, INDEX_RETRIES, delay, should_retry
    import litellm
    attempts = INDEX_RETRIES + 1
    for i in range(attempts):
        try:
            response = litellm.completion(**_claude_none_kwargs(model, {
                "model": model,
                "messages": messages,
                "drop_params": True,
                # the loop is the retry policy; the merge lets a backend override win
                "max_retries": 0,
                **sent,
            }))
            _add_usage(response)
            content = response.choices[0].message.content
            if return_finish_reason:
                finish_reason = "max_output_reached" if response.choices[0].finish_reason == "length" else "finished"
                return content, finish_reason
            return content
        except Exception as e:
            if getattr(e, "status_code", None) in _NO_RETRY_STATUS:
                raise
            logging.error(f"Error: {e}")
            retry = should_retry(e) or isinstance(e, IndexError)  # a 200 with no choices
            if retry and i < attempts - 1:
                logging.warning("Retrying LLM completion")
                time.sleep(delay(i, getattr(e, "litellm_response_headers", None), INDEX_MAX_DELAY))
            else:
                raise LLMRetriesExhausted(
                    f"LLM completion failed after {attempts} attempts: {e}" if retry
                    else f"LLM completion failed: {e}",
                    status_code=getattr(e, "status_code", None),
                ) from e


async def llm_acompletion(model, prompt, **params):
    from .integrations.claude_agent_sdk import claude_code_complete, is_claude_code
    if is_claude_code(model):
        return await claude_code_complete(model, prompt, **params)
    messages = [{"role": "user", "content": prompt}]
    sent = _call_kwargs(model, params)
    model = _litellm_model(model)
    off = _cache_off(model, sent)
    try:
        return await _acompletion(model, messages, {**off, **sent})
    except Exception as e:
        if not (off and _refusal(e)):
            raise
    reply = await _acompletion(model, messages, sent)
    _refuse_cache_off(model, sent)
    return reply


async def _acompletion(model, messages, sent):
    from .retry import INDEX_MAX_DELAY, INDEX_RETRIES, delay, should_retry
    import litellm
    attempts = INDEX_RETRIES + 1
    for i in range(attempts):
        try:
            response = await litellm.acompletion(**_claude_none_kwargs(model, {
                "model": model,
                "messages": messages,
                "drop_params": True,
                "max_retries": 0,
                **sent,
            }))
            _add_usage(response)
            return response.choices[0].message.content
        except Exception as e:
            if getattr(e, "status_code", None) in _NO_RETRY_STATUS:
                raise
            logging.error(f"Error: {e}")
            retry = should_retry(e) or isinstance(e, IndexError)  # a 200 with no choices
            if retry and i < attempts - 1:
                logging.warning("Retrying LLM completion")
                await asyncio.sleep(delay(i, getattr(e, "litellm_response_headers", None),
                                          INDEX_MAX_DELAY))
            else:
                raise LLMRetriesExhausted(
                    f"LLM completion failed after {attempts} attempts: {e}" if retry
                    else f"LLM completion failed: {e}",
                    status_code=getattr(e, "status_code", None),
                ) from e


def get_json_content(response):
    start_idx = response.find("```json")
    if start_idx != -1:
        start_idx += 7
        response = response[start_idx:]
        
    end_idx = response.rfind("```")
    if end_idx != -1:
        response = response[:end_idx]
    
    json_content = response.strip()
    return json_content
         

_JSON_REPAIR_RE = re.compile(
    r'"(?:\\.|[^"\\])*"'      # a string: copied through, never rewritten
    r'|\bNone\b|\bTrue\b|\bFalse\b'  # Python literals outside a string
    r'|,(?=\s*[\]}])'            # a trailing comma outside a string
)
_PY_LITERALS = {'None': 'null', 'True': 'true', 'False': 'false'}


def _repair_json(text):
    """`text` with the usual slips of a model reply fixed outside its strings:
    Python `None`/`True`/`False`, trailing commas. A raw line break inside a
    string becomes a space. What a string says is otherwise left as written."""
    def fix(match):
        token = match.group(0)
        if token.startswith('"'):
            return re.sub(r'[\r\n\t]', ' ', token)
        return _PY_LITERALS.get(token, '')
    return _JSON_REPAIR_RE.sub(fix, text)


_MAX_JSON_STARTS = 50


def _json_candidates(text):
    """Strings that may begin with the reply's JSON, most likely first: the whole
    reply when it opens with a brace or bracket; what follows an opening fence
    (```json or a bare ```); the whole reply; then what follows each brace or
    bracket, for a value that has prose before it. Each is read up to the end of
    its first complete value, so nothing after it matters, a closing fence or a
    ``` inside a string included."""
    if text[:1] in '{[':
        yield text
    for fence in re.finditer(r'```(?:json)?[ \t]*\r?\n?', text, re.I):
        after = text[fence.end():].lstrip()
        if after[:1] in ('{', '['):  # a ``` inside a string is not followed by a value
            yield after
    if text[:1] not in '{[':
        yield text
    for n, start in enumerate(re.finditer(r'[\[{]', text)):
        if n == _MAX_JSON_STARTS:
            break
        yield text[start.start():]


def parse_model_json(content):
    """The JSON object or array in a model reply. Raises ValueError when there is none.

    A candidate is parsed as written first, so a reply that is valid JSON comes
    back exactly as the model wrote it (a string that says "None" still does).
    Only a candidate that does not parse is repaired, and only outside strings.
    """
    if not isinstance(content, str) or not content.strip():
        raise ValueError("model returned no content")
    decoder = json.JSONDecoder()
    for candidate in _json_candidates(content.strip()):
        for attempt in (candidate, _repair_json(candidate)):
            try:
                value = decoder.raw_decode(attempt)[0]
            except json.JSONDecodeError:
                continue
            if isinstance(value, (dict, list)):  # not `None` or `3` read from prose
                return value
    raise ValueError(f"no JSON in model reply: {content[:200]!r}")


def extract_json(content, strict=False):
    """The JSON value in a model reply.

    On a reply with no parsable JSON this logs the start of it and returns `{}`,
    which suits a caller that has a default for a missing field. A caller whose
    result defines the document structure passes `strict=True` instead: an empty
    result there only fails later, far from its cause, so it raises ValueError.
    """
    try:
        return parse_model_json(content)
    except ValueError as e:
        if strict:
            raise
        logging.error(f"Failed to extract JSON: {e}")
        return {}

def write_node_id(data, node_id=0):
    if isinstance(data, dict):
        data['node_id'] = str(node_id).zfill(4)
        node_id += 1
        for key in list(data.keys()):
            if 'nodes' in key:
                node_id = write_node_id(data[key], node_id)
    elif isinstance(data, list):
        for index in range(len(data)):
            node_id = write_node_id(data[index], node_id)
    return node_id

def get_nodes(structure):
    if isinstance(structure, dict):
        structure_node = copy.deepcopy(structure)
        structure_node.pop('nodes', None)
        nodes = [structure_node]
        for key in list(structure.keys()):
            if 'nodes' in key:
                nodes.extend(get_nodes(structure[key]))
        return nodes
    elif isinstance(structure, list):
        nodes = []
        for item in structure:
            nodes.extend(get_nodes(item))
        return nodes
    
def structure_to_list(structure):
    if isinstance(structure, dict):
        nodes = []
        nodes.append(structure)
        if 'nodes' in structure:
            nodes.extend(structure_to_list(structure['nodes']))
        return nodes
    elif isinstance(structure, list):
        nodes = []
        for item in structure:
            nodes.extend(structure_to_list(item))
        return nodes

    
def get_leaf_nodes(structure):
    if isinstance(structure, dict):
        if not structure.get('nodes'):
            structure_node = copy.deepcopy(structure)
            structure_node.pop('nodes', None)
            return [structure_node]
        else:
            leaf_nodes = []
            for key in list(structure.keys()):
                if 'nodes' in key:
                    leaf_nodes.extend(get_leaf_nodes(structure[key]))
            return leaf_nodes
    elif isinstance(structure, list):
        leaf_nodes = []
        for item in structure:
            leaf_nodes.extend(get_leaf_nodes(item))
        return leaf_nodes

def is_leaf_node(data, node_id):
    # Helper function to find the node by its node_id
    def find_node(data, node_id):
        if isinstance(data, dict):
            if data.get('node_id') == node_id:
                return data
            for key in data.keys():
                if 'nodes' in key:
                    result = find_node(data[key], node_id)
                    if result:
                        return result
        elif isinstance(data, list):
            for item in data:
                result = find_node(item, node_id)
                if result:
                    return result
        return None

    # Find the node with the given node_id
    node = find_node(data, node_id)

    # Check if the node is a leaf node
    if node and not node.get('nodes'):
        return True
    return False

def get_last_node(structure):
    return structure[-1]


def extract_text_from_pdf(pdf_path):
    pdf_reader = PyPDF2.PdfReader(pdf_path)
    ###return text not list 
    text=""
    for page_num in range(len(pdf_reader.pages)):
        page = pdf_reader.pages[page_num]
        text+=page.extract_text()
    return text

def get_pdf_title(pdf_path):
    pdf_reader = PyPDF2.PdfReader(pdf_path)
    meta = pdf_reader.metadata
    title = meta.title if meta and meta.title else 'Untitled'
    return title

def get_text_of_pages(pdf_path, start_page, end_page, tag=True):
    pdf_reader = PyPDF2.PdfReader(pdf_path)
    text = ""
    for page_num in range(start_page-1, end_page):
        page = pdf_reader.pages[page_num]
        page_text = page.extract_text()
        if tag:
            text += f"<start_index_{page_num+1}>\n{page_text}\n<end_index_{page_num+1}>\n"
        else:
            text += page_text
    return text

def get_first_start_page_from_text(text):
    start_page = -1
    start_page_match = re.search(r'<start_index_(\d+)>', text)
    if start_page_match:
        start_page = int(start_page_match.group(1))
    return start_page

def get_last_start_page_from_text(text):
    start_page = -1
    # Find all matches of start_index tags
    start_page_matches = re.finditer(r'<start_index_(\d+)>', text)
    # Convert iterator to list and get the last match if any exist
    matches_list = list(start_page_matches)
    if matches_list:
        start_page = int(matches_list[-1].group(1))
    return start_page


def sanitize_filename(filename, replacement='-'):
    # In Linux, only '/' and '\0' (null) are invalid in filenames.
    # Null can't be represented in strings, so we only handle '/'.
    return filename.replace('/', replacement)

def get_pdf_name(pdf_path):
    # Extract PDF name
    if isinstance(pdf_path, str):
        pdf_name = os.path.basename(pdf_path)
    elif isinstance(pdf_path, BytesIO):
        pdf_reader = PyPDF2.PdfReader(pdf_path)
        meta = pdf_reader.metadata
        pdf_name = meta.title if meta and meta.title else 'Untitled'
        pdf_name = sanitize_filename(pdf_name)
    return pdf_name


class JsonLogger:
    def __init__(self, file_path):
        # Extract PDF name for logger name
        pdf_name = get_pdf_name(file_path)
            
        current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.filename = f"{pdf_name}_{current_time}.json"
        os.makedirs("./logs", exist_ok=True)
        # Initialize empty list to store all messages
        self.log_data = []

    def log(self, level, message, **kwargs):
        if isinstance(message, dict):
            self.log_data.append(message)
        else:
            self.log_data.append({'message': message})
        # Add new message to the log data
        
        # Write entire log data to file
        with open(self._filepath(), "w") as f:
            json.dump(self.log_data, f, indent=2)

    def info(self, message, **kwargs):
        self.log("INFO", message, **kwargs)

    def error(self, message, **kwargs):
        self.log("ERROR", message, **kwargs)

    def debug(self, message, **kwargs):
        self.log("DEBUG", message, **kwargs)

    def exception(self, message, **kwargs):
        kwargs["exception"] = True
        self.log("ERROR", message, **kwargs)

    def _filepath(self):
        return os.path.join("logs", self.filename)
    



def list_to_tree(data):
    def get_parent_structure(structure):
        """Helper function to get the parent structure code"""
        if not structure:
            return None
        parts = str(structure).split('.')
        return '.'.join(parts[:-1]) if len(parts) > 1 else None
    
    # First pass: Create nodes and track parent-child relationships
    nodes = {}
    root_nodes = []
    
    for item in data:
        structure = item.get('structure')
        node = {
            'title': item.get('title'),
            'start_index': item.get('start_index'),
            'end_index': item.get('end_index'),
            'nodes': []
        }
        
        nodes[structure] = node
        
        # Find parent
        parent_structure = get_parent_structure(structure)
        
        if parent_structure:
            # Add as child to parent if parent exists
            if parent_structure in nodes:
                nodes[parent_structure]['nodes'].append(node)
            else:
                root_nodes.append(node)
        else:
            # No parent, this is a root node
            root_nodes.append(node)
    
    # Helper function to clean empty children arrays
    def clean_node(node):
        if not node['nodes']:
            del node['nodes']
        else:
            for child in node['nodes']:
                clean_node(child)
        return node
    
    # Clean and return the tree
    return [clean_node(node) for node in root_nodes]

def add_preface_if_needed(data):
    if not isinstance(data, list) or not data:
        return data

    if data[0]['physical_index'] is not None and data[0]['physical_index'] > 1:
        preface_node = {
            "structure": "0",
            "title": "Preface",
            "physical_index": 1,
        }
        data.insert(0, preface_node)
    return data



def get_page_tokens(pdf_path, model=None, pdf_parser="PyPDF2"):
    if pdf_parser == "PyPDF2":
        pdf_reader = PyPDF2.PdfReader(pdf_path)
        page_list = []
        for page_num in range(len(pdf_reader.pages)):
            page = pdf_reader.pages[page_num]
            page_text = page.extract_text()
            token_length = count_tokens(page_text, model=model)
            page_list.append((page_text, token_length))
        return page_list
    elif pdf_parser == "PyMuPDF":
        import pymupdf
        if isinstance(pdf_path, BytesIO):
            pdf_stream = pdf_path
            doc = pymupdf.open(stream=pdf_stream, filetype="pdf")
        elif isinstance(pdf_path, str) and os.path.isfile(pdf_path) and pdf_path.lower().endswith(".pdf"):
            doc = pymupdf.open(pdf_path)
        page_list = []
        for page in doc:
            page_text = page.get_text()
            token_length = count_tokens(page_text, model=model)
            page_list.append((page_text, token_length))
        return page_list
    else:
        raise ValueError(f"Unsupported PDF parser: {pdf_parser}")

        

def get_text_of_pdf_pages(pdf_pages, start_page, end_page):
    if start_page is None or end_page is None:
        return ""
    text = ""
    for page_num in range(start_page-1, end_page):
        text += pdf_pages[page_num][0]
    return text

def get_text_of_pdf_pages_with_labels(pdf_pages, start_page, end_page):
    if start_page is None or end_page is None:
        return ""
    text = ""
    for page_num in range(start_page-1, end_page):
        text += f"<physical_index_{page_num+1}>\n{pdf_pages[page_num][0]}\n<physical_index_{page_num+1}>\n"
    return text

def get_number_of_pages(pdf_path):
    pdf_reader = PyPDF2.PdfReader(pdf_path)
    num = len(pdf_reader.pages)
    return num



def post_processing(structure, end_physical_index):
    # First convert page_number to start_index in flat list
    for i, item in enumerate(structure):
        item['start_index'] = item.get('physical_index')
        if i < len(structure) - 1:
            if structure[i + 1].get('appear_start') == 'yes':
                item['end_index'] = max(item['start_index'], structure[i + 1]['physical_index']-1)
            else:
                item['end_index'] = max(item['start_index'], structure[i + 1]['physical_index'])
        else:
            item['end_index'] = end_physical_index
    tree = list_to_tree(structure)
    if len(tree)!=0:
        return tree
    else:
        ### remove appear_start 
        for node in structure:
            node.pop('appear_start', None)
            node.pop('physical_index', None)
        return structure

def clean_structure_post(data):
    if isinstance(data, dict):
        data.pop('page_number', None)
        data.pop('start_index', None)
        data.pop('end_index', None)
        if 'nodes' in data:
            clean_structure_post(data['nodes'])
    elif isinstance(data, list):
        for section in data:
            clean_structure_post(section)
    return data

def remove_fields(data, fields=['text'], max_len=None):
    if isinstance(data, dict):
        return {k: remove_fields(v, fields, max_len)
            for k, v in data.items() if k not in fields}
    elif isinstance(data, list):
        return [remove_fields(item, fields, max_len) for item in data]
    elif isinstance(data, str):
        return data[:max_len] + '...' if max_len is not None and len(data) > max_len else data
    return data

def print_toc(tree, indent=0):
    for node in tree:
        print('  ' * indent + node['title'])
        if node.get('nodes'):
            print_toc(node['nodes'], indent + 1)

def print_json(data, max_len=40, indent=2):
    def simplify_data(obj):
        if isinstance(obj, dict):
            return {k: simplify_data(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [simplify_data(item) for item in obj]
        elif isinstance(obj, str) and len(obj) > max_len:
            return obj[:max_len] + '...'
        else:
            return obj
    
    simplified = simplify_data(data)
    print(json.dumps(simplified, indent=indent, ensure_ascii=False))


def remove_structure_text(data):
    if isinstance(data, dict):
        data.pop('text', None)
        if 'nodes' in data:
            remove_structure_text(data['nodes'])
    elif isinstance(data, list):
        for item in data:
            remove_structure_text(item)
    return data


def check_token_limit(structure, limit=110000):
    list = structure_to_list(structure)
    for node in list:
        num_tokens = count_tokens(node['text'], model=None)
        if num_tokens > limit:
            print(f"Node ID: {node['node_id']} has {num_tokens} tokens")
            print("Start Index:", node['start_index'])
            print("End Index:", node['end_index'])
            print("Title:", node['title'])
            print("\n")


def convert_physical_index_to_int(data):
    if isinstance(data, list):
        for i in range(len(data)):
            # Check if item is a dictionary and has 'physical_index' key
            if isinstance(data[i], dict) and 'physical_index' in data[i]:
                if isinstance(data[i]['physical_index'], str):
                    if data[i]['physical_index'].startswith('<physical_index_'):
                        data[i]['physical_index'] = int(data[i]['physical_index'].split('_')[-1].rstrip('>').strip())
                    elif data[i]['physical_index'].startswith('physical_index_'):
                        data[i]['physical_index'] = int(data[i]['physical_index'].split('_')[-1].strip())
    elif isinstance(data, str):
        if data.startswith('<physical_index_'):
            data = int(data.split('_')[-1].rstrip('>').strip())
        elif data.startswith('physical_index_'):
            data = int(data.split('_')[-1].strip())
        # Check data is int
        if isinstance(data, int):
            return data
        else:
            return None
    return data


def convert_page_to_int(data):
    for item in data:
        if 'page' in item and isinstance(item['page'], str):
            try:
                item['page'] = int(item['page'])
            except ValueError:
                # Keep original value if conversion fails
                pass
    return data


def add_node_text(node, pdf_pages):
    if isinstance(node, dict):
        start_page, end_page = own_pages(node)
        node['text'] = get_text_of_pdf_pages(pdf_pages, start_page, end_page)
        if 'nodes' in node:
            add_node_text(node['nodes'], pdf_pages)
    elif isinstance(node, list):
        for index in range(len(node)):
            add_node_text(node[index], pdf_pages)
    return


def add_node_text_with_labels(node, pdf_pages):
    if isinstance(node, dict):
        start_page, end_page = own_pages(node)
        node['text'] = get_text_of_pdf_pages_with_labels(pdf_pages, start_page, end_page)
        if 'nodes' in node:
            add_node_text_with_labels(node['nodes'], pdf_pages)
    elif isinstance(node, list):
        for index in range(len(node)):
            add_node_text_with_labels(node[index], pdf_pages)
    return


async def generate_node_summary(node, model=None):
    prompt = f"""You are given a part of a document, your task is to generate a description of the partial document about what are main points covered in the partial document.

    Partial Document Text: {node['text']}
    
    Directly return the description, do not include any other text.
    """
    response = await llm_acompletion(model, prompt)
    return response


FALLBACK_SUMMARY_CHARS = 600


def fallback_summary(node, text=""):
    """The summary of a node the model left unsummarized, so no node goes
    without one: a parent's subsection titles, a leaf's own text."""
    children = node.get('nodes') or []
    if children:
        summary = "; ".join(child['title'] for child in children if child.get('title'))
    else:
        summary = " ".join(text.split())
    return summary[:FALLBACK_SUMMARY_CHARS] or node.get('title') or ""


INTRO_SUFFIX = " (intro)"


def intro_title(title):
    """The title of a parent's intro node; a split intro keeps its own."""
    title = (title or "").strip()
    if title and not title.endswith(INTRO_SUFFIX):
        title += INTRO_SUFFIX
    return title or "Intro"


def is_intro(parent, child):
    """Whether child is the intro node holding parent's opening pages."""
    return (child.get('start_index') == parent.get('start_index')
            and child.get('title') == intro_title(parent.get('title')))


def own_pages(node):
    """The first and last page of a node's own text. A parent's runs onto the
    page its first child starts on, where that child's heading may sit mid-page;
    it has none (end None) when its intro holds those pages."""
    start, end = node.get('start_index'), node.get('end_index')
    children = node.get('nodes') or []
    if children:
        first = children[0].get('start_index')
        if is_intro(node, children[0]):
            end = None
        elif end is not None and first is not None:
            end = min(end, first)
    return start, end


def _heading_offset(page_text, node):
    """Where the one line opening with the node's heading, its section number
    aside, starts in the page text. None when that cannot be told (no Latin
    letter to match, not exactly one such line, or a same-page keeper, whose
    title its summary call rewrites mid-run), so the page stays whole."""
    if not node or node.get('_same_page'):
        return None
    from .tree_optimize import normalize
    key = normalize(node.get('title'))
    if not re.search("[a-z]", key):
        return None
    hits, offset = [], 0
    for line in page_text.splitlines(keepends=True):
        norm = normalize(line)
        if any((n + " ").startswith(key + " ") for n in (norm, re.sub(r"^(\d+ )+", "", norm))):
            hits.append(offset)
        offset += len(line)
    return hits[0] if len(hits) == 1 else None


def leaf_own_text(structure, leaf, pdf_pages):
    """A leaf's pages, less what the neighbouring leaf reads of a page they
    share: the lines before the heading this leaf opens with, and the lines
    from the next heading on. Both leaves split that page at the same line,
    so every line still reaches one of them; a heading that cannot be placed
    leaves the page whole on both sides."""
    start, end = leaf.get('start_index'), leaf.get('end_index')
    text = get_text_of_pdf_pages(pdf_pages, start, end)
    nodes = list(_subtree(structure))
    i = next((i for i, n in enumerate(nodes) if n is leaf), None)
    if not isinstance(start, int) or not isinstance(end, int) or i is None:
        return text
    # the heading the leaf opens with: the topmost node it is the first leaf of
    top = i
    while top > 0 and (nodes[top - 1].get('nodes') or [None])[0] is nodes[top]:
        top -= 1
    head = (nodes[top] if top > 0 and nodes[top - 1].get('end_index') == start
            and nodes[top].get('start_index') == start else None)
    tail = nodes[i + 1] if i + 1 < len(nodes) else {}
    next_leaf = tail
    while next_leaf.get('nodes'):
        next_leaf = next_leaf['nodes'][0]
    tail = tail if tail.get('start_index') == end == next_leaf.get('start_index') else None

    first, last = pdf_pages[start - 1][0], pdf_pages[end - 1][0]
    cut_start = _heading_offset(first, head)
    cut_end = _heading_offset(last, tail)
    if start == end and cut_start is not None and cut_end is not None and cut_end <= cut_start:
        cut_start = cut_end = None
    if cut_start is None and cut_end is None:
        return text
    if start == end:
        return first[cut_start or 0:cut_end]
    return (first[cut_start or 0:] + get_text_of_pdf_pages(pdf_pages, start + 1, end - 1)
            + last[:cut_end])


def cover_subtree_ranges(structure):
    """Widen every parent's range to cover its whole subtree."""
    for node in structure if isinstance(structure, list) else [structure]:
        children = node.get('nodes') or []
        if children:
            cover_subtree_ranges(children)
            node['start_index'] = min([node['start_index']] + [c['start_index'] for c in children])
            node['end_index'] = max([node['end_index']] + [c['end_index'] for c in children])
    return structure


async def generate_summaries_for_structure(structure, model=None):
    nodes = structure_to_list(structure)
    tasks = [generate_node_summary(node, model=model) for node in nodes]
    summaries = await asyncio.gather(*tasks, return_exceptions=True)

    for node, summary in zip(nodes, summaries):
        if isinstance(summary, Exception) and _is_unrecoverable(summary):
            raise summary
        node['summary'] = "" if isinstance(summary, BaseException) else summary
    if nodes and not any(node['summary'] for node in nodes):
        raise RuntimeError(
            "Summary generation failed for all nodes "
            "(every summary call failed or returned empty; "
            "check the model and its context limits)"
        )
    return structure


SUMMARY_CONCURRENCY = 128       # simultaneous summary model calls
SUMMARY_INTRO_MAX_PAGES = 3     # cap on leading pages fed into a parent summary
SUMMARY_MAX_WORDS = 150         # word cap the summary prompts ask for
TOKENS_PER_WORD = 4 / 3
SUMMARY_REASONING_EFFORT = "none"
SUMMARY_EFFORT_LADDER = (SUMMARY_REASONING_EFFORT, "minimal", "low")


def _as_called(params):
    """`params` with the indexing backend's kwargs that change what LiteLLM
    makes of them, as the call carries them: its base_model, and its
    allowed_openai_params joined."""
    backend = _llm_backend.get() or {}
    return _joined({key: backend[key] for key in ("base_model", "allowed_openai_params")
                    if key in backend}, params)


def _sends(model, params):
    """What LiteLLM puts on the wire for `model` from `params`: the fields
    of the request it builds that one without them lacks."""
    from litellm.utils import get_optional_params
    provider, name = model.split("/", 1)
    call = {"model": name, "custom_llm_provider": provider, "drop_params": True}
    try:
        bare = get_optional_params(**call, **_as_called({}))
        built = get_optional_params(**call, **_as_called(params))
        return {key: value for key, value in built.items() if bare.get(key) != value}
    except Exception:
        return {}


def _effort_flags(model):
    """LiteLLM's map flags for `model`'s effort levels, as LiteLLM reads
    them: the id's own entry, then its bare name's (azure/gpt-5-nano reads
    as gpt-5-nano), the indexing backend's base_model read that way first."""
    import litellm
    infos = []
    base = (_llm_backend.get() or {}).get("base_model")
    for key in (key for name in (base, model) if name
                for key in (name, name.rsplit("/", 1)[-1])):
        try:
            infos.append(litellm.get_model_info(key))
        except Exception:
            pass
    return {level: next((info[f"supports_{level}_reasoning_effort"] for info in infos
                         if info.get(f"supports_{level}_reasoning_effort") is not None), None)
            for level in SUMMARY_EFFORT_LADDER}


def _rung_key(params):
    return json.dumps(params, sort_keys=True)


def summary_effort_ladder(model):
    """The summary efforts to try on `model`, least thinking first, as
    llm_acompletion params. A Claude model LiteLLM routes as Claude takes
    _claude_ladder. Any other takes the levels of SUMMARY_EFFORT_LADDER that
    LiteLLM would put on the wire: not one its map flags unsupported (a
    server LiteLLM passes it to as is, OpenRouter's, would refuse it),
    "minimal" only where the map flags it supported (few models have it; a
    blind try costs a refusal), and, on an OpenAI-format API, a model
    LiteLLM doesn't know gets the effort as is: it is that API's own field.
    Never one LiteLLM sends as thinking turned on (an effort on a model that
    thinks only when asked: a Claude model behind a Bedrock ARN, Amazon
    Nova 2 by its reasoningConfig). Less the rungs this process saw the
    server refuse."""
    try:
        model = _litellm_model(model)
    except Exception:  # the call itself will say why
        return [{"reasoning_effort": SUMMARY_REASONING_EFFORT}]
    if _claude_routed(model):
        rungs = _claude_ladder(model)
    else:
        flags, rungs = _effort_flags(model), []
        for level in SUMMARY_EFFORT_LADDER:
            if flags[level] is False or (level == "minimal" and flags[level] is not True):
                continue
            rung: dict = {"reasoning_effort": level}
            sent = _sends(model, rung)
            if not sent and not _in_model_map(model) and _openai_format(model):
                rung["allowed_openai_params"] = ["reasoning_effort"]
                sent = _sends(model, rung)
            switch = sent.get("thinking") or sent.get("reasoningConfig") or {}
            if sent and switch.get("type") in (None, "disabled"):
                rungs.append(rung)
    refused = _refused(model, _base(_llm_backend.get() or {}))
    return [rung for rung in rungs if _rung_key(rung) not in refused]


def default_summary_reasoning_effort(model):
    """The level summary_effort_ladder starts on ("none" for Claude's own
    switches off), None when it has no rung or the indexing backend sets a
    reasoning_effort or thinking. claude-code/ models, where neither
    applies, always get SUMMARY_REASONING_EFFORT. A provider LiteLLM sends
    an effort to only for models its map knows (mistral/, ...) has it
    dropped before sending, unless the published map, learned first
    (learn_model_if_effort_dropped), knows it, or the API is OpenAI's own
    format."""
    from .integrations.claude_agent_sdk import is_claude_code
    if is_claude_code(model):
        return SUMMARY_REASONING_EFFORT
    if {"reasoning_effort", "thinking"} & (_llm_backend.get() or {}).keys():
        return None
    ladder = summary_effort_ladder(model)
    return ladder[0].get("reasoning_effort", SUMMARY_REASONING_EFFORT) if ladder else None


def _litellm_refuses(model, params):
    """LiteLLM's own refusal of `params` for `model`, as it raises one on a
    call that drops nothing (chat's), or None."""
    from litellm.exceptions import UnsupportedParamsError
    from litellm.utils import get_optional_params
    provider, name = model.split("/", 1)
    try:
        get_optional_params(model=name, custom_llm_provider=provider, **_as_called(params))
    except UnsupportedParamsError as refusal:
        return refusal
    except Exception:  # the call itself will say why
        return None
    return None


def chosen_effort(model, effort, name="reasoning_effort"):
    """The LiteLLM kwargs that carry a reasoning effort the caller chose
    to `model` as chosen: as is (a Claude "none" then goes as the model's
    own off switch, _claude_none_kwargs), with allowed_openai_params where
    LiteLLM doesn't know the model on an OpenAI-format API, whose own field
    it is. ValueError, `name` naming the setting, where it can't arrive as
    chosen: a "none" Claude can't turn thinking off for
    (thinking_stays_on), a level LiteLLM refuses for a model its map
    knows (gpt-5-nano takes no "none"), as chat meets it, or one it drops
    even with allowed_openai_params (azure/gpt-5-mini-prod takes no
    "none"). LiteLLM decides with the indexing backend's base_model and
    allowed_openai_params, as the call carries them. A level LiteLLM
    refuses for a model its packaged map lacks is checked again with the
    published map learned (learn_model_if_effort_dropped): azure/ or
    openai/gpt-6.1-terra, newer than the package, takes "xhigh" then. A
    model LiteLLM still doesn't know elsewhere goes as LiteLLM takes it,
    which drops the effort."""
    params = {"reasoning_effort": effort}
    try:
        model = _litellm_model(model)
    except Exception:  # the call itself will say why
        return params
    if not model:
        return params
    if effort == "none" and _claude_routed(model):
        if thinking_stays_on(model):
            raise ValueError(f"{model} can't turn thinking off, so it can't honor "
                             f"{name}='none'; pass 'low' or leave it unset.")
        return params
    if _litellm_refuses(model, params) is None:
        return params
    learn_model_if_effort_dropped(model, effort)
    if _litellm_refuses(model, params) is None:
        return params
    if _in_model_map(model):
        import litellm
        provider, bare = model.split("/", 1)
        least = next((level for level in SUMMARY_EFFORT_LADDER
                      if _litellm_refuses(model, {"reasoning_effort": level}) is None), None)
        if "reasoning_effort" not in (litellm.get_supported_openai_params(
                model=bare, custom_llm_provider=provider,
                base_model=(_llm_backend.get() or {}).get("base_model")) or []):
            hint = "it takes no reasoning effort: leave it unset."
        elif least and effort in SUMMARY_EFFORT_LADDER:
            hint = f"pass {least!r}, the least it takes, or leave it unset."
        else:
            hint = "pass a level it takes, or leave it unset."
        raise ValueError(f"{model} takes no {name}={effort!r}, LiteLLM's model map says; {hint}")
    if _openai_format(model):
        params["allowed_openai_params"] = ["reasoning_effort"]
        if "reasoning_effort" not in _sends(model, params):
            raise ValueError(f"{model} takes no {name}={effort!r}: LiteLLM drops it; "
                             f"pass a level it takes, or leave it unset.")
    return params


class _PriorityGate:
    """Semaphore that admits the highest-priority waiter first, FIFO within a priority."""

    def __init__(self, permits):
        if permits < 1:
            raise ValueError("permits must be >= 1")
        self._free = permits
        self._waiters = []
        self._seq = 0

    @asynccontextmanager
    async def slot(self, prio):
        await self.acquire(prio)
        try:
            yield
        finally:
            self.release()

    async def acquire(self, prio):
        if self._free > 0 and not self._waiters:
            self._free -= 1
            return
        fut = asyncio.get_running_loop().create_future()
        heapq.heappush(self._waiters, (-prio, self._seq, fut))
        self._seq += 1
        try:
            await fut
        except asyncio.CancelledError:
            if fut.done() and not fut.cancelled():
                self.release()  # granted while cancelling: pass the permit on
            raise

    def release(self):
        while self._waiters:
            _, _, fut = heapq.heappop(self._waiters)
            if not fut.done():
                fut.set_result(None)  # the permit moves straight to this waiter
                return
        self._free += 1


def get_intro_text(node, pdf_pages, max_pages=SUMMARY_INTRO_MAX_PAGES):
    """Pages of the node covered by no child: from its start to just before the
    first child starts. Empty when the first child opens on the node's own page."""
    children = node.get('nodes') or []
    first = children[0].get('start_index') if children else None
    if not isinstance(first, int) or first <= node['start_index']:
        return ""
    end = min(first - 1, node['start_index'] + max_pages - 1)
    return get_text_of_pdf_pages(pdf_pages, node['start_index'], end)


def _reply_json(reply):
    """The JSON object in a model reply, or None when none of it parses.

    Not extract_json: that rewrites `None` to `null` and collapses whitespace in
    replies that parse as written.
    """
    if not isinstance(reply, str) or not reply.strip():
        return None
    text = reply.strip()
    if '```' in text:
        text = re.sub(r'^.*?```(?:json)?\s*', '', text, flags=re.S).split('```')[0]
    start, end = text.find('{'), text.rfind('}')
    if start == -1 or end <= start:
        return None
    obj = text[start:end + 1]
    collapsed = ' '.join(obj.split())
    # repairs, tried only once the reply fails to parse as written
    for candidate in (obj, collapsed, collapsed.replace(',]', ']').replace(',}', '}')):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    return None


def parse_summary(reply):
    """The `summary` field of a model reply, or the reply itself when there is no
    such field."""
    if not isinstance(reply, str) or not reply.strip():
        return ""
    parsed = _reply_json(reply)
    if isinstance(parsed, dict) and 'summary' in parsed:
        summary = parsed['summary']
        if isinstance(summary, list):
            summary = ' '.join(str(item).strip() for item in summary if str(item).strip())
        return str(summary).strip() if summary else ""
    return reply.strip()


def parse_title(reply):
    """The `title` field of a model reply, or "" when it is absent or unusable.

    Unlike parse_summary there is no falling back to the raw reply: a title that
    did not come back as a named field is not a title, and the caller keeps the
    deterministic one it already has.
    """
    parsed = _reply_json(reply)
    if not isinstance(parsed, dict):
        return ""
    title = parsed.get('title')
    if isinstance(title, list):
        title = ' '.join(str(item).strip() for item in title if str(item).strip())
    return ' '.join(str(title).split()) if title else ""


def strip_internal_keys(structure):
    """Drop the bookkeeping keys the optimize/summary passes leave behind."""
    nodes = structure if isinstance(structure, list) else [structure]
    for node in nodes:
        if not isinstance(node, dict):
            continue
        node.pop('_same_page', None)
        if node.get('nodes'):
            strip_internal_keys(node['nodes'])
    return structure


def _subtree(nodes):
    for node in nodes:
        yield node
        yield from _subtree(node.get('nodes') or [])


class SummaryScheduler:
    """Bottom-up summaries, taking nodes as they are marked final.

    A node's task waits for its mark (its children will not change any more),
    then for its children's tasks, then makes its own call: leaves from their
    own pages, parents composed from child summaries plus the pages no child
    covers. Marked subtrees get their tasks deepest node first and queued
    calls leave the gate deepest first: depth counts the calls left on a
    node's path to the root, its own included."""

    def __init__(self, structure, pdf_pages, model=None, small_node_tokens=None,
                 max_intro_pages=SUMMARY_INTRO_MAX_PAGES, concurrency=None,
                 max_words=None, split_shared_pages=False, reasoning_effort=None,
                 drop_refused_effort=False):
        self.structure = structure
        self._pdf_pages = pdf_pages
        self._split_shared_pages = split_shared_pages
        from .integrations.claude_agent_sdk import is_claude_code
        self._ladder = None
        if not reasoning_effort:
            self._params = {}
        elif is_claude_code(model):
            # it checks its effort before any prompt: a 400 there isn't the effort's
            self._params = {"reasoning_effort": reasoning_effort}
        elif drop_refused_effort:  # the default, PageIndex's own
            self._ladder = summary_effort_ladder(model)
            self._params = self._ladder[0] if self._ladder else {}
        else:  # the caller's
            self._params = chosen_effort(model, reasoning_effort,
                                         name="summary_reasoning_effort")
        self._model = model
        self._max_intro_pages = max_intro_pages
        self._max_words = max_words or SUMMARY_MAX_WORDS
        self._small_node_tokens = (TOKENS_PER_WORD * self._max_words
                                   if small_node_tokens is None else small_node_tokens)
        self._gate = _PriorityGate(concurrency or SUMMARY_CONCURRENCY)
        self._asked = self._answered = False
        self._failure = None  # the first summary call's error, for the all-failed message
        self._marks = {}     # id(node) -> future resolved once the node is final
        self._tasks = {}     # id(node) -> its summary task
        self._finals = []    # (node, ids of its children when it was marked)

    def mark_final(self, nodes):
        """These nodes will not gain, lose or swap children: their summaries
        may start. Their subtrees get tasks, deepest node first."""
        nodes = list(nodes)
        for node in nodes:
            mark = self._mark(node)
            if not mark.done():
                mark.set_result(None)
                self._finals.append((node, tuple(id(c) for c in node.get('nodes') or [])))
        marked = {id(node) for node in nodes}
        order = []

        def walk(nodes, depth, inside):
            for node in nodes:
                inside_here = inside or id(node) in marked
                if inside_here:
                    order.append((depth, node))
                walk(node.get('nodes') or [], depth + 1, inside_here)
        walk(self.structure, 1, False)
        for depth, node in sorted(order, key=lambda pair: -pair[0]):
            self._task(node, depth)

    def _mark(self, node):
        mark = self._marks.get(id(node))
        if mark is None:
            mark = self._marks[id(node)] = asyncio.get_running_loop().create_future()
        return mark

    def _task(self, node, depth):
        task = self._tasks.get(id(node))
        if task is None:
            task = self._tasks[id(node)] = asyncio.create_task(self._visit(node, depth))
        return task

    async def _ask(self, prompt, prio):
        self._asked = True
        async with self._gate.slot(prio):
            with llm_priority(prio):
                reply = await self._complete(prompt)
        if parse_summary(reply):
            self._answered = True
        return reply

    async def _complete(self, prompt):
        params = self._params
        if not (self._ladder and params in self._ladder):
            return await llm_acompletion(self._model, prompt, **params)
        # a refused rung gives way to the next, then to none sent; the ones
        # passed over are to blame only if the prompt goes through, and the
        # process then remembers them
        refused = []
        for rung in self._ladder[self._ladder.index(params):] + [{}]:
            try:
                reply = await llm_acompletion(self._model, prompt, **rung)
            except Exception as e:
                if rung and _refusal(e):
                    refused.append(rung)
                    continue
                raise
            if refused:
                _refused(_litellm_model(self._model), _base(_llm_backend.get() or {})).update(
                    map(_rung_key, refused))
                self._params = rung
            return reply

    def _leaf_text(self, node):
        if self._split_shared_pages:
            return leaf_own_text(self.structure, node, self._pdf_pages)
        return get_text_of_pdf_pages(self._pdf_pages, node['start_index'], node['end_index'])

    async def _leaf_summary(self, node, prio):
        text = self._leaf_text(node)
        if count_tokens(text, model=self._model) < self._small_node_tokens:
            return text.strip()

        # A node merged from same-page siblings carries a title joined from theirs.
        # This call already has the page text in front of it, so the better title
        # costs no extra call; every other node keeps the heading the document
        # printed, and its prompt stays byte-identical to the one without this.
        retitle = bool(node.get('_same_page'))
        titles = "; ".join(node.get('key_items') or [])
        ask_title = (f"\n    The text is one page holding several short sections: {titles}. "
                     f"Also return a short title, at most 12 words, naming what the "
                     f"whole page covers." if retitle else "")
        title_field = ('\n        "title": <a short title naming what the whole page covers>,'
                       if retitle else "")

        prompt = f"""You are given a text chunk from a document.
    Your task is to generate a concise description of everything that is covered in the text, summarizing all its points without omitting any type of content.
    Keep the description concise and to the point, avoiding unnecessary details, within {self._max_words} words.{ask_title}

    Given Text: {text}

    Reply strictly in the following JSON format:
    {{{title_field}
        "summary": <a concise description of everything that is covered in the text, summarizing all its points without omitting any type of content>
    }}

    Follow strictly the above JSON return format. Do not include any other text!
    """
        reply = await self._ask(prompt, prio)
        if retitle:
            written = parse_title(reply)
            if written:
                node['title'] = written
        return parse_summary(reply)

    async def _parent_summary(self, node, prio):
        children = node['nodes']
        intro = get_intro_text(node, self._pdf_pages, max_pages=self._max_intro_pages)
        listing = json.dumps(
            [{'title': c.get('title', ''), 'summary': c.get('summary', '')} for c in children],
            ensure_ascii=False)
        prompt = f"""You are given a section of a document: the text that opens the section (possibly empty) and the titles and summaries of its subsections.
    Your task is to generate a concise description of everything that is covered in the whole section, summarizing all its points without omitting any type of content.
    Keep the description concise and to the point, avoiding unnecessary details, within {self._max_words} words.

    Section Title: {node.get('title', '')}

    Opening Text: {intro}

    Subsection Titles and Summaries: {listing}

    Reply strictly in the following JSON format:
    {{
        "summary": <a concise description of everything that is covered in the section, summarizing all its points without omitting any type of content>
    }}

    Follow strictly the above JSON return format. Do not include any other text!
    """
        return parse_summary(await self._ask(prompt, prio))

    async def _visit(self, node, depth):
        await self._mark(node)
        children = node.get('nodes') or []
        if children:
            done = await asyncio.gather(*(self._task(child, depth + 1) for child in children),
                                        return_exceptions=True)
            for result in done:
                if isinstance(result, Exception) and _is_unrecoverable(result):
                    raise result
        if node.get('summary'):
            return
        try:
            node['summary'] = await (self._parent_summary(node, depth) if children
                                     else self._leaf_summary(node, depth))
        except Exception as e:
            node['summary'] = ""
            self._failure = self._failure or e
            if _is_unrecoverable(e):
                raise
        if not node['summary']:
            node['summary'] = fallback_summary(node, "" if children else self._leaf_text(node))

    async def finish(self):
        """Wait for every summary; fails loud if the model never answered."""
        # mark_final is a promise: the node stays in the tree and keeps its
        # children. Verify it before awaiting anything - a broken promise
        # leaves tasks whose marks can never arrive, a hang with no diagnosis.
        live = {id(node) for node in _subtree(self.structure)}
        for node, children in self._finals:
            if id(node) not in live or tuple(id(c) for c in node.get('nodes') or []) != children:
                name = node.get('title') or node.get('node_id') or '?'
                raise RuntimeError(f"node {name!r} was dropped or changed "
                                   "after it was marked final")
        undecided = sum(1 for nid in live
                        if not (mark := self._marks.get(nid)) or not mark.done())
        if undecided:
            raise RuntimeError(f"{undecided} node(s) were never marked final; "
                               "their summaries would wait forever")
        results = await asyncio.gather(*(self._task(root, 1) for root in self.structure),
                                       return_exceptions=True)
        for r in results:
            if isinstance(r, Exception) and _is_unrecoverable(r):
                raise r

        # Raw-text leaves summarize without the model, so they cannot vouch for
        # it: a run whose every model call failed still fails loud.
        def _any_summary(nodes):
            return any(n.get('summary') or _any_summary(n.get('nodes') or [])
                       for n in nodes)
        if (self._asked and not self._answered) or not _any_summary(self.structure):
            raise RuntimeError(
                "Summary generation failed for all nodes "
                "(every summary call failed or returned empty; "
                + (f"first failure: {self._failure}" if self._failure
                   else "check the model and its context limits") + ")"
            ) from self._failure

        strip_internal_keys(self.structure)
        return self.structure


async def summarize_tree(structure, pdf_pages, model=None, small_node_tokens=None,
                         max_intro_pages=SUMMARY_INTRO_MAX_PAGES, concurrency=None,
                         max_words=None, split_shared_pages=False,
                         reasoning_effort=None, drop_refused_effort=False):
    """Bottom-up summaries: leaves from their own pages, parents composed from
    child summaries plus the pages no child covers. A parent's summary describes
    its whole subtree (end_index union semantics). Nodes that already carry a
    summary are left untouched; leaves under `small_node_tokens` (by default
    the summary's own length, `max_words` in tokens) use their raw text as the
    summary without a model call; every prompt asks for at most
    `max_words` words; with `split_shared_pages` a leaf reads only its side of
    a page it shares with the next or previous leaf (see leaf_own_text); a set
    `reasoning_effort` goes with every summary call, over the indexing
    backend's, as chosen_effort carries it, and with `drop_refused_effort`
    it marks PageIndex's default instead: the calls walk
    summary_effort_ladder, a rung the server refuses giving way to the next
    (never on claude-code/, whose effort is checked up front). Model calls
    run deepest node first, both in starting order and in leaving the queue:
    depth counts the calls left on a node's path to the root, its own
    included."""
    scheduler = SummaryScheduler(structure, pdf_pages, model=model,
                                 small_node_tokens=small_node_tokens,
                                 max_intro_pages=max_intro_pages,
                                 concurrency=concurrency, max_words=max_words,
                                 split_shared_pages=split_shared_pages,
                                 reasoning_effort=reasoning_effort,
                                 drop_refused_effort=drop_refused_effort)
    scheduler.mark_final(list(_subtree(structure)))
    return await scheduler.finish()


def create_clean_structure_for_description(structure, top_level_only=False):
    """
    Create a clean structure for document description generation,
    excluding unnecessary fields like 'text'. `top_level_only` drops the
    children, for trees whose parent summaries already cover their subtrees.
    """
    if isinstance(structure, dict):
        clean_node = {}
        # Only include essential fields for description
        for key in ['title', 'node_id', 'summary', 'prefix_summary']:
            if key in structure:
                clean_node[key] = structure[key]
        
        # Recursively process child nodes
        if 'nodes' in structure and structure['nodes'] and not top_level_only:
            clean_node['nodes'] = create_clean_structure_for_description(structure['nodes'])

        return clean_node
    elif isinstance(structure, list):
        return [create_clean_structure_for_description(item, top_level_only) for item in structure]
    else:
        return structure


def generate_doc_description(structure, model=None):
    prompt = f"""Your are an expert in generating descriptions for a document.
    You are given a structure of a document. Your task is to generate a one-sentence description for the document, which makes it easy to distinguish the document from other documents.
        
    Document Structure: {structure}
    
    Directly return the description, do not include any other text.
    """
    try:
        return llm_completion(model, prompt)
    except Exception as e:
        # Per-prompt 400: the unbounded whole-tree prompt overran the
        # context; the indexed document survives with no description.
        if getattr(e, "status_code", None) == 400:
            return ""
        raise


def reorder_dict(data, key_order):
    if not key_order:
        return data
    return {key: data[key] for key in key_order if key in data}


def format_structure(structure, order=None):
    if not order:
        return structure
    if isinstance(structure, dict):
        if 'nodes' in structure:
            structure['nodes'] = format_structure(structure['nodes'], order)
        if not structure.get('nodes'):
            structure.pop('nodes', None)
        structure = reorder_dict(structure, order)
    elif isinstance(structure, list):
        structure = [format_structure(item, order) for item in structure]
    return structure


def page_level_thinning(structure, thinning_threshold_node_num=20, min_pages_for_large_tree=3):
    """Legacy; superseded by tree_optimize.merge_tree."""
    def count_nodes(nodes):
        total = 0
        for node in nodes:
            total += 1
            if node.get('nodes'):
                total += count_nodes(node['nodes'])
        return total

    def get_subtree_end(node):
        while node.get('nodes'):
            node = node['nodes'][-1]
        return node.get('end_index', 0)

    def thin(nodes, total_nodes):
        for node in nodes:
            children = node.get('nodes')
            if not children:
                continue
            end_index = get_subtree_end(node)
            page_count = end_index - node.get('start_index', 0) + 1
            if page_count == 1 or (total_nodes > thinning_threshold_node_num and page_count < min_pages_for_large_tree):
                node['end_index'] = end_index
                node.pop('nodes', None)
            else:
                thin(children, total_nodes)

    nodes = structure if isinstance(structure, list) else [structure]
    total = count_nodes(nodes)
    thin(nodes, total)
    return structure


DEFAULT_INDEX_MODEL = "gpt-6-luna"
DEFAULT_CHAT_MODEL = "gpt-6-sol"

# Each of the five names has shipped in a release; all stay accepted.
_MODEL_KEYS = ("model", "summary_model", "retrieve_model",
               "index_model", "chat_model")


def _resolve_models(merged: dict) -> None:
    """Fill the model roles from whichever names were given: new names win
    over old, specific over general, ``model`` sets every role, and the
    built-in defaults close each chain. Idempotent, so already-resolved
    config objects can round-trip through load()."""
    given = {key: merged.get(key) for key in _MODEL_KEYS}
    index = given["index_model"] or given["model"] or DEFAULT_INDEX_MODEL
    summary = (given["summary_model"] or given["index_model"]
               or given["model"] or DEFAULT_INDEX_MODEL)
    chat = (given["chat_model"] or given["retrieve_model"]
            or given["model"] or DEFAULT_CHAT_MODEL)
    merged.update(model=index, index_model=index, summary_model=summary,
                  chat_model=chat, retrieve_model=chat)


class ConfigLoader:
    def __init__(self, default_path: str = None):
        if default_path is None:
            default_path = Path(__file__).parent / "config.yaml"
        self._default_dict = self._load_yaml(default_path)

    @staticmethod
    def _load_yaml(path):
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    def _validate_keys(self, user_dict):
        unknown_keys = (set(user_dict) - set(self._default_dict)
                        - set(_MODEL_KEYS))
        if unknown_keys:
            raise ValueError(f"Unknown config keys: {unknown_keys}")

    def load(self, user_opt=None) -> config:
        """
        Load the configuration, merging user options with default values.
        """
        if user_opt is None:
            user_dict = {}
        elif isinstance(user_opt, config):
            user_dict = vars(user_opt)
        elif isinstance(user_opt, dict):
            user_dict = user_opt
        else:
            raise TypeError("user_opt must be dict, config(SimpleNamespace) or None")

        self._validate_keys(user_dict)
        merged = {**self._default_dict, **user_dict}
        _resolve_models(merged)
        return config(**merged)

_TREE_WIRE_KEYS = frozenset({"title", "node_id", "start_index", "end_index", "page_index",
                             "summary", "prefix_summary", "text", "nodes"})


def unify_tree(nodes, page_count=None):
    """get_tree's nodes in the field names both modes return.

    The structure is the index's own: nodes are neither added nor moved, so
    every node keeps the summary written for its own pages start_index ..
    end_index. A node's first page comes as start_index (local) or
    page_index (cloud), and a parent's summary as summary or prefix_summary.
    Without an end_index (an older server) a node ends on the page where the
    next node in reading order starts, the last on page_count.
    """
    flat = list(_subtree(nodes))
    starts = [node.get("start_index", node.get("page_index")) for node in flat]
    ranges = {}
    for i, node in enumerate(flat):
        start, end = starts[i], node.get("end_index")
        if end is None:
            end = starts[i + 1] if i + 1 < len(flat) else page_count
        if end is None or (start is not None and end < start):
            end = start
        ranges[id(node)] = (start, end)

    def build(siblings):
        out = []
        for node in siblings:
            unified = {"title": node.get("title", "")}
            if "node_id" in node:
                unified["node_id"] = node["node_id"]
            unified["start_index"], unified["end_index"] = ranges[id(node)]
            unified.update((key, value) for key, value in node.items()
                           if key not in _TREE_WIRE_KEYS)
            for key in ("summary", "prefix_summary"):
                if key in node:
                    unified["summary"] = node[key]
            if "text" in node:
                unified["text"] = node["text"]
            if node.get("nodes"):
                unified["nodes"] = build(node["nodes"])
            out.append(unified)
        return out

    return build(nodes)


def create_node_mapping(tree, include_page_ranges=False, max_page=None):
    """Map node_id to node; with include_page_ranges, to {"node", "start_index",
    "end_index"}: the node's own range as get_tree returns it, or, for a tree
    that carries page_index only, end = next node's page_index (max_page for
    the last node)."""
    def get_all_nodes(tree):
        if isinstance(tree, dict):
            return [tree] + [node for child in tree.get('nodes') or [] for node in get_all_nodes(child)]
        elif isinstance(tree, list):
            return [node for item in tree for node in get_all_nodes(item)]
        return []

    all_nodes = get_all_nodes(tree)
    if not include_page_ranges:
        return {node["node_id"]: node for node in all_nodes if node.get("node_id")}
    mapping = {}
    for i, node in enumerate(all_nodes):
        if node.get("node_id"):
            if "end_index" in node:
                start_page, end_page = node["start_index"], node["end_index"]
            else:
                start_page = node["page_index"]
                end_page = all_nodes[i + 1].get("page_index") if i + 1 < len(all_nodes) else max_page
            mapping[node["node_id"]] = {
                "node": node,
                "start_index": start_page,
                "end_index": end_page,
            }
    return mapping

def _require_node_tree(tree):
    if not (isinstance(tree, list) or (isinstance(tree, dict) and 'node_id' in tree)):
        raise TypeError("tree must be a node list such as get_document_structure(doc_id) "
                        "or get_tree(doc_id)['result'], not the whole get_tree response; "
                        f"got {type(tree).__name__}")

def get_node_path(tree, node_id):
    """[top-level ancestor, ..., node] for node_id; [] if absent."""
    _require_node_tree(tree)
    if not isinstance(node_id, str):
        raise TypeError(f"node_id must be a str like '0007', got {node_id!r}")
    for node in [tree] if isinstance(tree, dict) else tree:
        if node.get('node_id') == node_id:
            return [node]
        path = get_node_path(node.get('nodes') or [], node_id)
        if path:
            return [node] + path
    return []

def get_node(tree, node_id):
    """The node with node_id, or None."""
    path = get_node_path(tree, node_id)
    return path[-1] if path else None

def get_node_parent(tree, node_id):
    """The parent of node_id; None for a top-level or absent node."""
    path = get_node_path(tree, node_id)
    return path[-2] if len(path) > 1 else None

def get_node_map(tree):
    """{node_id: node} for every node in tree."""
    _require_node_tree(tree)
    return create_node_mapping(tree)

def print_tree(tree, exclude_fields=None, indent=0):
    """Outline view; passing exclude_fields gives the 0.2.8 pprint view."""
    if exclude_fields is not None:
        from pprint import pprint
        pprint(remove_fields(tree, exclude_fields, max_len=40), sort_dicts=False, width=100)
        return
    for node in tree:
        summary = node.get('summary') or node.get('prefix_summary', '')
        summary_str = f"  —  {summary[:60]}..." if summary else ""
        print('  ' * indent + f"[{node.get('node_id', '?')}] {node.get('title', '')}{summary_str}")
        if node.get('nodes'):
            print_tree(node['nodes'], indent=indent + 1)

def print_wrapped(text, width=100):
    for line in text.splitlines():
        print(textwrap.fill(line, width=width))

def outline_headings(tree, level=1):
    """A tree's headings in reading order, each {'title', 'level', 'page'}:
    its depth and its first page."""
    for node in tree:
        yield {"title": node["title"], "level": level, "page": node.get("start_index")}
        yield from outline_headings(node.get("nodes") or [], level + 1)

def outline_text(outline, flat):
    """An outline as lines of text, as the cloud gives it with format="text":
    flat, a line a page, as "p.5 Our Markets|Data Center"; otherwise a line a
    heading, four spaces of indent a level below 1 and its page after it, as
    "Our Company p.4"."""
    from itertools import groupby

    def title(heading):
        return " ".join(heading["title"].split())

    if flat:
        return "\n".join(
            f"p.{page} " + "|".join(map(title, group))
            for page, group in groupby(outline, key=lambda h: h["page"]))
    return "\n".join(
        "    " * (h["level"] - 1) + f"{title(h)} p.{h['page']}" for h in outline)

