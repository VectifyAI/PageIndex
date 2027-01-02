"""PageIndex SDK client: the 0.2.x cloud surface, now with a local mode."""
from __future__ import annotations

import copy
import os
import re
import threading
import time
import unicodedata
import warnings
from collections import Counter
from contextlib import contextmanager, suppress
from functools import partial
from typing import (TYPE_CHECKING, Any, Callable, Iterator, Literal, Mapping,
                    Optional, Sequence, Union, cast, overload)

from .chat_stream import ChatStream, MessagesStream, ChatObject
from .errors import PageIndexAPIError
from .naming import normalize_filename


_litellm_preload_started = False


def _preload_litellm() -> None:
    """Start litellm's multi-second import in the background, once per
    process — a per-client thread would churn under per-request clients."""
    global _litellm_preload_started
    if _litellm_preload_started:
        return
    _litellm_preload_started = True

    def _import() -> None:
        try:
            import litellm  # noqa: F401
        except Exception:
            pass

    thread = threading.Thread(target=_import, daemon=True)
    thread.start()
    if hasattr(os, "register_at_fork"):
        # a child forked mid-import would wait forever on the import lock of
        # a thread it lacks, so a fork waits for the import to finish
        os.register_at_fork(before=thread.join)


def _page_range(pages: tuple) -> tuple:
    if len(pages) != 2:
        raise PageIndexAPIError(
            f"A tuple of pages is a range, (first, last); got {pages!r}.")
    return pages


def _parse_pages(pages: Union[str, int, tuple[int, int]]) -> list[int]:
    from .agent_tools import _PageSpecError, _expand_pages
    if isinstance(pages, tuple):
        pages = "{}-{}".format(*_page_range(pages))
    elif isinstance(pages, int):
        pages = str(pages)
    if isinstance(pages, str):
        # 0.2.10 tolerated whitespace on this surface; the tool layer stays
        # on the strict contract pattern.
        pages = re.sub(r"\s*([,-])\s*", r"\1", pages.strip())
    try:
        return _expand_pages(pages)
    except _PageSpecError as exc:
        raise PageIndexAPIError(str(exc)) from exc


# The two citation tag formats PageIndex chat writes and renders.
_OLD_CITATION_RE = re.compile(
    r"<doc=([^;<>]+);page=(\d+)(?:;block(?:_id)?=([^;<>]+))?>")
_CITE_TAG_RE = re.compile(r"<cite\s([^<>]*)>(?:(?P<inner>[^<>]*)</cite>)?")
_CITE_ATTR_RE = re.compile(r"""\b(\w+)=(["'])(.*?)\2""", re.S)


_CitationKey = tuple[str, int, Optional[str], Optional[tuple[float, ...]]]


def _citation_box(raw: Optional[str]) -> Optional[tuple[float, ...]]:
    """A box="x0,y0,x1,y1" value as PageIndex chat's renderer takes it:
    four fractions from 0 to 1, each start before its end; else None."""
    try:
        box = tuple(float(part) for part in (raw or "").split(","))
    except ValueError:
        return None
    if (len(box) != 4 or not all(0 <= value <= 1 for value in box)
            or box[0] >= box[2] or box[1] >= box[3]):
        return None
    return box


def _citation_key(m: re.Match) -> Optional[_CitationKey]:
    """(document, page, block_id, box) of one matched tag, or None when it
    names no document or no positive page."""
    box_str = None
    if m.re is _OLD_CITATION_RE:
        doc, page_str, block_id = m.group(1), m.group(2), m.group(3)
    else:
        attrs = {name: value for name, _, value in
                 _CITE_ATTR_RE.findall(m.group(1))}
        doc, page_str, block_id = (attrs.get("doc", ""), attrs.get("page", ""),
                                   attrs.get("block"))
        box_str = attrs.get("box")
    doc = doc.strip()
    block_id = (block_id or "").strip() or None
    try:
        page = int(page_str.split("-")[0])
    except ValueError:
        return None
    return ((doc, page, block_id, _citation_box(box_str))
            if doc and page > 0 else None)


def _parse_citations(text: str) -> list[dict[str, Any]]:
    """``<doc=…;page=…;block=…>`` tags (the managed chat's format), then
    ``<cite doc= page= block= box=/>`` tags; deduplicated, ``block_id`` and
    ``box`` only when the tag carries one."""
    found: list[dict[str, Any]] = []
    seen: set[_CitationKey] = set()
    for m in [*_OLD_CITATION_RE.finditer(text), *_CITE_TAG_RE.finditer(text)]:
        key = _citation_key(m)
        if key and key not in seen:
            seen.add(key)
            entry: dict[str, Any] = {"document": key[0], "page": key[1]}
            if key[2]:
                entry["block_id"] = key[2]
            if key[3]:
                entry["box"] = list(key[3])
            found.append(entry)
    return found


def _agents_sdk_model_name(model: str) -> str:
    """Preserve supported Agents SDK prefixes and route other provider paths via LiteLLM."""
    passthrough_prefixes = ("litellm/", "openai/")
    if not model or "/" not in model:
        return model
    if model.startswith(passthrough_prefixes):
        return model
    return f"litellm/{model}"


# The Anthropic-stack routes this SDK wires a transport for, each with
# its Claude Code env switch; a row is an inventory fact, not a model
# judgment. Growth rule: a row per route LiteLLM names and the anthropic
# SDK ships a client for (Mantle clears both bars, no one has asked;
# Claude-on-AWS/GoogleCloud wait on LiteLLM prefix names).
_ROUTE_ENV = {"bedrock": "CLAUDE_CODE_USE_BEDROCK",
              "vertex_ai": "CLAUDE_CODE_USE_VERTEX",
              "azure_ai": "CLAUDE_CODE_USE_FOUNDRY"}
_CLAUDE_ROUTES = tuple(_ROUTE_ENV)


def _claude_wire(model, surface: str) -> "tuple[str, str]":
    """(wire id, route) for an Anthropic-native surface. The name is sent
    as written — the destination judges the id; only the routing prefix
    is read: ``litellm/`` drops, ``bedrock/`` / ``vertex_ai/`` /
    ``azure_ai/`` select that transport, and ``anthropic/`` is the
    direct route's own prefix.
    Anything else — bare ids, aliases, gateway names — ships verbatim on
    the direct route. A prefix with nothing after it names a route and
    no model: refused, so no surface ships model='' or switches a
    transport with no model chosen."""
    if not isinstance(model, str):
        raise PageIndexAPIError(
            f"{surface} model must be a str, got {type(model).__name__}.")
    wire = model.removeprefix("litellm/")
    for route in _CLAUDE_ROUTES:
        if wire.startswith(route + "/"):
            wire = wire[len(route) + 1:]
            break
    else:
        wire, route = wire.removeprefix("anthropic/"), "anthropic"
    if not wire:
        raise PageIndexAPIError(
            f"{surface} model {model!r} names a route but no model id.")
    return wire, route


def _yaml_names_chat(loader) -> bool:
    # config.yaml is a third way to name a chat model. Blank values mean
    # "absent", exactly like the flat arguments (_resolve_models agrees).
    return any(loader._default_dict.get(key)
               for key in ("chat_model", "retrieve_model", "model"))


def _uses_index_model(loader, index_conf: dict, overrides: dict) -> bool:
    # Named in code or in config.yaml, or implied by a setting only a model has.
    return (any(overrides.get(key) or loader._default_dict.get(key)
                for key in ("index_model", "summary_model", "model"))
            or index_conf.get("optimize") == "full"
            or any(key in index_conf for key in
                   ("index_backend", "summary_max_words", "summary_concurrency",
                    "summary_reasoning_effort")))


def _needs_model(surface: str) -> PageIndexAPIError:
    # The stock chat_model default is not the user's choice: never send
    # it on an Anthropic-native surface as if it were one.
    return PageIndexAPIError(
        f"{surface} needs a model — pass a Claude model=..., or "
        "configure chat_model on the client.")


_LOCAL_INDEX_KEYS = ("model", "summary_model", "backend", "storage_path",
                     "summary_max_words", "summary_concurrency",
                     "summary_reasoning_effort", "use_embedded_toc", "optimize")

# Near-synonyms of "cloud" that would otherwise parse as model names —
# a silent wrong mode. They error, pointing at the real word.
_RESERVED_MODE_WORDS = {"hosted", "managed"}


# Page Search's and Page Extract's keys, which work here once their accounts
# have moved, read only when PAGEINDEX_API_KEY is not set.
_ENV_KEYS = ("PAGEINDEX_API_KEY", "PAGEINDEX_SEARCH_API_KEY",
             "PAGEINDEX_EXTRACT_API_KEY")


def _env_key(own: Optional[str] = None) -> Optional[str]:
    """The key the environment gives; of the two older names, ``own`` is
    read before the other."""
    # .env support lives in utils' import-time load_dotenv(): load it
    # before the read, or a key in .env is visible only by import order.
    from . import utils  # noqa: F401
    names = (_ENV_KEYS[0], own, *_ENV_KEYS[1:])
    return next((os.environ[name] for name in names
                 if name and os.environ.get(name)), None)


def _env_search_key() -> Optional[str]:
    """The environment's key for Relevance Search over a local library."""
    from . import utils  # noqa: F401  (.env, as in _env_key)
    return os.environ.get("PAGEINDEX_API_KEY", "").strip() or None


_NO_KEY = ("{} requires a PageIndex API key — pass api_key=..., or export "
           "PAGEINDEX_API_KEY. Get one at https://developer.pageindex.ai/api-keys.")


def _env_cloud_key(spelling: str, inline: str = "api_key=...") -> str:
    key = _env_key()
    if not key:
        raise PageIndexAPIError(
            f"{spelling} reads the PageIndex API key from the "
            "PAGEINDEX_API_KEY environment variable, which is not set — "
            f"export it, or pass the key inline ({inline}).")
    return key


# One argument vocabulary regardless of spelling: these values are shape-
# checked in the constructor, so a wrong type or an empty value refuses
# there as a PageIndexAPIError — never later, never silently.
_ARG_TYPES: "dict[str, tuple[type, ...]]" = {
    "model": (str,), "index_model": (str,), "summary_model": (str,),
    "chat_model": (str,), "retrieve_model": (str,), "summary_max_words": (int,),
    "summary_concurrency": (int,), "summary_reasoning_effort": (str,),
    "use_embedded_toc": (bool,), "optimize": (str,),
    "storage_path": (str, os.PathLike), "index_backend": (dict,),
    "chat_backend": (dict,)}


def _declared_mode(value, side: str):
    if isinstance(value, str):
        value = value.strip().lower()
    if value not in (None, "cloud", "local"):
        raise PageIndexAPIError(
            f'{side} "mode" must be "cloud" or "local", not {value!r}.')
    return value


def _resolve_storage(storage) -> "tuple[str, Union[str, os.PathLike[str], None]]":
    """``storage=`` as (mode, local folder); no folder means the default one."""
    from .types import PAGEINDEX_CLOUD
    if isinstance(storage, os.PathLike):
        return "local", storage
    if not isinstance(storage, str):
        raise PageIndexAPIError(
            f'storage must be "cloud" or a folder, got {type(storage).__name__}.')
    # Normalized compare: a case/whitespace variant of "cloud" must never
    # silently become a local folder.
    word = storage.strip().lower()
    if word in (PAGEINDEX_CLOUD, "cloud"):
        return "cloud", None
    if word == "local":
        return "local", None
    if not word or word in _RESERVED_MODE_WORDS or "://" in word:
        raise PageIndexAPIError(
            f'storage={storage!r} names no place: pass "cloud", or a local '
            "folder such as \"./my-library\".")
    return "local", storage


def _says_local(pin, storage, mode, index, storage_path) -> bool:
    """Whether the arguments say that documents are local: a key beside them is
    then only for Relevance Search and outlines made in the cloud."""
    if pin is not None:
        return pin == "local"
    if storage is not None:
        return _resolve_storage(storage)[0] == "local"
    mode = _declared_mode(mode, "client")
    if mode is not None:
        return mode == "local"
    if isinstance(index, Mapping):
        return (_declared_mode(index.get("mode"), "index") == "local"
                or index.get("storage_path") is not None)
    return storage_path is not None or (
        isinstance(index, str) and index.strip().lower() == "local")


def _check_search(search, cloud: bool) -> None:
    if search not in (None, "auto", "keyword", "relevance"):
        raise PageIndexAPIError(
            f'search must be "auto", "keyword" or "relevance", got "{search}".')
    if cloud and search == "keyword":
        raise PageIndexAPIError(
            "Keyword Search is for a local library. Cloud documents are searched with "
            'Relevance Search: drop search="keyword", or pass storage="local".')


def _check_outline(outline, cloud: bool) -> None:
    if outline not in (None, "local", "cloud"):
        raise PageIndexAPIError(f'outline must be "local" or "cloud", got "{outline}".')
    if cloud and outline == "local":
        raise PageIndexAPIError(
            "Cloud documents have their outlines made in the cloud: drop "
            'outline="local", or pass storage="local".')


def _serves(read: dict, tier: Optional[str], outline_structure: Optional[str]) -> bool:
    """Whether the outline read is of the tier or a higher one, and of the structure or
    hierarchical, where they are named."""
    tiers = ("lite", "standard", "pro")
    return (not outline_structure
            or read["outline_structure"] in (outline_structure, "hierarchical")) and (
        not tier or tier in tiers and read.get("tier") in tiers
        and tiers.index(read["tier"]) >= tiers.index(tier))


_CloudKey = Union[str, Callable[[], str], None]


def _resolve_index_slot(index) -> "tuple[_CloudKey, dict[str, Any]]":
    """The ``index=`` slot as (cloud api_key, local overrides). A dict
    declares its side by its keys; an optional "mode" states it and must
    agree. Keyless cloud spellings ("cloud" / "pageindex-cloud",
    {"mode": "cloud"}) return the environment read as a thunk, so the
    caller's mode cross-check runs before the environment is touched."""
    from .types import PAGEINDEX_CLOUD
    if isinstance(index, str):
        # Normalized compare: a case/whitespace variant of a mode word
        # must never fall through and silently become a model name.
        word = index.strip().lower()
        if word in (PAGEINDEX_CLOUD, "cloud"):
            return lambda: _env_cloud_key(f'index="{index.strip()}"',
                                          'index={"api_key": ...}'), {}
        if word == "local":
            return None, {}
        if word in _RESERVED_MODE_WORDS:
            raise PageIndexAPIError(
                f'index="{index}" is not a mode word — the cloud spelling '
                'is index="cloud" (key from PAGEINDEX_API_KEY) or '
                'index={"api_key": ...}.')
        if index.strip():
            return None, {"index_model": index}
        raise PageIndexAPIError(
            "index is an empty string — pass a local index model name, "
            'or "cloud".')
    if isinstance(index, Mapping):
        # None-valued keys mean "absent", exactly like the flat arguments.
        conf: dict[str, Any] = {name: value for name, value in index.items()
                                if value is not None}
        declared = _declared_mode(conf.pop("mode", None), "index")
        if not conf:
            if declared == "cloud":
                return lambda: _env_cloud_key('index={"mode": "cloud"}',
                                              'index={"api_key": ...}'), {}
            if declared == "local":
                return None, {}
            raise PageIndexAPIError(
                "index is an empty dict — its keys pick the side: "
                '{"api_key": ...} for cloud documents, or '
                f"{', '.join(_LOCAL_INDEX_KEYS)} for the local store.")
        unknown = set(conf) - {"api_key"} - set(_LOCAL_INDEX_KEYS)
        if unknown:
            raise PageIndexAPIError(
                f"Unknown index keys ({', '.join(sorted(unknown))}) — "
                'cloud takes "api_key"; local takes '
                f"{', '.join(_LOCAL_INDEX_KEYS)}.")
        if "api_key" in conf:
            if declared == "local":
                raise PageIndexAPIError(
                    'index declares mode "local" but carries api_key, which '
                    "there means cloud documents. Drop one of them; the key "
                    "for Relevance Search and outline=\"cloud\" is api_key= beside index=.")
            if len(conf) > 1:
                raise PageIndexAPIError(
                    "index mixes cloud and local keys — cloud documents "
                    'take {"api_key": ...} alone; the cloud pipeline does '
                    "its own indexing.")
            key = conf["api_key"]
            if not key or not isinstance(key, str):
                raise PageIndexAPIError(
                    'index["api_key"] must be a non-empty string.')
            return key, {}
        if declared == "cloud":
            raise PageIndexAPIError(
                'index declares mode "cloud" but carries local keys '
                f"({', '.join(sorted(conf))}) — the cloud pipeline does "
                'its own indexing; cloud takes "api_key" only.')
        rename = {"model": "index_model", "backend": "index_backend"}
        return None, {rename.get(name, name): value for name, value in conf.items()}
    raise PageIndexAPIError("index must be a string or a dict.")


def _resolve_chat_slot(chat) -> "tuple[Optional[str], dict[str, Any]]":
    """The ``chat=`` slot as (mode, own-model overrides) — mode is
    "managed", "own", or None (nothing declared beyond the overrides)."""
    from .types import PAGEINDEX_CLOUD
    if isinstance(chat, str):
        word = chat.strip().lower()
        if word in (PAGEINDEX_CLOUD, "cloud"):
            return "managed", {}
        if word == "local":
            return "own", {}
        if word in _RESERVED_MODE_WORDS:
            raise PageIndexAPIError(
                f'chat="{chat}" is not a mode word — the managed chat is '
                'chat="cloud".')
        if chat.strip():
            return "own", {"chat_model": chat}
        raise PageIndexAPIError(
            "chat is an empty string — pass a model name, or "
            '"cloud" for the managed chat.')
    if isinstance(chat, Mapping):
        # None-valued keys mean "absent", exactly like the flat arguments.
        conf = {name: value for name, value in chat.items()
                if value is not None}
        declared = _declared_mode(conf.pop("mode", None), "chat")
        unknown = set(conf) - {"model", "backend"}
        if (not conf and declared is None) or unknown:
            raise PageIndexAPIError(
                ("chat is an empty dict" if not conf else
                 f"Unknown chat keys ({', '.join(sorted(unknown))})")
                + ' — chat takes "model" and "backend" (your own model), '
                'or {"mode": "cloud"} / "cloud" for the managed chat.')
        if declared == "cloud":
            if conf:
                raise PageIndexAPIError(
                    'chat declares mode "cloud" but carries '
                    f"({', '.join(sorted(conf))}) — the managed chat "
                    "selects its own model. Drop the mode, or the keys.")
            return "managed", {}
        mapped = {"chat_model": conf.get("model"),
                  "chat_backend": conf.get("backend")}
        return "own", {name: value for name, value in mapped.items()
                       if value is not None}
    raise PageIndexAPIError("chat must be a string or a dict.")


class PageIndexClient:
    """
    Python SDK client for PageIndex.

    Two independent sides, each locally run or cloud-managed:

    - **index** — where documents live. With ``storage="cloud"``, or an
      ``api_key`` and nothing that says local, they live in your PageIndex cloud
      account, indexed by the managed pipeline, exactly like the 0.2.x
      SDK. Otherwise they are indexed on your machine, without a model or
      a key, and stored in the folder ``storage`` names.
    - **chat** — who answers. With a chat model configured (``chat_model=``
      / ``chat=``), the document-QA agent runs in your process against your
      own model and credentials (your provider's key, e.g.
      ``OPENAI_API_KEY``) — in both index modes. On a cloud client with no
      chat model, the managed cloud chat answers.

    ``api_key`` moves your documents, never your model: ``chat_model``
    always means your own model on your own keys. The fourth combination
    (local documents + managed chat) cannot be expressed — the managed
    chat cannot read your disk.

    Usage:
        client = PageIndexClient()                  # local docs + your model
        client = PageIndexClient(api_key="...")     # cloud docs + managed chat
        client = PageIndexClient(storage="cloud",   # cloud docs + your model
                                 chat="openai/gpt-6-sol")

    ``index=`` / ``chat=`` are the grouped spelling of the same flat
    arguments — a string as shorthand, a dict for the full config; each
    side picks one spelling per client. ``storage="cloud"`` reads the key
    from the ``PAGEINDEX_API_KEY`` environment variable. That variable
    never moves documents to the cloud: a bare ``PageIndexClient()`` keeps
    them on this machine, and lets the agent search in them with
    Relevance Search (see ``search``).

    Args:
        api_key (str, optional): PageIndex cloud API key
            (https://developer.pageindex.ai/api-keys). Alone it means cloud
            documents. Where the other arguments say local, as
            ``storage="local"`` or ``storage_path`` does, the documents
            stay on this machine and the key is for Relevance Search and for
            outlines made in the cloud, ``outline="cloud"``.
        base_url (str, optional): The PageIndex API's address, with
            ``api_key`` or the key in the environment. Defaults to
            https://api.pageindex.ai.
        storage (str or os.PathLike, optional): Where documents are indexed
            and kept: ``"cloud"``, your PageIndex cloud account, with
            ``api_key`` or the key in the environment; or a folder on this
            machine, such as ``"./my-library"``. Defaults to ``"local"``,
            the folder ``./.pageindex``. Combines with ``index=`` and
            ``chat=``. A folder that is itself named cloud or local is
            ``"./cloud"`` or ``"./local"``. The documents are kept in PageDB; a
            folder that has those of 0.8.13 or earlier is refused.
        index (str | dict, optional): Usually left out: a local document's
            outline is then made without a model, and has no summaries.
            Name a model only to have node summaries. The index side, grouped —
            ``"cloud"`` / ``"pageindex-cloud"`` (cloud, key from the
            environment), ``"local"``, a local index model name, or a
            dict: ``{"api_key": ...}`` for cloud, ``{"model",
            "summary_model", "backend", "storage_path",
            "summary_max_words", "summary_concurrency",
            "summary_reasoning_effort", "use_embedded_toc", "optimize"}``
            for local. An
            optional ``"mode"`` key (``"cloud"`` / ``"local"``) states
            the side and must agree with the other keys; ``{"mode":
            "cloud"}`` alone reads the key from the environment. Not
            combinable with this side's flat arguments.
        chat (str | dict, optional): The chat side, grouped — a model
            name (your own model), ``"cloud"`` / ``"pageindex-cloud"``
            (managed chat, cloud clients only), ``"local"`` (your own
            model, the default one), or ``{"model", "backend"}``. An
            optional ``"mode"`` key states the side: ``{"mode":
            "cloud"}`` alone is the managed chat, ``"local"`` is your
            own model and must agree with the other keys. Not
            combinable with this side's flat arguments.
        mode (str, optional): Client-level declaration of where the
            documents live — ``"cloud"`` or ``"local"`` — checked
            against the other arguments. ``mode="cloud"`` alone
            reads the key from the ``PAGEINDEX_API_KEY`` environment variable. Always
            optional: the arguments themselves already carry the mode.
        index_model (str, optional): Local mode only — usually left out:
            with none named, flash indexing calls no model. The LLM named
            here writes node summaries and a description, and splits
            large nodes. A setting only an index model has (``index_backend``,
            ``summary_max_words``, ``summary_concurrency``,
            ``summary_reasoning_effort``, ``optimize="full"``) then uses
            the SDK default (fast and cheap). ``claude-code/<model>`` (e.g.
            ``claude-code/haiku``) indexes on your own Claude subscription
            through Claude Code, flash mode only, with backend settings
            not applying (``pip install 'pageindex[claude]'``; for your
            own use — a product serving other people needs an API key).
            There a reasoning effort must be a level Claude Code lists for
            the model (one listing none drops it), checked before any
            prompt goes out. The default ``"none"`` asks for low effort
            and turns thinking off where the model allows it; a
            ``"none"`` you pass raises. The summaries run as the agents
            of one Claude Code workflow, up to 64 at a time by default
            (``PAGEINDEX_CLAUDE_CODE_WORKFLOW`` sets how many; 0 runs
            each call in a process of its own, as do prompts over 10,000
            characters and plans without workflows, such as Pro by
            default).
        chat_model (str, optional): Your own model for the chat surfaces
            (``chat``, ``chat_completions``; a value you set also
            carries onto ``chat(protocol="messages")`` and the two
            Anthropic agent configs), exposed as ``client.chat_model`` —
            on a cloud client, setting it runs the document-QA agent in
            your process over the cloud documents (page content then
            flows through your process to your model provider). Chat
            names route through LiteLLM and mean what LiteLLM says they
            mean; bare names are OpenAI-compatible shorthand, and
            ``openai/Qwen/...`` is the form for an OpenAI-compatible
            server that itself serves slashed model ids (vLLM, TGI).
            ``chat(protocol="responses")`` and the Anthropic-native
            surfaces read the name by its routing prefix instead and
            send the rest as written — bare names are OpenAI's and
            Anthropic's own respectively — and the Anthropic-native ones
            treat the untouched stock default as no choice.
            ``claude-code/<model>`` runs the answer lane (and
            ``protocol="chat_completions"``) on your own Claude
            subscription through Claude Code, same terms as
            ``index_model``'s; ``claude_agent_config()`` carries it as the
            bare alias for your own Claude Code login, while the other
            protocol lanes and ``anthropic_runner_config()``, which drive
            an API, refuse it. Defaults to the
            SDK default (strong); reads ``None`` on a cloud client where
            the managed chat answers.
        model (str, optional): Local mode only — one model for both roles:
            sets the default for ``index_model`` and ``chat_model`` at
            once. The role-specific arguments win over it. (Also the
            0.2.8-era name for the indexing model — old configs keep
            working unchanged.)
        summary_model (str, optional): Local mode only — legacy: overrides
            the model used for node summaries and document descriptions;
            ``index_model`` covers this.
        summary_max_words (int, optional): Local flash mode only — the word
            cap each model-written node summary is asked to stay within;
            a leaf node shorter than that keeps its own text. Defaults to 150.
        summary_concurrency (int, optional): Local flash mode only — cap on
            simultaneous indexing model calls per lane: the summaries, and
            expand up to its own ceiling of 32. The lanes overlap, so up to
            cap + min(32, cap) calls run at once. Defaults to 128.
        summary_reasoning_effort (str, optional): Local flash mode only —
            the reasoning effort sent with each node-summary call, over any
            in ``index_backend`` (``"none"``, ``"low"``, ``"high"``, ...):
            a level LiteLLM's model map says the model doesn't take raises
            before any model call, as chat does (``"none"`` on gpt-5-nano
            names ``"minimal"``), a model LiteLLM doesn't know on an
            OpenAI-format API (``azure/``, or a provider LiteLLM lists as
            OpenAI-compatible, such as ``groq/``) gets it as is (a level
            LiteLLM drops even then raises too), and one it doesn't know
            elsewhere, ``openai/`` included, goes as LiteLLM takes it,
            which may drop the effort unless LiteLLM's published map knows
            the model. A global ``litellm.drop_params = True`` turns these
            checks off: LiteLLM then drops a level the model doesn't take,
            unseen. Defaults to the least
            thinking the model takes, trying ``"none"``, ``"minimal"``,
            ``"low"`` in turn (a Claude model under ``anthropic/``,
            ``bedrock/``, ``vertex_ai/``, ``azure_ai/`` or ``databricks/``:
            ``thinking`` ``disabled``, then ``between_tools``, then
            ``"low"``): a level LiteLLM would not send is skipped,
            ``"minimal"`` is tried only where LiteLLM's model map lists
            it, a model LiteLLM doesn't know on an OpenAI-format API gets
            the effort as is, and a level the server refuses (HTTP 400 or
            422) gives way to the next, then to none sent, once a prompt goes
            through a step down; the process then skips it (never on
            ``claude-code/``, whose effort is checked up front).
            ``"none"`` also raises on a model whose thinking can't be
            turned off (Claude Opus 5.5 and Fable under those routes) and
            on any ``claude-code/`` model; the default runs them at
            ``"low"``.
            Expand keeps the model's own default.
        use_embedded_toc (bool, optional): Local mode only — whether flash
            indexing consumes the PDF's embedded bookmarks when they look
            trustworthy. Defaults to True.
        optimize (str, optional): Local mode only — the flash tree
            refinement pass: ``"full"`` (merge + model expand, the
            default with an index model), ``"merge"`` (deterministic merge
            only) or ``"off"`` (the default without one).
        retrieve_model (str, optional): Legacy name for ``chat_model`` —
            same meaning everywhere, cloud clients included.
        storage_path (str or os.PathLike, optional): Local mode only —
            the older name for a folder in ``storage``.
        index_backend (dict, optional): Local mode only — connection
            overrides for the indexing lane's LLM calls. Keys are
            LiteLLM's own connection params — ``api_key``, ``api_base``,
            ``api_version``, ``aws_*``, … — passed through verbatim. A
            ``reasoning_effort`` here reaches every indexing call as
            chosen: a level LiteLLM's model map says the indexing model
            doesn't take raises before any model call, as chat does, a
            model LiteLLM doesn't know on an OpenAI-format API (``azure/``,
            or a provider LiteLLM lists as OpenAI-compatible) gets it as
            is (a level LiteLLM drops even then raises too), and one it
            doesn't know elsewhere, ``openai/`` included, goes as LiteLLM
            takes it, which may drop the effort unless its map knows the
            model. A global ``litellm.drop_params = True`` turns these
            checks off: LiteLLM then drops a level the model doesn't take,
            unseen. Where
            LiteLLM's own rule says a model takes
            ``prompt_cache_options`` (its model map's flag, else its
            GPT-5.6-on name rule) and the route's map entry, where it has
            one, prices a cache write above input, indexing sends
            ``prompt_cache_options={"mode": "explicit"}``, which writes
            nothing (OpenAI's GPT-5.6 on, direct or through gateways such
            as OpenRouter; with a ``base_model`` here, as LiteLLM prices
            that), and stops on a server that refuses it (HTTP 400 or
            422). A cache choice here wins: ``prompt_cache_options``
            (``{"mode": "implicit"}`` keeps the model's default caching,
            which pays for the writes and lets a document indexed again
            within the cache's lifetime, 30 minutes on OpenAI, read them
            back), ``prompt_cache_key`` or ``prompt_cache_retention``.
        chat_backend (dict, optional): Default connection overrides for
            the chat surfaces — a chat-side argument like ``chat_model``,
            so on a cloud client it selects own-model chat. A call's own
            ``backend`` keys win over it. The dict reaches whichever
            door runs, in that door's vocabulary (see each method) —
            ``api_key`` / ``base_url`` mean the same thing on all three.
        instructions (str, optional): Standing guidance for the answering
            agent — persona, language, format — appended after the
            managed system prompt on every chat surface, the managed
            cloud chat included, and in ``agent_instructions()`` and the
            ``*_agent_config()`` bundles. Not a chat-side spelling: it
            combines with any ``chat=`` and never selects own-model chat.
            ``chat(instructions=...)`` adds to it per call. Indexing
            has no prompt to extend.
        search (str, optional): What the agent finds the pages of a local
            document with. ``"keyword"`` is Keyword Search: it matches words, on
            this machine, for free. ``"relevance"`` is Relevance Search: the
            PageIndex API scores how likely each page is to answer, scans and
            charts included. It needs a key, from
            ``api_key`` or the ``PAGEINDEX_API_KEY`` environment variable
            (or ``.env``). ``"auto"``, the default, lets the agent pick one of the
            two for each search when there is a key, Keyword Search unless words
            would not find it; without a key it is ``"keyword"``. Relevance Search sends the API the text of the pages
            it looks at, and pictures of those that are scans or charts. None of
            it is stored there. It costs what a cloud search does, by the page.
            ``chat(search=...)`` changes it for one call. The documents themselves
            are always found with Keyword Search, on this machine, for free.
            Cloud documents are always searched with Relevance Search.
        outline (str, optional): Where the outlines of a local library's
            documents are made. ``"local"``, the default with or without a
            key, is on this machine, by Flash, and free: the headings at one
            level, as the cloud's "lite" tier finds them. ``"cloud"`` sends each PDF to
            the PageIndex API, which charges for its outline by the page, as
            ``submit_document()`` says under ``tier``. It needs a key, from
            ``api_key`` or the ``PAGEINDEX_API_KEY`` environment variable (or
            ``.env``). The document and its outline are kept in ``storage``
            only: the cloud's copies are deleted once they are. The headings
            stay as the cloud gives them, so ``use_embedded_toc`` and
            ``optimize`` do nothing to them, and the index model, when there
            is one, writes their summaries.
            ``submit_document(outline=...)`` changes it for one document.
            Cloud documents always have theirs made in the cloud.

    PageIndexCloudClient / PageIndexLocalClient pin the index side at
    construction instead of inferring it from api_key.

    Local mode differences (all documented per method): indexing is
    synchronous, only PDF, .docx and .pptx files are supported, and ``beta_headers`` and the
    deprecated retrieval API (``submit_query``, ``get_retrieval``) are
    cloud-only.
    """

    BASE_URL = "https://api.pageindex.ai"

    _pin: Optional[str] = None  # the pinned subclasses' index side
    _keyword_search = 'search="keyword"'  # how to ask for it here

    def __init__(
        self,
        api_key: Optional[str] = None,
        *,
        base_url: Optional[str] = None,
        storage: Optional[Union[str, os.PathLike[str]]] = None,
        index: Optional[Union[Mapping[str, Any], str]] = None,
        chat: Optional[Union[Mapping[str, Any], str]] = None,
        mode: Optional[str] = None,
        index_model: Optional[str] = None,
        chat_model: Optional[str] = None,
        model: Optional[str] = None,
        summary_model: Optional[str] = None,
        summary_max_words: Optional[int] = None,
        summary_concurrency: Optional[int] = None,
        summary_reasoning_effort: Optional[str] = None,
        use_embedded_toc: Optional[bool] = None,
        optimize: Optional[str] = None,
        retrieve_model: Optional[str] = None,
        storage_path: Optional[Union[str, os.PathLike[str]]] = None,
        index_backend: Optional[dict[str, Any]] = None,
        chat_backend: Optional[dict[str, Any]] = None,
        instructions: Optional[str] = None,
        search: Optional[str] = None,
        outline: Optional[Literal["local", "cloud"]] = None,
    ):
        if api_key == "":
            raise PageIndexAPIError(
                "api_key is an empty string. Pass a real PageIndex API key for "
                "cloud mode, or omit api_key entirely for local mode."
            )
        if instructions is not None and not isinstance(instructions, str):
            raise PageIndexAPIError(
                f"instructions must be a str, got {type(instructions).__name__}. "
                "Pass the guidance as text; Messages system blocks belong to "
                "chat(protocol=\"messages\", model=..., instructions=[...]) on "
                "a client with chat_model=... set.")
        self.instructions = (instructions or "").strip() or None
        # Where documents are said to be local, a key is only for searching them
        # and for outlines made in the cloud.
        self._local_key = None
        if api_key is not None and _says_local(self._pin, storage, mode, index,
                                               storage_path):
            from .cloud_api import clean_key
            self._local_key, api_key = clean_key(api_key), None
        # Each side picks one spelling — its slot, or the flat arguments.
        # ``model`` sets every role, so it claims both sides.
        index_flat: dict[str, Any] = {
            name: value for name, value in
            (("api_key", api_key),
             ("index_model", index_model),
             ("summary_model", summary_model),
             ("summary_max_words", summary_max_words),
             ("summary_concurrency", summary_concurrency),
             ("summary_reasoning_effort", summary_reasoning_effort),
             ("use_embedded_toc", use_embedded_toc),
             ("optimize", optimize),
             ("index_backend", index_backend),
             ("storage_path", storage_path), ("model", model))
            if value is not None}
        chat_flat: dict[str, Any] = {
            name: value for name, value in
            (("chat_model", chat_model),
             ("retrieve_model", retrieve_model),
             ("chat_backend", chat_backend), ("model", model))
            if value is not None}
        if model is not None and (index is not None or chat is not None):
            raise PageIndexAPIError(
                "model= sets both roles at once, so no slot can absorb "
                'it — name the model inside the slot ({"model": ...}) '
                "and use index_model= / chat_model= for a side written "
                "flat.")
        if index is not None and index_flat:
            raise PageIndexAPIError(
                "index= and the flat index-side arguments "
                f"({', '.join(sorted(index_flat))}) are two spellings of "
                "the same thing — use one or the other.")
        if chat is not None and chat_flat:
            raise PageIndexAPIError(
                "chat= and the flat chat-side arguments "
                f"({', '.join(sorted(chat_flat))}) are two spellings of "
                "the same thing — use one or the other.")
        # ``mode=`` is a cross-check, not a spelling: it combines with
        # either spelling of the index side and must agree with it. The
        # pinned classes declare the side by class; their errors name the
        # class, never a mode= the user did not write.
        declared = _declared_mode(mode, "client") or self._pin
        pinned = type(self).__name__ if self._pin else None
        stated = f'mode="{declared}"'
        folder = None
        if storage is not None:
            where, folder = _resolve_storage(storage)
            if declared not in (None, where):
                raise PageIndexAPIError(
                    f'{pinned} pins local documents. Drop storage="cloud", '
                    "or use PageIndexClient."
                    if pinned else
                    f'{stated} disagrees with storage="{os.fspath(storage)}". '
                    "Drop one of them.")
            declared, stated = where, f'storage="{os.fspath(storage)}"'
        if index is not None:
            cloud_key, index_conf = _resolve_index_slot(index)
            if declared == "local" and cloud_key is not None:
                raise PageIndexAPIError(
                    f"{pinned} pins local documents — that index= selects "
                    "cloud documents. Drop it, or use PageIndexCloudClient."
                    if pinned else
                    f"{stated} disagrees with index= — that index "
                    "selects cloud documents. Drop one of them.")
            if declared == "cloud" and cloud_key is None:
                raise PageIndexAPIError(
                    f"{pinned} pins cloud documents — that index= "
                    "configures the local store. Drop it, or use "
                    "PageIndexLocalClient."
                    if pinned else
                    f"{stated} disagrees with index= — that index "
                    "configures the local store. Drop one of them.")
            if callable(cloud_key):
                cloud_key = cloud_key()
        else:
            cloud_key = api_key
            if declared == "cloud" and cloud_key is None:
                cloud_key = _env_cloud_key(stated)
            index_conf = {name: value for name, value in index_flat.items()
                          if name != "api_key"}
        if storage is not None and "storage_path" in index_conf:
            raise PageIndexAPIError(
                "storage= and storage_path are two spellings of the same "
                "thing: use storage=.")
        if folder is not None:
            index_conf["storage_path"] = folder
        if chat is not None:
            chat_mode, chat_conf = _resolve_chat_slot(chat)
        else:
            chat_mode = "own" if chat_flat else None
            chat_conf = chat_flat
        # Every spelling lands here: strings are stripped, wrong types and
        # empty values refuse loudly — an empty chat-side value must never
        # silently select own-model chat.
        for side, slot, conf in (("index", index, index_conf),
                                 ("chat", chat, chat_conf)):
            for name, value in conf.items():
                # Slot keys are the flat names with the side prefix off.
                shown = (f'{side}["{name.removeprefix(side + "_")}"]'
                         if slot is not None else name)
                if not isinstance(value, _ARG_TYPES[name]):
                    raise PageIndexAPIError(
                        f"{shown} must be a {_ARG_TYPES[name][0].__name__}, "
                        f"got {type(value).__name__}.")
                if isinstance(value, str):
                    value = conf[name] = value.strip()
                if not value and not isinstance(value, bool):
                    raise PageIndexAPIError(
                        f"{shown} is empty — it configures nothing. Pass a "
                        "real value, or drop the argument.")
                if name == "optimize" and value not in ("full", "merge", "off"):
                    raise PageIndexAPIError(
                        f'{shown} must be "full", "merge" or "off", got {value!r}.')
                if (name in ("summary_max_words", "summary_concurrency")
                        and isinstance(value, int) and value < 1):
                    raise PageIndexAPIError(
                        f"{shown} must be a positive int, got {value!r}.")

        _check_search(search, cloud=cloud_key is not None)
        _check_outline(outline, cloud=cloud_key is not None)
        self._outline = outline
        if base_url is not None:
            if not (cloud_key or self._local_key or _env_search_key()):
                raise PageIndexAPIError(
                    "base_url is the PageIndex API's address, and this "
                    "client has no key for it: pass api_key=..., set "
                    "PAGEINDEX_API_KEY, or drop base_url.")
            if not isinstance(base_url, str):
                raise PageIndexAPIError(
                    f"base_url must be a str, got {type(base_url).__name__}.")
            base_url = base_url.strip().rstrip("/")
            if not base_url:
                raise PageIndexAPIError(
                    "base_url is empty — it configures nothing. Pass a "
                    "real value, or drop the argument.")
            self.BASE_URL = base_url
        if cloud_key is not None:
            if index_conf:
                raise PageIndexAPIError(
                    "Cloud documents are indexed by the PageIndex pipeline "
                    "— the index-side arguments "
                    f"({', '.join(sorted(index_conf))}) have nothing to "
                    "configure there; remove them. (chat_model= / chat= "
                    "stay yours: they run the chat agent in your process "
                    "with your own model.)")
            from .cloud_api import CloudAPI, clean_key
            self.api_key = clean_key(cloud_key)
            self._api = CloudAPI(self)
            if chat_mode == "own":
                from .utils import ConfigLoader
                overrides = {name: value for name, value in chat_conf.items()
                             if name in ("chat_model", "retrieve_model")
                             and value}
                loader = ConfigLoader()
                opt = loader.load(overrides or None)
                self._chat_model = opt.chat_model
                # chat="local" alone names no model: the stock default.
                self._chat_model_stock = (not overrides
                                          and not _yaml_names_chat(loader))
                self.chat_backend = chat_conf.get("chat_backend")
                _preload_litellm()
            else:
                # Managed chat: the endpoint selects its own model.
                self._chat_model = None
                self._chat_model_stock = True
                self.chat_backend = None
        else:
            if chat_mode == "managed":
                if pinned:
                    exits = (f"{pinned} pins local documents: use "
                             "PageIndexCloudClient (or PageIndexClient("
                             "api_key=...))")
                else:
                    exits = ('Go cloud (api_key=... or storage="cloud")'
                             + (f" and drop {stated}" if declared else ""))
                raise PageIndexAPIError(
                    "The managed chat needs cloud documents — it cannot "
                    f"read the local store. {exits}, or set your own chat "
                    "model instead.")
            from .utils import ConfigLoader
            overrides = {name: value for name, value in
                         {**index_conf, **chat_conf}.items()
                         if name in ("model", "index_model", "summary_model",
                                     "chat_model", "retrieve_model")
                         and value}
            loader = ConfigLoader()
            opt = loader.load(overrides or None)
            uses_model = _uses_index_model(loader, index_conf, overrides)
            self.model = self.index_model = opt.index_model if uses_model else None
            self.summary_model = opt.summary_model if uses_model else None
            self._chat_model = opt.chat_model
            self._chat_model_stock = (not (overrides.get("chat_model")
                                           or overrides.get("retrieve_model")
                                           or overrides.get("model"))
                                      and not _yaml_names_chat(loader))
            self.chat_backend = chat_conf.get("chat_backend")
            self.storage_path = index_conf.get("storage_path") or ".pageindex"
            from .local_api import LocalAPI
            self._api = LocalAPI(
                storage_path=self.storage_path,
                summary_model=self.summary_model,
                index_backend=index_conf.get("index_backend"),
                summary_max_words=index_conf.get("summary_max_words"),
                summary_concurrency=index_conf.get("summary_concurrency"),
                use_embedded_toc=index_conf.get("use_embedded_toc", True),
                optimize=index_conf.get(
                    "optimize", "full" if self.summary_model else "off"),
                summary_reasoning_effort=index_conf.get("summary_reasoning_effort"),
                search_api=self._relevance_search(search), search=search,
            )
            if outline == "cloud":
                self._outliner()  # without a key, an error here rather than at a submit
            # LiteLLM's multi-second import would otherwise land on the
            # first chat call; failures resurface there with real context.
            _preload_litellm()

    @property
    def _local_chat(self) -> bool:
        # Derived, never stored: own-model chat is exactly "a chat model
        # is configured" (None on a managed-chat client). Blank configures
        # nothing — the constructor refuses it, and assignment must agree.
        model = getattr(self, "chat_model", None)
        if isinstance(model, str):
            return bool(model.strip())
        return model is not None

    def _relevance_search(self, search: Optional[str]):
        """The API for Relevance Search in a local document, or None for Keyword Search
        alone."""
        if search == "keyword":
            return None
        key = self._library_key('search="relevance"' if search == "relevance" else None)
        from .local_api import search_api
        return search_api(key, self.BASE_URL)

    def _library_key(self, needed_by: Optional[str] = None) -> Optional[str]:
        """The key a local library asks the PageIndex API with; without one, None,
        or an error for the argument that needs it."""
        key = self._local_key or _env_search_key()
        if key is None and needed_by:
            raise PageIndexAPIError(
                f"{needed_by} needs a PageIndex API key: pass api_key=..., or "
                "set PAGEINDEX_API_KEY. Get one at "
                "https://developer.pageindex.ai/api-keys.")
        return key

    def _outliner(self):
        """What makes a local document's outline in the cloud."""
        from .page_outline import PageOutlineClient
        return PageOutlineClient(
            self._library_key('outline="cloud"'), base_url=self.BASE_URL)

    @contextmanager
    def _cloud_outline(self, tier: Optional[str], outline_structure: Optional[str],
                       timeout: float):
        """What makes a PDF's outline in the cloud, given its path, for a local document.
        On leaving, that is once the outline is kept here, the cloud's copy is deleted.
        After an error it stays, where the same PDF sent again gets it free."""
        import requests
        outliner, jobs = self._outliner(), []

        def make(pdf: str) -> dict:
            jobs.append(outliner.outline(
                pdf, tier=cast(Any, tier), outline_structure=cast(Any, outline_structure),
                format="json", timeout=timeout))
            return jobs[-1]

        yield make
        for job in jobs:
            with suppress(PageIndexAPIError, requests.RequestException):
                outliner.delete_outline(job["id"])  # else the cloud does in 7 days

    def _searching_with(self, search: str) -> "PageIndexClient":
        """This client with another ``search``, over the same documents."""
        cloud = bool(getattr(self, "api_key", None))
        _check_search(search, cloud)
        if cloud:
            return self
        client, api = copy.copy(self), cast(Any, copy.copy(self._api))
        client._api, api._search_api = api, self._relevance_search(search)
        api._search = search
        return client

    def _require_own_chat(self, lane: str) -> None:
        # The one refusal for the Responses / Messages lanes and the doors
        # behind them: shared, so the doors cannot drift from chat().
        if self._local_chat:
            return
        if not getattr(self, "api_key", None):
            raise PageIndexAPIError(
                "chat_model is empty — it configures nothing, and a local "
                "client has no managed chat to fall back to. Set "
                "chat_model=... to run the agent with your own model.")
        raise PageIndexAPIError(
            f"{lane} drives your own chat model — construct the client "
            "with chat_model=... (or a chat= model); the managed cloud chat "
            "serves the answer lane and chat(protocol=\"chat_completions\") "
            "only.")

    if not TYPE_CHECKING:
        # The protocol doors live behind chat(protocol=...); their old
        # names are the vendor SDKs' own, so an agent-written
        # client.messages(...) fails here with the way in. Runtime-only:
        # a __getattr__ the type checker can see would silence every
        # attribute typo on the client.
        def __getattr__(self, name):
            if name in ("responses", "messages"):
                raise AttributeError(
                    f"{name}() moved: call chat(protocol={name!r}, ...) "
                    "— the same protocol, engine, and envelope. Pass the "
                    "rest by keyword; its sampling and thinking fields "
                    "ride extra_body under their wire names.")
            raise AttributeError(
                f"{type(self).__name__!r} object has no attribute {name!r}")

    @property
    def chat_model(self):
        """Your own chat model; None on a managed-chat client."""
        return self._chat_model

    @chat_model.setter
    def chat_model(self, value):
        # Any assignment is a choice; only the untouched stock default
        # is not one.
        self._chat_model = value
        self._chat_model_stock = False

    @property
    def retrieve_model(self):
        """Legacy name for ``chat_model``."""
        return self.chat_model

    @retrieve_model.setter
    def retrieve_model(self, value):
        # 0.2.9 allowed assignment; keep the write path working too.
        self.chat_model = value

    # ---------- DOCUMENT SUBMISSION ----------

    def submit_document(
        self,
        file_path: Union[str, os.PathLike],
        mode: Optional[str] = None,
        beta_headers: Optional[list[str]] = None,
        folder_id: Optional[str] = None,
        metadata: Optional[dict] = None,
        wait: bool = False,
        collection_id: Optional[str] = None,
        outline_structure: Optional[Literal["flat", "hierarchical"]] = None,
        timeout: float = 1800.0,
        tier: Optional[Literal["lite", "standard", "pro"]] = None,
        path: Optional[str] = None,
        outline: Optional[Literal["local", "cloud"]] = None,
    ) -> dict[str, Any]:
        """
        Submit a document for processing. Returns {'doc_id': ..., 'name': ...}.

        Cloud: uploads the file; processing is asynchronous. Pass
        ``wait=True`` to block until the document is ready, or poll
        ``get_document(doc_id)['status']`` yourself.

        Local: indexes the document in this call and stores it under
        ``storage_path``. Defaults to Flash indexing: layout-based extraction,
        with no model. With an index model on the client, the tree is also
        refined for retrieval (a deterministic merge, then an LLM expansion
        pass) and gets node summaries and a document description.
        ``beta_headers`` is cloud-only.

        Args:
            file_path (str): Path to the file, a PDF. Local: also a Word
                (.docx) or PowerPoint (.pptx) file, with
                ``pip install 'pageindex[office]'``. It is converted to a PDF
                on this machine, and only the PDF is kept, under the file's
                own name. One that cannot be, or whose PDF would lack over 1%
                of its text, raises PageIndexAPIError (HTTP 400).
            mode (str, optional): Local: "flash", the default and only one,
                which does not go with ``outline="cloud"``.
                Cloud: None (default), the default cloud pipeline, or
                "flash".
            beta_headers (list[str], optional): Cloud-only beta feature headers.
            folder_id (str, optional): The ID of the folder (workspace) to
                put the document in, as ``path`` does by its path.
            metadata (dict, optional): Your own JSON-serializable tags for the
                document; returned in get_document responses and list_documents
                entries (both modes), and in the cloud's get_tree and get_ocr
                ones. Cloud: a metadata
                schema must apply to the folder
                (``create_metadata_schema()``); without one, a non-empty dict
                raises PageIndexAPIError (HTTP 400). A collection without
                declared fields learns them from this metadata, each key typed
                by its first value, up to 32 keys. In a collection a document
                takes at most 16 keys, names up to 64 characters and strings
                up to 512; a breach or another type raises PageIndexAPIError
                (HTTP 400). Local: metadata needs no schema, and in a
                collection follows the one it was created with; in a
                collection without one, each value is a
                string, number or boolean, of the type its other documents
                have that key in.
            wait (bool): Return only once the document is ready for use.
                Cloud: polls status until "completed" (raises on "failed" or
                after ``timeout`` seconds). Local: indexing is synchronous
                already, so this changes nothing. Leave False to submit many
                documents concurrently and poll afterwards.
            collection_id (str, optional): The ID of the collection to store
                the document in, in place of a folder: passing ``folder_id``
                too raises PageIndexAPIError (HTTP 400).
            outline_structure (str, optional): For an outline made in the
                cloud, with the default pipeline there: "flat" (the default)
                lists the headings at one level; "hierarchical" nests them,
                each with its level. For a cloud document, with it, or
                ``tier``, ``wait=True`` also waits for the outline, and
                raises PageIndexAPIError if it could not be built. A file
                that is stored already gets the outline named, which
                replaces the tree of one uploaded with ``mode="flash"``.
            timeout (float): Cloud: the seconds ``wait=True`` waits, the
                outline included. Local: those ``outline="cloud"`` waits for
                the outline. Defaults to 30 minutes.
            tier (str, optional): For an outline made in the cloud, with the
                default pipeline there: what finds the headings. "lite", flat only, reads the PDF's text
                layer with Flash and no model, at $0.50 per 1,000 pages;
                "standard" (the default), a model reading each page, at $1
                flat and $2 hierarchical; "pro", our most accurate model, at
                $3 flat and $5 hierarchical.
            path (str, optional): Where the document goes. In the library, a
                folder there is, ``"2024/Q3/"``: without the last ``/``, or
                with a name after it, PageIndexAPIError (HTTP 400). With
                ``collection_id``, the document's path in
                the collection, ``"2024/Q3/report.pdf"``, or a folder of it,
                ``"2024/Q3/"``; a collection has the folders its documents'
                paths name, so none is created first. In a folder the document
                has its file's name. A path is kept in one form however it is
                written: ``/`` between its parts, none empty, and ``.`` and
                ``..`` refused.
                A file name that is taken in its folder, or in any of the
                cloud's library, is numbered (``report_1.pdf``); a
                name written in ``path`` is not: a path another document has,
                or one that is a folder where a document is or a document
                where a folder is, raises PageIndexAPIError (HTTP 409).
            outline (str, optional): Local: where this document's outline is
                made, "local" or "cloud", in place of the client's
                ``outline``. When it was made in the cloud and the document
                could then not be kept, submitting the same PDF again within
                7 days is not charged again. One not made within ``timeout``
                is still being made in the cloud: submitted again before it is
                done, the PDF is charged twice.

        A file that is there already is not stored or charged again: the
        document it is comes back, with the ``metadata`` sent, if any, in place
        of its own, and the outline made in the cloud that is asked for, unless
        the one it has, made there, is that or of a higher tier. There is the same folder, the same ``path`` in a collection or, without a
        ``path``, anywhere in the collection: elsewhere, it is another document.

        Returns:
            dict: {'doc_id': ..., 'name': ...}. 'name' is the stored document
                name: a taken name gains a numeric suffix (name_1, name_2...)
                and a UserWarning is emitted. A name in ``path`` is the
                document's, and there is no warning.
                Older cloud servers omit 'name'.
                Cloud also returns 'status': "queued". With ``wait=True``,
                the document as ``get_document()`` gives it, with 'doc_id'
                added. Local also returns 'usage', the
                indexing model's tokens summed over every call, in the Chat
                Completions usage shape LiteLLM returns.
        """
        cloud = bool(getattr(self, "api_key", None))
        _check_outline(outline, cloud)
        placed: dict[str, Any] = {} if path is None else {"path": path}
        upload = partial(
            self._upload, os.fspath(file_path), wait, timeout, mode=mode,
            beta_headers=beta_headers, folder_id=folder_id, metadata=metadata,
            collection_id=collection_id, outline_structure=outline_structure,
            tier=tier, **placed)
        if cloud or (outline or self._outline) != "cloud":
            return upload()
        with self._cloud_outline(tier, outline_structure, timeout) as make:
            return upload(cloud_outline=make)

    def _folder_at(self, path: str, folder_id: Optional[str]) -> Optional[str]:
        """The ID of the library's folder at path, None for the library itself."""
        from .local_api import _collection_path
        if folder_id is not None:
            raise PageIndexAPIError(
                "path and folder_id both name a folder: pass one of them.",
                status_code=400)
        place = _collection_path(path, "path")
        return self._folder_id(place) if place else None

    def _folder_for_file(self, path: str, folder_id: Optional[str],
                         prefix: str) -> Optional[str]:
        """As ``_folder_at``, of the folder that ``path`` puts a file in."""
        if not str(path).rstrip().endswith(("/", "\\")):
            raise PageIndexAPIError(
                f"{prefix}: path is the folder of the library the file goes in under "
                f'its own name, and ends in "/": "{path}/". For a path in a collection, '
                "pass collection_id too.", status_code=400)
        return self._folder_at(path, folder_id)

    def _upload(self, file_path: str, wait: bool, timeout: float = 1800.0,
                *, stacklevel: int = 3, **options) -> dict[str, Any]:
        path = options.get("path")
        if path is not None and options.get("collection_id") is None:
            options["folder_id"] = self._folder_for_file(
                options.pop("path"), options.get("folder_id"), "Failed to submit document")
        result = self._api.submit_document(file_path=file_path, **options)
        # With the name in the path, the document is at the path asked.
        if str(options.get("path") or "/").rstrip().endswith(("/", "\\")):
            _warn_stored_as(file_path, result.get("name"), stacklevel + 1)
        if not wait:
            return result
        deadline = time.monotonic() + timeout
        document = self._wait_until_ready(result["doc_id"], timeout)
        if "cloud_outline" not in options and (
                options.get("outline_structure") or options.get("tier")):
            self._wait_for_outline(
                result["doc_id"], options.get("outline_structure"), timeout,
                deadline=deadline, tier=options.get("tier") or "standard")
        return {**result, **document}

    def wait_document(self, doc_id: str, timeout: float = 1800.0) -> dict[str, Any]:
        """
        Cloud-only: a local document is ready once it is submitted. Wait
        until a document is ready for use, and return it as
        ``get_document()`` does. Raises PageIndexAPIError if its processing
        failed, or is not done within ``timeout`` seconds (it goes on in the
        cloud).
        """
        self._require_cloud(
            "wait_document is cloud-only: a local document is ready once it is "
            "submitted.")
        return self._wait_until_ready(doc_id, timeout)

    def _wait_until_ready(self, doc_id: str, timeout: float = 1800.0) -> dict[str, Any]:
        import requests
        interval = 2.0
        deadline = time.monotonic() + timeout
        poll_failures = 0
        while True:
            try:
                document = self.get_document(doc_id)
                status = document.get("status")
                poll_failures = 0
            except (PageIndexAPIError, requests.RequestException) as exc:
                if getattr(exc, "status_code", None) in (401, 403, 404):
                    raise  # a definite answer, not a poll failure
                # Tolerate transient poll failures; a 30-minute wait should
                # not die on one 502 or dropped connection.
                poll_failures += 1
                if poll_failures >= 3:
                    raise PageIndexAPIError(
                        f"Could not poll document status (doc_id: {doc_id}): "
                        f"{exc}. Processing continues in the cloud — poll "
                        "get_document(doc_id) for status.",
                        status_code=getattr(exc, "status_code", None),
                    ) from exc
                status = None
            if status == "completed":
                return document
            if status == "failed":
                raise PageIndexAPIError(
                    f"Document processing failed (doc_id: {doc_id})."
                )
            if time.monotonic() >= deadline:
                raise PageIndexAPIError(
                    f"Timed out after {int(timeout)}s waiting for document "
                    f"processing (doc_id: {doc_id}, last status: {status}). "
                    "Processing continues in the cloud — poll "
                    "get_document(doc_id) for status."
                )
            time.sleep(interval)
            interval = min(interval * 1.5, 15.0)

    # ---------- OCR FUNCTIONALITY ----------

    def get_ocr(self, doc_id: str, format: str = "page") -> dict[str, Any]:
        """
        Cloud-only: ``get_page_content()`` gives a local document's text.
        Get OCR status and results.

        Args:
            doc_id (str): Document ID.
            format (str): 'page' for page-based results, 'node' for node-based
                results, or 'raw' for concatenated markdown.

        Returns:
            dict: {'doc_id', 'status', 'retrieval_ready', 'result', ...}.
            With 'page', result entries are {'page', 'text', ...}; with
            'node', {'title', 'level', 'page', 'text'}. Their earlier keys
            'page_index' and 'markdown' still read, with a
            DeprecationWarning.
        """
        self._require_cloud(
            "get_ocr is cloud-only: get_page_content() gives a local document's "
            "text.")
        return self._ocr(doc_id, format)

    def _ocr(self, doc_id: str, format: str = "page") -> dict[str, Any]:
        result = self._api.get_ocr(doc_id=doc_id, format=format)
        if isinstance(result.get("result"), list):
            result["result"] = [
                _PageEntry({_EARLIER_PAGE_KEYS.get(key, key): value
                            for key, value in entry.items()})
                for entry in result["result"]]
        return result

    def get_page_content(
        self, doc_id: str, pages: Union[str, int, tuple[int, int]],
    ) -> list[dict[str, Any]]:
        """
        Get text content of specific pages.

        Args:
            doc_id (str): Document ID.
            pages (str | int | tuple): Page specifier — '5-7', '3,8', '12',
                (5, 7) or 12.

        Returns:
            list: The pages asked for that the document has, each
            {'page', 'text', ...}. No OCR model runs locally: a local
            document's text is that in its PDF, and a scanned page has none.
        """
        wanted = set(_parse_pages(pages))
        result = self._ocr(doc_id)
        all_pages = result["result"]
        if all_pages is None:
            raise PageIndexAPIError(
                f"Document '{doc_id}' is not ready "
                f"(status: {result.get('status', 'unknown')})"
            )
        return [p for p in all_pages if p["page"] in wanted]

    def get_block(self, doc_id: str, block_id: str) -> dict[str, Any]:
        """
        One layout block of a cloud document — the page, bounding box, type
        and content behind a ``block_id`` from page content or a
        block-level citation. Cloud-only: local page content has no
        blocks, so local mode raises PageIndexAPIError.

        Args:
            doc_id (str): Document ID.
            block_id (str): Block ID as page content and citations carry
                it, e.g. ``"p3_text_5"``.

        Returns:
            dict: The block as the API returns it: {'doc_id', 'page',
            'block_id', 'bbox', 'block_type', ...}. ``bbox`` is
            ``[x0, y0, x1, y1]`` in thousandths of the page's width and
            height (0-1000), origin top-left. PageIndexAPIError with
            ``status_code == 404`` when the document or the block does not
            exist.
        """
        return self._require_cloud(
            "get_block is cloud-only — local page content has no layout "
            "blocks. Create the client with an api_key to look up blocks."
        ).get_block(doc_id=doc_id, block_id=block_id)

    def page_image_url(self, doc_id: str, page: int) -> str:
        """
        A short-lived URL to one page, rendered as a JPEG. Cloud-only: a
        local page has no URL, and ``get_page_image()`` gives its bytes.

        Args:
            doc_id (str): Document ID.
            page (int): 1-based page number.

        Returns:
            str: The URL. Fetch the bytes with ``requests.get(url).content``,
            or pass it to a vision model that takes image URLs.
        """
        return self._require_cloud(
            "page_image_url is cloud-only: a local page has no URL. "
            "get_page_image() gives its bytes."
        ).page_image_url(doc_id=doc_id, page=page)

    def get_page_image(self, doc_id: str, page: int,
                       box: Optional[Sequence[float]] = None) -> bytes:
        """
        One page as JPEG bytes: the image itself, where ``page_image_url()``
        gives a link to it, as this method did in versions before 0.9.0. With
        ``box``, only that part of the page, drawn sharper, to read small
        print.

            crop = client.get_page_image(doc_id, 12, box=(0.1, 0.4, 0.9, 0.7))

        Args:
            doc_id (str): Document ID.
            page (int): 1-based page number.
            box (sequence of 4 floats, optional): (x0, y0, x1, y1) as
                fractions of the page's width and height from its top left,
                each from 0 to 1, with x0 < x1 and y0 < y1. Any other box
                raises PageIndexAPIError (HTTP 422).

        Returns:
            bytes: The JPEG.
        """
        return self._api.get_page_image(doc_id=doc_id, page=page, box=box)

    def page_image(self, doc_id: str, page: int,
                   box: Optional[Sequence[float]] = None) -> bytes:
        """Deprecated: the earlier name of ``get_page_image()``."""
        warnings.warn(
            "page_image() is now get_page_image(); "
            "page_image() will be removed in a future release.",
            DeprecationWarning, stacklevel=2)
        return self.get_page_image(doc_id, page, box)

    def get_document_image(self, doc_id: str, img_id: str) -> str:
        """
        A short-lived URL to an image OCR extracted from the document.
        Cloud-only: local mode stores no images.

        Args:
            doc_id (str): Document ID.
            img_id (str): Image ID as page content carries it,
                e.g. ``"img-7.jpeg"``.

        Returns:
            str: The URL, as ``page_image_url`` returns one.
        """
        return self._require_cloud(
            "get_document_image is cloud-only — local mode has no embedded "
            "image storage. Create the client with an api_key."
        ).get_document_image(doc_id=doc_id, img_id=img_id)

    # ---------- TREE GENERATION ----------

    def get_tree(self, doc_id: str, node_summary: bool = False,
                 include_text: bool = True) -> dict[str, Any]:
        """
        Cloud-only: ``get_outline()`` gives a local document's headings, and
        ``get_page_content()`` its text. Get tree generation status and results.

        Args:
            doc_id (str): Document ID.
            node_summary (bool): Include node summaries in the tree.
            include_text (bool): Include node text (default True).
                False is useful for structure-only views (saves tokens).

        Returns:
            dict: {'doc_id', 'status', 'retrieval_ready', 'result', ...} where
            result nodes are {'title', 'node_id', 'start_index', 'end_index',
            ('summary',) ('text',) 'nodes'}. Each node's summary
            describes its own pages start_index..end_index; its text is the
            part no child holds, though a parent's may share the page its
            first child starts on. A cloud document that has no outline, as
            one uploaded with ``PageSearchClient`` or ``PageExtractClient``,
            raises PageIndexAPIError: ``build_outline()`` builds it.
        """
        api = self._require_cloud(
            "get_tree is cloud-only: get_outline() gives a local document's headings, "
            "and get_page_content() its text.")
        tree = api.get_tree(doc_id=doc_id, node_summary=node_summary,
                            include_text=include_text)
        if not tree.get("result") and tree.get("index_status") == "skipped":
            raise PageIndexAPIError(
                f"Document '{doc_id}' has no outline (index_status: skipped). "
                "Build one with build_outline(doc_id).")
        if tree.get("result"):
            from .utils import _subtree, remove_fields, unify_tree
            page_count = None
            if any("end_index" not in node for node in _subtree(tree["result"])):
                page_count = api.get_document(doc_id).get("pageNum")
            tree["result"] = unify_tree(tree["result"], page_count)
            if not include_text:
                tree["result"] = remove_fields(tree["result"], fields=["text"])
        return tree

    def get_document_structure(self, doc_id: str) -> list[dict[str, Any]]:
        """
        Cloud-only: ``get_outline()`` gives a local document's headings.
        Get the document's tree structure without text — summaries included.

        Returns:
            list: Tree nodes with titles, page ranges, and summaries.
        """
        self._require_cloud(
            "get_document_structure is cloud-only: get_outline() gives a local "
            "document's headings.")
        return self.get_tree(doc_id, node_summary=True, include_text=False)["result"]

    def build_outline(
        self, doc_id: str,
        outline_structure: Optional[Literal["flat", "hierarchical"]] = None,
        wait: bool = True, timeout: float = 1800.0,
        tier: Optional[Literal["lite", "standard", "pro"]] = None,
        format: Literal["json", "text"] = "text",
    ) -> dict[str, Any]:
        """
        Cloud-only: a local document gets another outline when its PDF is
        submitted again with ``outline="cloud"``, to the same place. Build a
        document's outline; ``get_outline()`` and
        ``get_tree()`` then return it. Without ``outline_structure`` and ``tier``, a
        document that has none, as one uploaded for Page Search, Page
        Extract, Page Classify or Page Split, gets a flat standard one, and
        any other is left as it is. With either, the document's outline is
        made the one named, flat and standard where unnamed. An outline the
        document has, or one of a higher tier, is free, a hierarchical one
        serving as the flat one; any other is built and replaces the
        outline the document has. It costs its price less what the document
        paid for that outline when it serves in that one's place, as pro
        flat does for standard flat ($2 per 1,000 pages), and its full price
        when not, as pro flat over standard hierarchical ($3). A document
        uploaded with ``mode="flash"`` has no outline: the one named
        replaces its tree.

        Args:
            doc_id (str): Document ID. One still processing, and one whose
                other outline is being built, raise PageIndexAPIError (HTTP
                409).
            outline_structure (str, optional): "flat" lists the headings at
                one level; "hierarchical" nests them, each with its level.
            wait (bool): Return the outline once it is built (default), up to
                ``timeout`` seconds; raises PageIndexAPIError if it could not
                be built or is not done in time (it goes on in the cloud).
                False returns at once: ``wait_outline()`` waits later, given
                the same ``outline_structure`` and ``tier``.
            timeout (float): Seconds to wait. Defaults to 30 minutes.
            tier (str, optional): What finds the headings. "lite", flat only,
                reads the PDF's text layer with Flash and no model, at $0.50
                per 1,000 pages; "standard", a model reading each page, at $1
                flat and $2 hierarchical; "pro", our most accurate model, at
                $3 flat and $5 hierarchical.
            format (str): With ``wait``, the outline's format, as in
                ``get_outline()``: "text" (the default) or "json".

        Returns:
            dict: With ``wait``, the outline as ``wait_outline()`` gives it;
            without, {'doc_id', 'index_status'}, 'index_status' being
            "queued", "processing" or "completed". Both carry 'usage', what
            the build costs, for a caller who pays in credits.
        """
        _known_format(format)
        api = self._require_cloud(
            "build_outline is cloud-only: to give a local document another outline, "
            'submit its PDF again with outline="cloud", to the same place.')
        built = api.build_outline(doc_id, outline_structure, tier)
        if not wait:
            return built
        read = self._wait_for_outline(
            doc_id, outline_structure, timeout, built["index_status"],
            tier=tier or ("standard" if outline_structure else None), format=format)
        if "usage" in built:
            read["usage"] = built["usage"]
        return read

    def build_outline_index(self, doc_id: str, wait: bool = True,
                            timeout: float = 1800.0) -> dict[str, Any]:
        """Cloud-only. Deprecated: the earlier name of ``build_outline()``."""
        self._require_cloud("build_outline_index is cloud-only: use build_outline().")
        warnings.warn(
            "build_outline_index() is now build_outline(); "
            "build_outline_index() will be removed in a future release.",
            DeprecationWarning, stacklevel=2)
        return self.build_outline(doc_id, wait=wait, timeout=timeout)

    def get_outline(
        self, doc_id: str, format: Literal["json", "text"] = "text",
        outline_structure: Optional[Literal["flat", "hierarchical"]] = None,
    ) -> dict[str, Any]:
        """
        Get a document's outline: its headings, in reading order. A local
        document's is its tree's headings.

        Args:
            doc_id (str): Document ID.
            format (str): "text" (the default) gives the headings as lines
                of text, about half the tokens of the list, to give an LLM:
                a flat outline a line a page, as "p.5 Our Markets|Data
                Center", any other a line a heading, four spaces of indent a
                level below 1 and its page after it, as "Our Company p.4".
                "json" gives them as a list.
            outline_structure (str, optional): The outline to give, in place
                of the document's own: "flat" lists the headings at one
                level, a hierarchical outline serving as the flat one;
                "hierarchical" nests them, each with its level, and raises
                PageIndexAPIError for a document whose outline is flat:
                ``build_outline(doc_id, "hierarchical")`` builds it.

        Returns:
            dict: {'doc_id', 'status', 'index_status', 'outline_structure',
            'tier', 'result', ...}. 'result' is {'pages', 'outline'}: the
            page count and the headings, one string, or with format="json"
            a list, each {'title', 'level', 'page'}, without 'level' when
            'outline_structure' is "flat". 'outline_structure' is "flat",
            "hierarchical", or None for a cloud tree that is no outline.
            A local document's is "flat" unless the cloud made it
            hierarchical, the index model split a long section, or an
            earlier release made it. 'tier' is "lite",
            "standard" or "pro", or None for a tree that is no outline and
            for one made on this machine.
            While an outline is being built, 'index_status' is "queued" or
            "processing". A document that has no outline raises
            PageIndexAPIError: ``build_outline()`` builds it.
        """
        _known_format(format)
        if outline_structure not in (None, "flat", "hierarchical"):
            raise PageIndexAPIError(
                'outline_structure must be "flat" or "hierarchical", not '
                f"{outline_structure!r}.")
        read = self._api.get_outline(doc_id, "json" if outline_structure else format)
        if not read.get("result") and read.get("index_status") == "skipped":
            raise PageIndexAPIError(
                f"Document '{doc_id}' has no outline (index_status: skipped). "
                "Build one with build_outline(doc_id).")
        if outline_structure and read.get("result"):
            from .utils import outline_text
            if outline_structure == "hierarchical" and read.get("outline_structure") == "flat":
                raise PageIndexAPIError(
                    f"Document '{doc_id}' has a flat outline. "
                    + ('Build the hierarchical one with build_outline(doc_id, '
                       '"hierarchical").' if getattr(self, "api_key", None) else
                       'For a hierarchical one, submit its PDF again with outline="cloud" '
                       'and outline_structure="hierarchical", to the same place.'))
            outline = read["result"]["outline"]
            if outline_structure == "flat":
                outline = [{"title": h["title"], "page": h["page"]} for h in outline]
            read["outline_structure"] = outline_structure
            read["result"]["outline"] = (
                outline_text(outline, flat=outline_structure == "flat")
                if format == "text" else outline)
        return read

    def wait_outline(
        self, doc_id: str, timeout: float = 1800.0,
        outline_structure: Optional[Literal["flat", "hierarchical"]] = None,
        tier: Optional[Literal["lite", "standard", "pro"]] = None,
        format: Literal["json", "text"] = "text",
    ) -> dict[str, Any]:
        """
        Wait until a cloud document's outline is built, and return it as
        ``get_outline()`` does, in ``format``. Raises PageIndexAPIError if it could not be
        built, if the document has no outline and none is being built, or if
        it is not done within ``timeout`` seconds (it goes on in the cloud).
        A document whose new outline could not be built keeps the one it had:
        given the ``outline_structure`` and ``tier`` asked of
        ``build_outline()``, that raises too. Cloud-only: local mode raises
        PageIndexAPIError.
        """
        self._require_cloud(
            "wait_outline is cloud-only — a local document's outline is "
            "ready once it is submitted: get_outline() returns it.")
        read = self.get_outline(doc_id, format)
        return self._wait_for_outline(
            doc_id, outline_structure, timeout, read["index_status"],
            tier=tier or ("standard" if outline_structure else None), read=read,
            format=format)

    def _wait_for_outline(self, doc_id: str, outline_structure: Optional[str],
                          timeout: float,
                          index_status: Optional[str] = None,
                          deadline: Optional[float] = None,
                          tier: Optional[str] = None,
                          read: Optional[dict[str, Any]] = None,
                          format: str = "json") -> dict[str, Any]:
        import requests
        api = self._require_cloud("An outline is cloud-only.")
        if index_status is None:
            read = api.get_outline(doc_id, format)
            index_status = read["index_status"]
        if deadline is None:
            deadline = time.monotonic() + timeout
        poll_failures = 0
        started = time.monotonic()
        while index_status in ("queued", "processing"):
            if time.monotonic() >= deadline:
                raise PageIndexAPIError(
                    f"Timed out after {int(timeout)}s waiting for the outline "
                    f"(doc_id: {doc_id}, index_status: {index_status}). It "
                    "goes on being built in the cloud — read "
                    "get_outline(doc_id)['index_status'].")
            time.sleep(_read_gap(started))
            try:
                read = api.get_outline(doc_id, format)
                poll_failures = 0
            except (PageIndexAPIError, requests.RequestException) as exc:
                status = getattr(exc, "status_code", None)
                if status in (401, 403, 404):
                    raise
                poll_failures += 1
                if poll_failures < 3:
                    continue
                raise PageIndexAPIError(
                    f"Could not read the outline (doc_id: {doc_id}): {exc}. "
                    "It goes on being built in the cloud — read "
                    "get_outline(doc_id)['index_status'].",
                    status_code=status) from exc
            index_status = read["index_status"]
        if index_status != "completed":
            raise PageIndexAPIError(
                f"The outline could not be built (doc_id: {doc_id}, "
                f"index_status: {index_status}).")
        read = read or api.get_outline(doc_id, format)
        if not _serves(read, tier, outline_structure):
            named = " ".join(filter(None, (tier, outline_structure)))
            raise PageIndexAPIError(
                f"The {named} outline could not be built "
                f"(doc_id: {doc_id}); the document keeps the outline it "
                "had.")
        return read

    def is_retrieval_ready(self, doc_id: str) -> bool:
        """
        Cloud-only: a local document is ready once it is submitted. Check if
        a document is ready for retrieval. API errors (including a
        missing document) are reported as False; transport errors (connection
        failures, timeouts) propagate.
        """
        api = self._require_cloud(
            "is_retrieval_ready is cloud-only: a local document is ready once it is "
            "submitted.")
        try:
            result = api.get_tree(doc_id)
            return result.get("retrieval_ready", False)
        except PageIndexAPIError:
            return False

    # ---------- RETRIEVAL (cloud-only, deprecated) ----------

    def submit_query(self, doc_id: str, query: str, thinking: bool = False) -> dict[str, Any]:
        """
        Submit a retrieval query for a document. Returns {'retrieval_id': ...}.

        Cloud-only: the cloud API marks this endpoint deprecated in favor of
        chat completions, so local mode does not implement it — raises
        PageIndexAPIError. Use ``chat()`` instead.
        """
        return self._require_cloud(
            "submit_query is cloud-only — the retrieval API is deprecated in "
            "favor of chat completions; use chat() instead."
        ).submit_query(doc_id=doc_id, query=query, thinking=thinking)

    def get_retrieval(self, retrieval_id: str) -> dict[str, Any]:
        """
        Get retrieval status and results for a submitted query.

        Cloud-only: the cloud API marks this endpoint deprecated in favor of
        chat completions, so local mode does not implement it — raises
        PageIndexAPIError. Use ``chat()`` instead.
        """
        return self._require_cloud(
            "get_retrieval is cloud-only — the retrieval API is deprecated in "
            "favor of chat completions; use chat() instead."
        ).get_retrieval(retrieval_id=retrieval_id)

    # ---------- CHAT ----------

    # stream and protocol pick the return type: the docstring's `.events`
    # usage and the protocol envelopes must type-check for py.typed
    # consumers
    @overload
    def chat(
        self,
        messages: Union[str, list[dict[str, Any]]],
        *,
        doc_id: Optional[Union[str, list[str]]] = None,
        stream: Literal[False] = False,
        model: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        show_process: Union[bool, Mapping[str, Any], None] = None,
        folder_id: Optional[str] = None,
        collection_id: Optional[str] = None,
        path: Optional[str] = None,
        search: Optional[str] = None,
        protocol: None = None,
        instructions: Optional[Union[str, list[dict[str, Any]]]] = None,
        citations: Union[bool, str] = False,
        max_turns: Optional[int] = None,
        backend: Optional[dict[str, Any]] = None,
        extra_headers: Optional[dict[str, str]] = None,
        extra_body: Optional[dict[str, Any]] = None,
    ) -> str: ...

    @overload
    def chat(
        self,
        messages: Union[str, list[dict[str, Any]]],
        *,
        doc_id: Optional[Union[str, list[str]]] = None,
        stream: Literal[True],
        model: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        show_process: Union[bool, Mapping[str, Any], None] = None,
        folder_id: Optional[str] = None,
        collection_id: Optional[str] = None,
        path: Optional[str] = None,
        search: Optional[str] = None,
        protocol: None = None,
        instructions: Optional[Union[str, list[dict[str, Any]]]] = None,
        citations: Union[bool, str] = False,
        max_turns: Optional[int] = None,
        backend: Optional[dict[str, Any]] = None,
        extra_headers: Optional[dict[str, str]] = None,
        extra_body: Optional[dict[str, Any]] = None,
    ) -> ChatStream: ...

    @overload
    def chat(
        self,
        messages: Union[str, list[dict[str, Any]]],
        *,
        doc_id: Optional[Union[str, list[str]]] = None,
        stream: Literal[False] = False,
        model: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        show_process: Union[bool, Mapping[str, Any], None] = None,
        folder_id: Optional[str] = None,
        collection_id: Optional[str] = None,
        path: Optional[str] = None,
        search: Optional[str] = None,
        protocol: Literal["chat_completions", "responses", "messages"],
        instructions: Optional[Union[str, list[dict[str, Any]]]] = None,
        citations: Union[bool, str] = False,
        max_turns: Optional[int] = None,
        backend: Optional[dict[str, Any]] = None,
        extra_headers: Optional[dict[str, str]] = None,
        extra_body: Optional[dict[str, Any]] = None,
    ) -> ChatObject: ...

    @overload
    def chat(
        self,
        messages: Union[str, list[dict[str, Any]]],
        *,
        doc_id: Optional[Union[str, list[str]]] = None,
        stream: Literal[True],
        model: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        show_process: Union[bool, Mapping[str, Any], None] = None,
        folder_id: Optional[str] = None,
        collection_id: Optional[str] = None,
        path: Optional[str] = None,
        search: Optional[str] = None,
        protocol: Literal["chat_completions", "responses"],
        instructions: Optional[Union[str, list[dict[str, Any]]]] = None,
        citations: Union[bool, str] = False,
        max_turns: Optional[int] = None,
        backend: Optional[dict[str, Any]] = None,
        extra_headers: Optional[dict[str, str]] = None,
        extra_body: Optional[dict[str, Any]] = None,
    ) -> Iterator[ChatObject]: ...

    @overload
    def chat(
        self,
        messages: Union[str, list[dict[str, Any]]],
        *,
        doc_id: Optional[Union[str, list[str]]] = None,
        stream: Literal[True],
        model: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        show_process: Union[bool, Mapping[str, Any], None] = None,
        folder_id: Optional[str] = None,
        collection_id: Optional[str] = None,
        path: Optional[str] = None,
        search: Optional[str] = None,
        protocol: Literal["messages"],
        instructions: Optional[Union[str, list[dict[str, Any]]]] = None,
        citations: Union[bool, str] = False,
        max_turns: Optional[int] = None,
        backend: Optional[dict[str, Any]] = None,
        extra_headers: Optional[dict[str, str]] = None,
        extra_body: Optional[dict[str, Any]] = None,
    ) -> MessagesStream: ...

    @overload
    def chat(
        self,
        messages: Union[str, list[dict[str, Any]]],
        *,
        doc_id: Optional[Union[str, list[str]]] = None,
        stream: bool = False,
        model: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        show_process: Union[bool, Mapping[str, Any], None] = None,
        folder_id: Optional[str] = None,
        collection_id: Optional[str] = None,
        path: Optional[str] = None,
        search: Optional[str] = None,
        protocol: None = None,
        instructions: Optional[Union[str, list[dict[str, Any]]]] = None,
        citations: Union[bool, str] = False,
        max_turns: Optional[int] = None,
        backend: Optional[dict[str, Any]] = None,
        extra_headers: Optional[dict[str, str]] = None,
        extra_body: Optional[dict[str, Any]] = None,
    ) -> Union[str, ChatStream]: ...

    @overload
    def chat(
        self,
        messages: Union[str, list[dict[str, Any]]],
        *,
        doc_id: Optional[Union[str, list[str]]] = None,
        stream: bool = False,
        model: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        show_process: Union[bool, Mapping[str, Any], None] = None,
        folder_id: Optional[str] = None,
        collection_id: Optional[str] = None,
        path: Optional[str] = None,
        search: Optional[str] = None,
        protocol: Optional[Literal["chat_completions", "responses",
                                   "messages"]] = None,
        instructions: Optional[Union[str, list[dict[str, Any]]]] = None,
        citations: Union[bool, str] = False,
        max_turns: Optional[int] = None,
        backend: Optional[dict[str, Any]] = None,
        extra_headers: Optional[dict[str, str]] = None,
        extra_body: Optional[dict[str, Any]] = None,
    ) -> Union[str, ChatStream, ChatObject, Iterator[Any]]: ...

    def chat(
        self,
        messages: Union[str, list[dict[str, Any]]],
        *,
        doc_id: Optional[Union[str, list[str]]] = None,
        stream: bool = False,
        model: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        show_process: Union[bool, Mapping[str, Any], None] = None,
        folder_id: Optional[str] = None,
        collection_id: Optional[str] = None,
        path: Optional[str] = None,
        search: Optional[str] = None,
        protocol: Optional[Literal["chat_completions", "responses",
                                   "messages"]] = None,
        instructions: Optional[Union[str, list[dict[str, Any]]]] = None,
        citations: Union[bool, str] = False,
        max_turns: Optional[int] = None,
        backend: Optional[dict[str, Any]] = None,
        extra_headers: Optional[dict[str, str]] = None,
        extra_body: Optional[dict[str, Any]] = None,
    ) -> Union[str, ChatStream, ChatObject, Iterator[Any]]:
        """
        Ask a question about your documents.

        The answer lane (no ``protocol``): thin sugar over the same engine
        as ``chat_completions()`` in every mode — same wire, minus the
        envelope. Returns the answer string (a ``ChatStream`` when
        streaming). Multi-turn: keep your own role/content list of the
        visible conversation (append each answer as an assistant message;
        join a stream into one only with ``show_process=False``) and pass
        it back.

        The protocol lanes: ``protocol="chat_completions"`` is the answer
        lane's own engine with its envelope kept — the Chat Completions
        response (``choices``/``usage``), or its chunk dicts when
        streaming; it is the one protocol the managed cloud chat serves
        too. With an API chat model it adds ``messages`` (on the closing
        usage chunk when streaming): the call's new Chat Completions
        messages — assistant tool calls, tool results, the answer — to
        append as they are, ``history += r["messages"]``. Each assistant
        message names its LiteLLM route as ``model`` (``openai/gpt-6-luna``
        where the response says ``gpt-6-luna``); keep it when storing the
        history: a message's reasoning goes back only to the model it
        names.
        ``protocol="responses"`` / ``"messages"``: own-model chat
        driven natively over the OpenAI Responses API or Anthropic's
        Messages API. Input and output are that protocol's own shapes —
        the history may carry its transcript (Responses items, or
        Messages content blocks with prior tool_use/tool_result
        round-trips), and the return is its response envelope, streaming
        its native events. A round-tripped ``messages`` transcript
        continues the agent's memory and the provider's cached prefix:
        follow-ups re-read the run instead of redoing the tool work. The
        protocol is declared, never inferred from the model name. Keep
        ``doc_id`` and ``protocol`` constant across a conversation's
        calls.

        A ``claude-code/`` chat model runs Claude Code, not LiteLLM (see
        the constructor's ``chat_model``): ``backend``, ``extra_headers``
        and ``extra_body`` are refused, a configured ``chat_backend``
        doesn't apply, and ``reasoning_effort`` must be a level Claude
        Code lists for the model.

        Args:
            messages: A question string, or the conversation history —
                role/content messages on every lane. With your own chat
                model, ``system`` rows join the managed prompt on the
                answer lane and ``protocol="chat_completions"``, wherever
                they sit (the managed endpoint forwards them verbatim);
                the other protocol lanes pass rows to the wire as they
                are (use ``instructions`` for persona there). Responses
                and Messages also accept their native transcript items
                or content blocks; with an API chat model, the answer lane
                and Chat Completions also take Chat Completions tool
                history (assistant ``tool_calls``, ``tool`` rows), as
                ``messages`` returns it. A ``claude-code/`` model takes
                text only.
            doc_id: Document ID or list of IDs the conversation targets.
                Keep it identical across a conversation's calls. Local
                documents: also enforced at the tool layer, not just
                prompted. Cloud documents: prompted, not enforced, on the
                managed chat too (its tools reach every document the
                api_key can); own-model chat opens with the document's
                metadata as each call fetches it. If that changes
                mid-conversation (status, metadata, folder), Claude
                models that bind thinking to the conversation reject the
                earlier thinking with a 400 on accounts that enforce it:
                start a new conversation.
            folder_id: Folder ID to steer discovery toward that folder's
                documents. Prompted like ``doc_id``: the managed chat
                steers with its own prompt; own-model chat leads the
                conversation with the folder's targeting text
                (``folder_context``), ahead of the document block.
                ``"root"`` is the whole library.
                Keep it identical across a conversation's calls.
            collection_id: Collection ID to keep discovery in that
                collection's documents. Own-model chat only: the
                conversation opens with the collection's name and
                description, and the tools read this one. Local: without it
                they read the collection ``doc_id`` is in, or the default
                one, of the documents submitted without a collection.
                Not with ``doc_id`` or ``folder_id``. Keep it identical
                across a conversation's calls.
            path: The path of a folder, ``"2024/Q3"``, to steer discovery
                toward its documents, those in its sub-folders too: a folder
                of the library, in place of ``folder_id``, or of the
                collection ``collection_id`` names.
            search: ``"auto"``, ``"keyword"`` or ``"relevance"`` — what this call
                searches with, in place of the client's ``search``.
            stream: Answer lane: return a ``ChatStream`` — iterate it for
                the answer as text chunks as they are produced
                (``show_process`` is on by default, so the run's process
                arrives woven in; ``show_process=False`` gives the bare
                answer), or read its ``.events`` property instead for the
                run as typed event dicts — thinking/answer deltas, each
                tool call and its full result (own-model chat only; never
                clipped). One run serves one view. Protocol lanes: the
                protocol's own event stream.
            model: Own-model chat only — backend model name (defaults
                to ``chat_model``). ``protocol="responses"`` /
                ``"messages"`` send it as written after its routing
                prefix (``openai/``, ``litellm/``; ``anthropic/``,
                ``bedrock/``, …), so
                a gateway's own ids work with ``backend``.
                ``protocol="messages"`` takes a Claude model (or a
                gateway's) — a ``chat_model`` you set carries over; the
                stock default is never sent.
            reasoning_effort: Own-model chat only — how hard the model
                thinks (``"low"`` / ``"medium"`` / ``"high"``; what a
                backend accepts is its own). Each lane sends its native
                spelling: LiteLLM's ``reasoning_effort``, Responses
                ``reasoning.effort``, Messages ``output_config.effort``.
                ``"none"`` turns a Claude model's thinking off with its own
                switch, on Messages and through LiteLLM to Anthropic,
                Bedrock, Vertex, Foundry or Databricks (Sonnet 5.5's still
                thinks between tool calls), and raises on one that can't
                (Opus 5.5, Fable) and on any ``claude-code/`` model.
                Unset sends nothing — the model's default applies.
            show_process: Answer lane, streamed chat — weave the run into
                the text stream for display: thinking flows as
                "[thinking] " sections, each tool call as a "[tool_call]
                name arguments" line with its "[tool_result]" line, and
                the answer unlabeled. **On by default**, weaving what the mode
                serves: the in-process agent's full run; on a managed
                client, the tool calls the endpoint streams (its wire
                carries no thinking and no tool results). Pass ``False``
                for the bare answer stream — do that before appending a
                streamed answer to the conversation history.
                ``True`` shows everything; a dict (typed as
                ``pageindex.ChatProcessOptions``) selects the parts —
                ``thinking`` / ``tool_call`` / ``tool_result``, bools
                defaulting on — and sets ``max_chars``, the per-line
                summary cap in characters (default 200). Omitted keys
                keep their defaults, so ``{"thinking": False}`` hides
                only thinking and ``{}`` equals ``True``.
                Thinking appears when the backend streams it
                (e.g. Claude models with ``reasoning_effort``; OpenAI
                models expose none on the chat protocol). The labels are
                not a parse format, and a process stream must not be
                appended back as conversation history — for the
                machine-readable process use ``.events``, or the
                Responses / Messages lane's transcript. A protocol lane
                returns its own shape, so ``show_process`` is an error
                there.
            protocol: ``None`` for the answer lane, or
                ``"chat_completions"`` / ``"responses"`` / ``"messages"``
                — the wire protocol, engine, and input/output shapes of
                this call. Own-model chat only, except
                ``"chat_completions"``, which the managed chat serves too.
            instructions: Persona or extra guidance for this call,
                appended after the managed system prompt (which stays: it
                carries the tool guidance) and the client's own
                ``instructions``. A string on every lane; with
                ``protocol="messages"`` also a list of
                Messages system blocks. On the answer lane and
                ``protocol="chat_completions"`` it precedes any ``system``
                rows in the history; the managed cloud chat receives them
                all as its one leading system message.
            citations: Own-model chat: cite every claim in a format the
                PageIndex MCP server's ``cited_answer`` prompt serves.
                ``"page"`` writes the ``<cite doc="…" page="…"/>``
                tags PageIndex chat writes, ``block="…"`` added where the
                cloud document has blocks; ``"box"`` adds
                ``box="x0,y0,x1,y1"`` to a tag with no block, the part of
                the page as fractions of its width and height from the top
                left, and has the model look at each page it cites (a box
                on a page whose picture the call's tools never attached is
                dropped, leaving the page citation);
                ``"markdown"`` writes ``[doc, p. N]``. ``True`` is
                ``"box"``, or ``"page"`` where the documents are local and
                the model takes no pictures. ``"cite"`` and
                ``"cite_with_boxes"``, the earlier names of ``"page"``
                and ``"box"``, still work and warn. A format the server
                does not serve raises. The guidance joins the system prompt
                after the managed prompt and before ``instructions``; local
                documents get the SDK's copy, and have no blocks.
                Managed chat: ``True`` only,
                ``chat_completions``'s ``enable_citations`` — the endpoint
                cites in its own inline markup, not ``<cite>`` tags, and
                the resolved citations it returns ride the response
                envelope, so they need ``chat_completions()`` or
                ``protocol="chat_completions"``; the answer lane returns
                the answer string alone.
            max_turns: Own-model chat only — cap on agent turns per call
                (default 10). The OpenAI lanes raise at the cap;
                ``protocol="messages"`` returns the truncated run
                (``stop_reason: "tool_use"``, its ``messages`` valid for
                continuation).
            backend: Own-model chat only — connection overrides for this
                call's backend, merged over the client's ``chat_backend``
                (per-call keys win): LiteLLM's connection params on the
                answer lane and ``protocol="chat_completions"``; the
                openai / anthropic SDK's client params on Responses /
                Messages. Passed through verbatim.
            extra_headers: Own-model chat only — extra HTTP headers
                merged into each backend request; caller headers win.
                On the answer lane and ``protocol="chat_completions"``,
                LiteLLM forwards an ``anthropic-beta`` flag only if it is
                on LiteLLM's own list and drops the rest silently —
                Anthropic beta flags it doesn't know ride
                ``protocol="messages"``.
            extra_body: The wire's own request fields beyond this
                method's parameters, in the lane's wire names (Responses
                ``max_output_tokens``, Messages ``thinking`` / ``top_k``;
                the managed chat endpoint's ``temperature`` /
                ``enable_citations``), merged last so they win.
                The managed endpoint, Responses / Messages, and
                OpenAI-compatible chat backends take these verbatim in
                the request body. Other own-model chat backends take
                LiteLLM's own params, mapped or refused per provider
                (``response_format`` is unsupported there). The managed
                prompt, conversation and tools are not fields here (``system`` /
                ``instructions`` / ``input`` / ``messages`` / ``tools``
                are refused); extend the prompt with ``instructions=`` or a
                leading system row in ``messages``. ``stream`` / ``doc_id``
                / ``folder_id`` / ``collection_id`` / ``model`` /
                ``reasoning_effort`` are refused too: each has its own
                argument. Credentials and the
                endpoint (``api_key`` / ``base_url`` / ``api_base``) belong
                in ``backend``, never here.

        Returns:
            - answer lane, stream=False: the answer string
            - answer lane, stream=True: a ``ChatStream`` — iterating it
              yields text chunks (with show_process, on by default, the
              run's process woven in as labeled sections); ``.events``
              yields typed event dicts:
              ``{"type": "thinking"|"answer", "delta": ...}``,
              ``{"type": "tool_call", "call_id", "name", "arguments"}``,
              ``{"type": "tool_result", "call_id", "name", "output"}``
            - protocol lane, stream=False: the protocol's response
              envelope — Chat Completions: ``choices`` and ``usage``,
              plus ``messages`` from an API chat model;
              Responses: ``output`` plus a ``messages``
              transcript and cross-turn ``usage``; Messages: the final
              message with a ``messages`` turn sequence and aggregated
              ``usage``. Each own-model ``usage`` also lists the run's
              model calls: ``request_usage_entries`` on the OpenAI
              protocols (a ``claude-code/`` model reports the run's total
              only), the native ``iterations`` on Messages
            - protocol lane, stream=True: an iterator of the protocol's
              own stream events; on Messages a ``MessagesStream``, whose
              ``get_final_message()`` reads the run to its end and returns
              what the non-stream call returns (``get_final_text()``: its
              text, raising when that message is unfinished)

            Protocol envelopes, chunks and events are ``ChatObject``: dicts
            that also read by attribute as the official SDK reads the same
            JSON:
            ``r.choices[0].message.content`` or
            ``r["choices"][0]["message"]["content"]``. An official field
            the dict lacks reads None by attribute; the attribute view is
            read-only, so write through the keys.

        An own-model run that fails raises PageIndexAPIError with
        ``usage``: what its finished model calls spent, in the protocol's
        usage shape (Chat Completions on the answer lane); ``None`` if a
        ``claude-code/`` run fails on a tool call or ends before Claude
        Code reports its usage.

        An answer-lane reply the run reports unfinished (finish_reason
        ``length`` or ``content_filter``; on the managed endpoint
        ``max_tokens``, ``refusal`` or ``model_context_window_exceeded``)
        raises PageIndexAPIError instead of
        passing as complete: a stream after the text it delivered, a
        non-streamed call with that text in ``partial_answer``. The protocol
        lanes mark it instead, as their wire does.
        """
        if protocol not in (None, "chat_completions", "responses",
                            "messages"):
            raise PageIndexAPIError(
                "protocol selects the wire: \"chat_completions\" (OpenAI Chat "
                "Completions), \"responses\" (OpenAI Responses) or "
                "\"messages\" (Anthropic Messages), or leave it unset for "
                f"the answer lane — got {protocol!r}.")
        if (protocol is not None and show_process is not False
                and show_process is not None):
            raise PageIndexAPIError(
                "show_process weaves the answer lane's run; with "
                f"protocol={protocol!r} the return is the protocol's own "
                "envelope and events — drop show_process, or drop "
                "protocol for the woven text stream.")
        if show_process is not False and show_process is not None:
            from .local_chat import _process_options
            _process_options(show_process)  # a bad value chokes first
            if not stream:
                raise PageIndexAPIError(
                    "show_process shows the run as it happens and requires "
                    "stream=True; only show_process=False (or None) means "
                    f"off — got {show_process!r}.")
        if isinstance(instructions, list) and protocol != "messages":
            raise PageIndexAPIError(
                "instructions blocks are the Messages protocol's shape — "
                "with protocol=\"messages\" they append after the managed "
                "system blocks; the other lanes take a string.")
        if search is not None:
            self = self._searching_with(search)
        if path is not None and collection_id is None:
            folder_id, path = self._folder_at(path, folder_id) or "root", None
        from .local_chat import _refuse_skeleton
        _refuse_skeleton(extra_body)
        if (citations and citations is not True
                and not isinstance(citations, str)):
            raise PageIndexAPIError(
                "citations must be True, False or a citations format name "
                "such as \"box\".")
        enable_citations = False
        if citations:
            if self._local_chat:
                if citations is True:
                    from .local_chat import _takes_pictures
                    # A box is read off the page's picture.
                    citations = ("box" if getattr(self, "api_key", None)
                                 or _takes_pictures(model or self.chat_model)
                                 else "page")
                text = self.citation_prompt(_citation_format(citations))
                if isinstance(instructions, list):
                    instructions = [{"type": "text", "text": text},
                                    *instructions]
                else:
                    instructions = (f"{text}\n\n{instructions}"
                                    if instructions else text)
            elif citations is True:
                enable_citations = True
            else:
                raise PageIndexAPIError(
                    "The managed chat cites in its own markup: pass "
                    "citations=True, or construct the client with "
                    "chat_model=... to cite in a format by name.")
        if protocol in ("responses", "messages"):
            self._require_own_chat(f"chat(protocol={protocol!r})")
            from .integrations.claude_agent_sdk import is_claude_code
            if is_claude_code(model or self.chat_model):
                raise PageIndexAPIError(
                    "claude-code/ models run the Claude Code CLI on the "
                    f"answer lane — drop protocol={protocol!r}, which "
                    "drives an API model over its own wire.")
            if protocol == "responses":
                body = extra_body
                if reasoning_effort:
                    # OpenAI's own effort field, beside the caller's other
                    # reasoning keys — theirs still win.
                    given = extra_body or {}
                    body = {**given, "reasoning": {
                        "effort": reasoning_effort,
                        **given.get("reasoning", {})}}
                return self._responses(
                    messages, model=model, stream=stream, doc_id=doc_id,
                    folder_id=folder_id, collection_id=collection_id, path=path,
                    instructions=cast(Optional[str], instructions),
                    max_turns=max_turns, extra_body=body,
                    extra_headers=extra_headers, backend=backend)
            body = extra_body
            if reasoning_effort:
                from .utils import claude_none_switch
                given = extra_body or {}
                # Anthropic's effort takes no "none": a Claude model's own
                # thinking switch stands in, unless the caller sent one.
                swap = (reasoning_effort == "none" and "thinking" not in given
                        and claude_none_switch(model or self.chat_model))
                if swap and "reasoning_effort" in swap:
                    raise PageIndexAPIError(
                        f"{model or self.chat_model} can't turn thinking off, "
                        "so it can't honor reasoning_effort='none'; pass "
                        "'low' or leave it unset.")
                # Anthropic's own effort field, beside the caller's other
                # output_config keys — theirs still win.
                body = {**given, **swap} if swap else {
                    **given, "output_config": {
                        "effort": reasoning_effort,
                        **given.get("output_config", {})}}
            return self._messages(
                messages, model=model, stream=stream, doc_id=doc_id,
                folder_id=folder_id, collection_id=collection_id, path=path,
                system=instructions, max_turns=max_turns, extra_body=body,
                extra_headers=extra_headers, backend=backend)
        if instructions:
            if isinstance(messages, str):
                if not messages.strip():
                    raise PageIndexAPIError(
                        "messages must be a non-empty string or a list of "
                        "message dicts.")
                messages = [{"role": "user", "content": messages}]
            # The first system text: managed prompt, then instructions,
            # then the history's own system rows.
            messages = [{"role": "system", "content": instructions},
                        *messages]
        if protocol == "chat_completions":
            return self.chat_completions(
                messages, stream=stream, stream_metadata=True, doc_id=doc_id,
                enable_citations=enable_citations, folder_id=folder_id,
                collection_id=collection_id, path=path, model=model,
                max_turns=max_turns,
                reasoning_effort=reasoning_effort, extra_body=extra_body,
                extra_headers=extra_headers, backend=backend)
        if stream:
            # the default means "on where available"
            resolved = True if show_process is None else show_process
            if self._local_chat:
                from .local_chat import run_chat_stream
                return run_chat_stream(self, messages, doc_id=doc_id,
                                       folder_id=folder_id,
                                       collection_id=collection_id, path=path,
                                       model=model,
                                       reasoning_effort=reasoning_effort,
                                       show_process=resolved,
                                       max_turns=max_turns, backend=backend,
                                       extra_headers=extra_headers,
                                       extra_body=extra_body)
            from .local_chat import run_cloud_chat_stream
            chunks = self.chat_completions(messages, stream=True,
                                           stream_metadata=True,
                                           enable_citations=enable_citations,
                                           doc_id=doc_id, model=model,
                                           folder_id=folder_id,
                                           collection_id=collection_id, path=path,
                                           reasoning_effort=reasoning_effort,
                                           max_turns=max_turns,
                                           backend=backend,
                                           extra_headers=extra_headers,
                                           extra_body=extra_body)
            return run_cloud_chat_stream(
                cast(Iterator[dict[str, Any]], chunks), resolved)
        result = self.chat_completions(messages, doc_id=doc_id, model=model,
                                       enable_citations=enable_citations,
                                       folder_id=folder_id,
                                       collection_id=collection_id, path=path,
                                       reasoning_effort=reasoning_effort,
                                       max_turns=max_turns, backend=backend,
                                       extra_headers=extra_headers,
                                       extra_body=extra_body)
        envelope = cast(dict[str, Any], result)
        try:
            choice = envelope["choices"][0]
            answer = choice["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise PageIndexAPIError(
                "The chat response carries no answer: "
                f"{str(envelope)[:200]}") from exc
        from .local_chat import _CUT_SHORT, _cut_short_error
        if choice.get("finish_reason") in _CUT_SHORT:
            error = _cut_short_error(choice["finish_reason"])
            error.partial_answer = answer
            if self._local_chat:
                error.usage = envelope.get("usage")
            raise error
        return answer

    def chat_completions(
        self,
        messages: Union[str, list[dict[str, Any]]],
        stream: bool = False,
        doc_id: Optional[Union[str, list[str]]] = None,
        temperature: Optional[float] = None,
        stream_metadata: bool = False,
        enable_citations: bool = False,
        model: Optional[str] = None,
        max_turns: Optional[int] = None,
        top_p: Optional[float] = None,
        max_tokens: Optional[int] = None,
        reasoning_effort: Optional[str] = None,
        extra_body: Optional[dict[str, Any]] = None,
        extra_headers: Optional[dict[str, str]] = None,
        backend: Optional[dict[str, Any]] = None,
        *,
        folder_id: Optional[str] = None,
        collection_id: Optional[str] = None,
        path: Optional[str] = None,
    ) -> Union[ChatObject, Iterator[str], Iterator[ChatObject]]:
        """
        Kept for existing code — new code calls ``chat()``. Everything
        here is ``chat(protocol="chat_completions")``: the same engine
        and envelope, with this method's sampling fields riding
        ``extra_body`` under their wire names. The one exception is the
        text-only stream (``stream=True`` without ``stream_metadata``):
        that is ``chat(stream=True, show_process=False)``.

        With no chat model configured (a plain cloud client): the managed
        hosted chat endpoint. With one — local mode, or a cloud client
        constructed with ``chat_model=``/``chat=`` (own-model chat) — a
        managed document-QA agent runs in your process over the mode's
        tools (local store, or the live cloud tool set) against your own
        LLM backend, routed through LiteLLM — model names mean what
        LiteLLM says they mean.
        Bare names are OpenAI-compatible shorthand (the OpenAI SDK's usual
        env config — OPENAI_API_KEY, OPENAI_BASE_URL — selects the
        backend, so any OpenAI-compatible server works; write
        ``openai/Qwen/...`` when the server itself serves slashed ids),
        provider-prefixed names — ``anthropic/…``, ``bedrock/…`` — reach
        that provider, and LiteLLM-routed Claude models get the managed
        prompt prefix cache-marked automatically. The non-stream
        response carries the final answer; streaming yields the
        agent's visible text as it is produced, including narration before
        tool calls. ``finish_reason`` carries the final turn's native
        finish reason — "stop", or the backend's "length" /
        "content_filter" when the last turn was cut short (a filtered
        turn with no content at all raises PageIndexAPIError instead:
        openai-agents turns it into a refusal). An API chat
        model's run also returns ``messages`` (on the closing usage chunk
        with ``stream_metadata``): the call's new messages — assistant
        tool calls, tool results, the answer — to append as they are, so
        the next call resends what the model saw and re-reads the
        provider's cached prefix instead of redoing the tool work. Each
        assistant message names its LiteLLM route as ``model``
        (``openai/gpt-6-luna`` where the response says ``gpt-6-luna``);
        keep it when storing the history: a message's reasoning goes back
        only to the model it names.

        A ``claude-code/`` chat model runs Claude Code, not LiteLLM (see
        the constructor's ``chat_model``): ``temperature``, ``top_p``,
        ``max_tokens``, ``extra_body``, ``extra_headers`` and ``backend``
        are refused, a configured ``chat_backend`` doesn't apply, and
        ``reasoning_effort`` must be a level Claude Code lists for the
        model.

        Args:
            messages: Conversation messages with 'role' and 'content' keys,
                or a bare query string (it becomes a single user message).
                System/developer messages, wherever they sit, join the
                managed system prompt after the client's ``instructions``
                (the managed endpoint receives them as its one leading
                system message). Own-model chat takes the rest as text,
                dropping other fields, plus, with an API chat model, Chat
                Completions tool history as ``messages`` returns it
                (assistant ``tool_calls`` and reasoning, ``tool`` rows);
                a ``claude-code/`` model takes text only.
            stream: Enable streaming responses.
            doc_id: Document ID or list of IDs the conversation targets.
                Keep it identical across a conversation's calls — the
                targeting block it adds is re-set each call and is part
                of the cached prompt prefix. Local documents: also
                enforced at the tool layer, not just prompted. Cloud
                documents: prompted, not enforced, on the managed chat
                too (its tools reach every document the api_key can). If the
                document's metadata changes mid-conversation (status,
                metadata, folder), Claude models that bind thinking to the
                conversation reject the earlier thinking with a 400 on
                accounts that enforce it: start a new conversation.
            folder_id: Folder ID to steer discovery toward that folder's
                documents (prompted like ``doc_id``): the managed chat
                steers with its own prompt; own-model chat leads the
                conversation with the folder's targeting text, ahead of the
                document block. ``"root"`` is the whole library.
            collection_id: Collection ID to keep discovery in that
                collection's documents, as in ``chat()``: own-model
                chat only, not with ``doc_id`` or ``folder_id``.
            path: A folder's path, as in ``chat()``.
            temperature: Sampling temperature, passed through to the model.
            stream_metadata: With stream=True, yield chunk dicts instead of
                text pieces.
            enable_citations: Managed chat only — the endpoint cites
                inline and returns the resolved citations (``citations``
                in the response; with ``stream_metadata=True`` a trailing
                citations chunk). Own-model chat raises; its
                ``chat(citations=True)`` adds ``<cite>`` markup only,
                nothing is resolved.
            model: Own-model chat only — backend model name (defaults to
                ``chat_model``). The managed endpoint selects its own.
            max_turns: Own-model chat only — cap on agent turns per call.
            top_p: Own-model chat only — nucleus sampling, passed
                through to the model.
            max_tokens: Own-model chat only — per-call output cap,
                passed through; it bounds each backend call in the agent
                loop (the way max_turns bounds the loop), not the whole
                run.
            reasoning_effort: Own-model chat only — passed through verbatim as
                LiteLLM's ``reasoning_effort``; each provider maps it to
                its own thinking control, and the values mean what the
                backend says they mean. ``"none"`` is the exception: it
                turns a Claude model's thinking off on Anthropic, Bedrock,
                Vertex, Foundry or Databricks (Sonnet 5.5's still thinks
                between tool calls), and raises on one that can't (Opus
                5.5, Fable) and on any ``claude-code/`` model. Unset sends
                nothing (the backend's default applies).
            extra_body: Extra request fields beyond this method's
                parameters, merged last so they win. The managed endpoint
                and OpenAI-compatible backends take them verbatim in the
                request body; LiteLLM-routed providers take them as
                LiteLLM's own params (mapped or refused per provider).
                The managed prompt, conversation and tools are not
                fields here (``system`` / ``instructions`` / ``input`` /
                ``messages`` / ``tools`` are refused), nor are ``stream``
                / ``doc_id`` / ``folder_id`` / ``collection_id`` /
                ``model`` / ``reasoning_effort``: each has its own
                argument.
                Credentials and the endpoint (``api_key`` / ``base_url`` /
                ``api_base``) belong in ``backend``, never here.
            extra_headers: Own-model chat only — extra HTTP headers merged into
                each backend request; caller headers win. One exception:
                LiteLLM forwards an ``anthropic-beta`` flag only if it is
                on LiteLLM's own list and drops the rest silently —
                Anthropic beta flags it doesn't know ride
                ``chat(protocol="messages")``.
            backend: Own-model chat only — connection overrides for this call's
                backend, merged over the client's ``chat_backend``
                (per-call keys win). Keys are LiteLLM's own connection
                params — ``api_key``, ``base_url``, ``api_version``,
                ``aws_*``, … — passed through verbatim.

        Returns:
            - stream=False: complete response dict ({'id', 'object', 'created',
              'choices', 'usage'}, plus 'messages' from an API chat model)
            - stream=True, stream_metadata=False: iterator of text chunks
            - stream=True, stream_metadata=True: iterator of chunk dicts
              (an API chat model's closing usage chunk carries 'messages')
            The dicts also read by attribute, as the openai SDK's
            ChatCompletion / ChatCompletionChunk.
        """
        if isinstance(messages, str):
            if not messages.strip():
                raise PageIndexAPIError(
                    "messages must be a non-empty string or a list of "
                    "message dicts.")
            messages = [{"role": "user", "content": messages}]
        from .local_chat import _refuse_skeleton
        _refuse_skeleton(extra_body)
        if path is not None and collection_id is None:
            folder_id, path = self._folder_at(path, folder_id) or "root", None
        if self._local_chat:
            from .local_chat import run_chat_completions
            return run_chat_completions(
                self, messages, stream=stream, doc_id=doc_id,
                folder_id=folder_id, collection_id=collection_id, path=path,
                temperature=temperature, stream_metadata=stream_metadata,
                enable_citations=enable_citations, model=model,
                max_turns=max_turns, top_p=top_p, max_tokens=max_tokens,
                reasoning_effort=reasoning_effort, extra_body=extra_body,
                extra_headers=extra_headers, backend=backend,
            )
        if not getattr(self, "api_key", None):
            raise PageIndexAPIError(
                "chat_model is empty — it configures nothing, and a local "
                "client has no managed chat to fall back to. Set "
                "chat_model=... to run the agent with your own model.")
        if (model or max_turns is not None or top_p is not None
                or max_tokens is not None or reasoning_effort
                or extra_headers or backend):
            raise PageIndexAPIError(
                "model, max_turns, top_p, max_tokens, reasoning_effort, "
                "extra_headers and backend drive your own chat "
                "model, which this client does not configure — construct "
                "the client with chat_model=... (or a chat= model) to run the "
                "agent in your process, or drop them to use the managed "
                "chat endpoint, which selects its own model."
            )
        if collection_id is not None:
            raise PageIndexAPIError(
                "collection_id steers your own chat model's agent; the "
                "managed chat endpoint takes doc_id and folder_id — "
                "construct the client with chat_model=... to chat within "
                "a collection.")
        # The endpoint takes one system message, first: the client's
        # instructions and the history's system rows fold into it.
        from .local_chat import _system_text
        texts = [self.instructions] if self.instructions else []
        history = []
        for message in messages:
            role = message.get("role") if isinstance(message, dict) else None
            if role in ("system", "developer"):
                texts.append(_system_text(message.get("content")))
            else:
                history.append(message)
        texts = [t for t in texts if t.strip()]
        messages = ([{"role": "system", "content": "\n\n".join(texts)}]
                    if texts else []) + history
        from .cloud_api import CloudAPI
        return cast(CloudAPI, self._api).chat_completions(
            messages=messages, stream=stream, doc_id=doc_id,
            folder_id=folder_id,
            temperature=temperature, stream_metadata=stream_metadata,
            enable_citations=enable_citations, extra_body=extra_body,
        )

    def _responses(
        self,
        input: Union[str, list[dict[str, Any]]],
        model: Optional[str] = None,
        stream: bool = False,
        doc_id: Optional[Union[str, list[str]]] = None,
        instructions: Optional[str] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        max_turns: Optional[int] = None,
        max_output_tokens: Optional[int] = None,
        reasoning: Optional[dict[str, Any]] = None,
        extra_body: Optional[dict[str, Any]] = None,
        extra_headers: Optional[dict[str, str]] = None,
        backend: Optional[dict[str, Any]] = None,
        *,
        folder_id: Optional[str] = None,
        collection_id: Optional[str] = None,
        path: Optional[str] = None,
    ) -> Union[ChatObject, Iterator[ChatObject]]:
        """
        The engine behind ``chat(protocol="responses")``: document QA over
        the OpenAI Responses protocol.

        Own-model chat only — local mode, or a cloud client constructed
        with ``chat_model=``/``chat=``. Drives your backend's /responses
        end to end (no translation layer). The envelope is official
        Responses shape — ``output`` carries the model-produced items
        and parses with the openai SDK types — and the whole process
        transcript (including the tool outputs the SDK executed) rides
        in the extra ``messages`` field.
        Append the returned ``messages`` to your next call's ``input`` verbatim
        to keep provider prompt-cache prefix continuity and the agent's
        memory of what it already read.

        Requires a backend that supports the
        Responses API; backends that only speak chat.completions should use
        ``chat(protocol="chat_completions")``. The model name is sent as
        written (``litellm/`` and ``openai/`` prefixes strip) and the
        backend judges it — a gateway's slashed ids such as
        ``deepseek/deepseek-chat`` work as-is.

        Args:
            input: A user message string, or a list of Responses input items
                (round-trip prior ``messages`` here).
            model: Backend model name (defaults to ``chat_model``).
            stream: Yield Responses stream events as dicts — one logical
                response per call: per-turn backend lifecycle events are
                collapsed to one opening ``response.created`` followed
                by ``response.in_progress``, and one final terminal
                event, sequence numbers are reassigned
                monotonically, and ``output_index`` is re-based onto the
                single logical ``output``. The final event is the
                terminal ``response.*`` for the run's status; its
                ``response`` carries the tool outputs in ``messages``.
            doc_id: Document ID or list of IDs the conversation targets.
                Keep it identical across a conversation's calls — the
                targeting block it adds is re-set each call and is part
                of the cached prompt prefix. Local documents: also
                enforced at the tool layer; cloud documents:
                prompt-level targeting only.
            folder_id: Folder ID to steer discovery toward that folder's
                documents, as the leading targeting text ahead of the
                document block. ``"root"`` is the whole library.
            collection_id: Collection ID to keep discovery in that
                collection's documents, as in ``chat()``;
                not with ``doc_id`` or ``folder_id``.
            path: The path of a folder in that collection.
            instructions: Appended to the managed system prompt.
            temperature / top_p: Passed through to the model.
            max_turns: Cap on agent turns per call.
            max_output_tokens: Per-call output cap, passed through; it
                bounds each backend call in the agent loop (the way
                max_turns bounds the loop), not the whole run. Echoed in
                the envelope.
            reasoning: Responses reasoning options, forwarded verbatim
                (e.g. ``{"effort": "low", "summary": "auto"}``) — the
                values mean what the backend says they mean. Unset sends
                nothing (the backend's default applies).
            extra_body: Extra request fields beyond this method's
                parameters, merged verbatim into the request body (last,
                so they win). Credentials belong in ``backend``, never
                here.
            extra_headers: Extra HTTP headers merged into each request;
                caller headers win over defaults.
            backend: Connection overrides for this call's backend client,
                merged over the client's ``chat_backend`` (per-call keys
                win). Keys are the openai SDK's client params —
                ``api_key``, ``base_url``, ``organization``, … — passed
                verbatim; unknown keys raise.
        """
        self._require_own_chat("chat(protocol='responses')")
        from .local_chat import run_responses
        return run_responses(
            self, input, model=model, stream=stream, doc_id=doc_id,
            folder_id=folder_id, collection_id=collection_id, path=path,
            instructions=instructions, temperature=temperature, top_p=top_p,
            max_turns=max_turns, max_output_tokens=max_output_tokens,
            reasoning=reasoning, extra_body=extra_body,
            extra_headers=extra_headers, backend=backend,
        )

    def _messages(
        self,
        messages: Union[str, list[dict[str, Any]]],
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        stream: bool = False,
        doc_id: Optional[Union[str, list[str]]] = None,
        system: Optional[Union[str, list[dict[str, Any]]]] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        stop_sequences: Optional[list[str]] = None,
        max_turns: Optional[int] = None,
        thinking: Optional[dict[str, Any]] = None,
        extra_body: Optional[dict[str, Any]] = None,
        extra_headers: Optional[dict[str, str]] = None,
        backend: Optional[dict[str, Any]] = None,
        *,
        folder_id: Optional[str] = None,
        collection_id: Optional[str] = None,
        path: Optional[str] = None,
    ) -> Union[ChatObject, MessagesStream]:
        """
        The engine behind ``chat(protocol="messages")``: document QA over
        the Anthropic Messages protocol, Claude-native.

        Own-model chat only — local mode, or a cloud client constructed
        with ``chat_model=``/``chat=``. Drives the Messages API via the
        Anthropic SDK's own tool runner (requires
        ``pageindex[anthropic]``); the model's routing prefix picks the
        transport — Anthropic directly by default (ANTHROPIC_API_KEY
        selects the backend), or that channel's own SDK client.
        ``tool_use``/``tool_result`` round-trip is the
        format's native behavior: the response is the
        final message envelope with cross-turn aggregated ``usage`` plus a
        ``messages`` field — the full new turn sequence, valid for verbatim
        append to your history. The managed system prompt carries a
        ``cache_control`` breakpoint, and the request sets the top-level
        ``cache_control`` so each turn re-reads the growing conversation
        from cache — skipped when your own blocks already use the three
        remaining breakpoints (the managed prompt holds the fourth). On
        ``bedrock/``, whose InvokeModel integration rejects the top-level
        field for Sonnet 4.5 and Opus 4.5, an explicit breakpoint moves
        onto each turn's tool results instead.

        Args:
            messages: Native Messages-format history (including prior
                tool_use/tool_result blocks on round-trip), or a bare query
                string (it becomes a single user message).
            model: Model for the Messages wire, sent as written — a
                ``bedrock/``, ``vertex_ai/``, or ``azure_ai/`` prefix
                selects that channel's SDK client, anything else goes to
                Anthropic directly (``litellm/`` and ``anthropic/``
                prefixes are stripped). Unset: a ``chat_model`` you set
                carries over; the stock default raises rather than being
                sent.
            max_tokens: Per-turn output budget the Messages API requires on
                the wire; the default is 8192 so the simple call needs
                only a question, and rises to
                budget_tokens + 8192 when ``thinking`` is enabled (the wire
                requires max_tokens above the budget). Passed through.
            stream: Return a ``MessagesStream`` of the Anthropic SDK's
                event stream across turns (its native events, including
                SDK-synthesized convenience ones, as dicts that also read
                as the SDK's objects), one message sequence per turn; its
                ``get_final_message()`` returns what the non-stream call
                returns, and ``get_final_text()`` that message's text
                (raising on an unfinished one, the text in
                ``partial_answer``).
            doc_id: Document ID or list of IDs the conversation targets.
                Keep it identical across a conversation's calls — the
                targeting block it adds is re-set each call. Local
                documents: also enforced at the tool layer; cloud
                documents: prompt-level targeting only.
            folder_id: Folder ID to steer discovery toward that folder's
                documents, as the leading targeting text ahead of the
                document block. ``"root"`` is the whole library.
            collection_id: Collection ID to keep discovery in that
                collection's documents, as in ``chat()``;
                not with ``doc_id`` or ``folder_id``.
            path: The path of a folder in that collection.
            system: Appended after the managed system blocks.
            temperature / top_p / top_k / stop_sequences: Passed through.
            max_turns: Cap on agent turns per call (default 10, like the
                OpenAI surfaces). A truncated run reports
                ``stop_reason: "tool_use"`` and its ``messages`` remain
                valid for continuation.
            thinking: Anthropic thinking configuration, forwarded verbatim
                (e.g. ``{"type": "adaptive"}``) — the values and their
                constraints are the backend's. Unset sends nothing.
            extra_body: Extra request fields beyond this method's
                parameters, merged verbatim into each request body.
                Credentials belong in ``backend``, never here.
            extra_headers: Extra HTTP headers merged into each request
                (e.g. ``anthropic-beta`` feature flags); caller headers
                win over defaults.
            backend: Connection overrides for this call's backend client,
                merged over the client's ``chat_backend`` (per-call keys
                win). Keys are the selected route's anthropic SDK client
                params, passed verbatim — direct: ``api_key``,
                ``base_url``, ``auth_token``, …; the cloud routes take
                their own client's (``aws_region``, ``project_id``, …) —
                and unknown keys raise.
        """
        self._require_own_chat("chat(protocol='messages')")
        if not model and self._chat_model_stock:
            raise _needs_model("chat(protocol='messages')")
        from .local_chat import run_messages
        wire, route = _claude_wire(model or self.chat_model,
                                   "chat(protocol='messages')")
        return run_messages(
            self, messages, model=wire, route=route, max_tokens=max_tokens,
            stream=stream, doc_id=doc_id, folder_id=folder_id,
            collection_id=collection_id, path=path, system=system,
            temperature=temperature, top_p=top_p, top_k=top_k,
            stop_sequences=stop_sequences, max_turns=max_turns,
            thinking=thinking, extra_body=extra_body,
            extra_headers=extra_headers, backend=backend,
        )

    # ---------- DOCUMENT MANAGEMENT ----------

    def get_document(self, doc_id: str) -> dict[str, Any]:
        """
        Get document metadata: {'id', 'name', 'description', 'status',
        'createdAt', 'pageNum', 'folderId', 'collectionId', 'path',
        'metadata'}. Status is one of "queued", "processing", "completed",
        "failed" (local documents are always "completed"). 'path' is as in
        ``list_documents``, but None for a cloud document that has none.
        'metadata' is your own tags from ``submit_document``, {} without any.

        'createdAt' is UTC with no timezone marker, in both modes. To show
        it in the user's timezone::

            from datetime import datetime, timezone
            datetime.fromisoformat(doc["createdAt"]).replace(
                tzinfo=timezone.utc).astimezone()
        """
        return self._api.get_document(doc_id=doc_id)

    def get_document_id(self, name: str, collection_id: Optional[str] = None) -> str:
        """
        Look up a document's ID by its name or path, like
        ``"Research/Papers/attention.pdf"``. A path is matched whole:
        with collections, several documents may have one file name.
        ``collection_id`` looks in that collection alone; without it, in what
        ``list_documents()`` lists.

        Raises PageIndexAPIError if no document has that name or path, or
        several do, with their IDs.
        """
        from .local_api import _collection_path
        # As it is, then in the one form submit_document(path=) keeps a path in.
        for path in name, _collection_path(name, "Failed to look up document"):
            docs = self._api.list_documents(
                limit=10_000, name=path.rsplit("/", 1)[-1],
                collection_id=collection_id).get("documents", [])
            docs = ([doc for doc in docs if doc.get("path") == path]
                    or ([] if "/" in path else docs))
            if docs:
                break
        if not docs:
            raise PageIndexAPIError(f"No document named {name!r} found.", status_code=404)
        if len(docs) > 1:
            ids = ", ".join(doc["id"] for doc in docs)
            raise PageIndexAPIError(f"{name!r} names {len(docs)} documents ({ids}).")
        return docs[0]["id"]

    def delete_document(self, doc_id: str) -> dict[str, Any]:
        """
        Delete a PageIndex document and all its associated data. In the
        cloud, a document still queued or processing stays and
        PageIndexAPIError (HTTP 409) is raised: call again once it has
        finished.

        Returns:
            dict: {'message': 'Document deleted successfully.'}, or an empty
            dict if the cloud API responds with no body.
        """
        return self._api.delete_document(doc_id=doc_id)

    def list_documents(
        self,
        limit: int = 50,
        offset: int = 0,
        folder_id: Optional[str] = None,
        recursive: bool = False,
        collection_id: Optional[str] = None,
        filter: Optional[dict[str, Any]] = None,
        path: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        List documents with pagination, newest first.

        Args:
            limit (int): Maximum documents to return (1-10000).
            offset (int): Number of documents to skip.
            folder_id (str, optional): List only the documents in this
                folder; "root" is the library root.
            recursive (bool): Include the documents in the sub-folders of
                ``path`` or ``folder_id``, flattened into one list.
            collection_id (str, optional): List one collection's
                documents: all of them, or with ``path`` a folder's. Passing
                ``folder_id`` too raises PageIndexAPIError (HTTP 400).
            filter (dict, optional): List only the documents
                whose metadata meets it, e.g. ``{"year": {"$gte": 2023}}``.
                A key alone is equality; the operators are $eq, $ne, $in,
                $gt, $gte, $lt, $lte, and $and / $or over a list of filters.
                In local mode a key may have several at once, and a list
                meets a condition when one of its items does.
            path (str, optional): List only the documents in this folder,
                ``"2024/Q3"``, and with ``recursive`` those below it: a folder
                of the library or, with ``collection_id``, of the collection,
                where it may be one document's path too. ``"/"`` is the top. Whole parts are compared, as written:
                ``"2024"`` takes none of ``"2024-old"``.

        With neither ``path``, ``folder_id`` nor ``collection_id``: local, the
        documents submitted without a collection, in every folder; cloud, every
        document, those in collections too.

        Returns:
            dict: {'documents': [...], 'total', 'limit', 'offset'}.

        Each document carries ``path``, its folder chain plus its file
        name, ``"Parent/Child/Q3.pdf"`` — what a flat listing otherwise
        loses. Just the file name at the library root; in a collection,
        the path the document has there, its file name unless
        ``submit_document(path=)`` said another. None for a folder reached
        only through a share of something below it.
        """
        if path is not None and collection_id is None:
            folder_id, path = self._folder_at(path, folder_id) or "root", None
        return self._api.list_documents(limit=limit, offset=offset,
                                        folder_id=folder_id, recursive=recursive,
                                        collection_id=collection_id,
                                        metadata_filter=filter,
                                        **({} if path is None else {"path": path}))

    def update_document(self, doc_id: str, *,
                        metadata: Optional[dict[str, Any]] = None,
                        folder_id: Optional[str] = None,
                        path: Optional[str] = None,
                        collection_id: Optional[str] = None) -> dict[str, Any]:
        """
        Change a document's metadata, move it, or both at once.

            client.update_document(doc_id, metadata={"year": 2025, "draft": None})
            client.update_document(doc_id, path="2024/Q3/")    # to a folder of the library
            client.update_document(doc_id, collection_id=papers, path="2024/Q3/")
            client.update_document(doc_id, collection_id=papers, path="2024/Q3/new-name.pdf")

        ``metadata`` sets keys: a key set to None is removed, and the keys
        not named stay. The metadata rules of ``submit_document()`` apply,
        those of the place the document is moved to: a breach raises
        PageIndexAPIError (HTTP 400), and nothing is changed. Local: in a
        collection, the document's own value counts for a key's type too;
        when no other document has the key, remove it first to set another
        type.

        ``path`` and ``collection_id`` name the whole place, as in
        ``submit_document()``: ``path`` alone is a folder of the library, so
        it takes a document out of its collection. A document keeps its ID,
        its outline and its name; a name that is taken where it goes is
        numbered.

        On the cloud a document's metadata is read, then written back as a
        whole, so of two writers at once the later one wins.

        Args:
            doc_id (str): Document ID.
            metadata (dict, optional): The keys to set. The cloud needs it
                when the document is not moved.
            folder_id (str, optional): The ID of the library's folder to move
                the document to, as ``path`` does by its path; "root" is the
                library itself.
            path (str, optional): Where to move the document. In the library,
                a folder there is, ``"2024/Q3/"``, or ``"/"``, the library
                itself. With ``collection_id``, a folder of the collection, or
                the document's path there, ``"2024/Q3/new-name.pdf"``, whose
                last part becomes its name; one that is taken raises
                PageIndexAPIError (HTTP 409).
            collection_id (str, optional): The ID of the collection to move
                the document to. Without ``path`` it goes to the top, or
                stays where it is when it is in that collection already.

        Returns:
            dict: {'doc_id', 'metadata'}: the metadata as it now stands;
            in local mode, or when the document is moved, also 'folderId',
            'collectionId' and 'path'.
        """
        if path is not None and collection_id is None:
            folder_id, path = self._folder_for_file(
                path, folder_id, "Failed to update document") or "root", None
        api = self._api
        if not getattr(self, "api_key", None) or not (
                folder_id is collection_id is path is None):
            return api.update_document(doc_id, metadata, folder_id, collection_id, path)
        if metadata is None:
            raise PageIndexAPIError(
                "update_document: pass the metadata to set, or where to move the "
                "document.")
        current = api.get_document(doc_id).get("metadata") or {}
        return api.set_document_metadata(doc_id, {
            key: value for key, value in {**current, **metadata}.items()
            if value is not None})

    # ---------- AGENT INTEGRATION ----------

    def _tools_collection(self, collection_id: Optional[str]) -> Optional[str]:
        """The collection a local agent's tools read, None the default one."""
        if collection_id is None:
            return None
        if getattr(self, "api_key", None):
            raise PageIndexAPIError(
                "collection_id is for the tools of a local library. In the cloud the "
                "model names the collection: place collection_context(collection_id) "
                "in the first message.")
        return self.get_collection(collection_id)["id"]

    def agent_tools(
        self, include_management: bool = False, *,
        collection_id: Optional[str] = None,
    ) -> list[Callable[..., str]]:
        """
        Plain functions for any agent framework (LangChain, PydanticAI, ...).
        For the OpenAI / Claude Agent SDKs, prefer ``as_openai_tools()`` /
        ``as_claude_mcp()``.

        Cloud: the full live read tool set, discovered from the PageIndex
        MCP server when this method is called — one function per tool,
        signature and docstring synthesized from the server's schemas, calls
        executed from your process over MCP. Raises PageIndexAPIError if the
        server cannot be reached. Local: the built-in tools over the local
        store, of the same names: they browse, search and read it.

        Each function takes JSON-serializable arguments, returns a JSON
        string (binary results such as ``get_document_image`` as a size
        stub — a string cannot carry an image; the framework adapters
        can), and reports failures inside that JSON instead of raising —
        except a cloud 401/403, a 429/5xx that outlived the bridge's
        retries, an unreachable server or a RATE_LIMITED /
        USAGE_LIMIT_REACHED tool error, which raise PageIndexAPIError.

        Args:
            include_management (bool): Also expose tools that modify the
                library. Local: adds ``remove_document``. Cloud: the URL
                is the gate — the default serves what the read-only
                endpoint (``?tools=read``) registers; True connects to
                the full ``/mcp`` list, with ``remove_document``.
            collection_id (str, optional): Local: the collection the tools
                read, as in ``chat(collection_id=...)``; without it the
                default one, of the documents submitted without a
                collection. An agent reads one, and is not told of others.
        """
        from .agent_tools import build_agent_tools
        return build_agent_tools(self, include_management,
                                 self._tools_collection(collection_id))

    def as_openai_tools(self, include_management: bool = False,
                        hosted: bool = False, *,
                        collection_id: Optional[str] = None) -> list:
        """
        Tools for the OpenAI Agents SDK — pass to ``Agent(tools=...)``
        (or ``openai_agent_config()`` for all the Agent slots in one
        call). In-process cloud tools abort the run on a 401/403, a
        429/5xx that outlived the bridge's retries, an unreachable server
        or a RATE_LIMITED / USAGE_LIMIT_REACHED tool error: the
        framework's AgentsException, the PageIndexAPIError as its
        ``__cause__``.

        Cloud (default): the full live read tool set (search, folders,
        images — as enabled for your key) as function tools, discovered
        from the PageIndex MCP server and executed from your process —
        works with any model backend. The tools are the framework's own
        MCP conversion, so results reach the model in its shapes: text
        as text, images (e.g. ``get_document_image``) as images, except
        on its ``OpenAIChatCompletionsModel``, which keeps only a tool
        result's text; a ``litellm/`` model keeps the images. Pass
        ``hosted=True`` to
        hand the connection to OpenAI instead: one hosted MCP tool, tool
        calls executed server-side (lowest latency; requires an
        OpenAI-hosted model on the Responses API). The framework's own
        ``MCPServerStreamableHttp`` — ``params={"url":
        f"{BASE_URL}/mcp?tools=read", "headers": {"Authorization":
        "Bearer <your PageIndex API key>"}}`` (drop ``?tools=read`` for
        the full tool set) — is the async-native alternative for its
        ``mcp_servers=`` slot.

        Local: the in-process tools, any model backend; ``hosted`` does
        not apply.

        ``openai-agents`` is imported only when this method is called.

        Args:
            include_management (bool): Also expose tools that modify the
                library: ``remove_document``. Default off: on cloud the URL
                is the gate — in-process and ``hosted=True`` alike
                connect to the read-only endpoint (``/mcp?tools=read``);
                True switches to the full ``/mcp`` list.
            hosted (bool): Cloud only — hand the MCP connection to OpenAI
                for server-side tool execution (OpenAI models only).
            collection_id (str, optional): Local: the collection the tools
                read, as in ``chat(collection_id=...)``; without it the
                default one, of the documents submitted without a
                collection. An agent reads one, and is not told of others.
        """
        from .integrations.openai_agents import build_openai_tools
        return build_openai_tools(self, include_management, hosted,
                                  collection=self._tools_collection(collection_id))

    def _local_doc_scope(self, doc_id):
        """doc_id for the tool layer: passed through locally (structural
        allowlist), dropped on cloud — its tools take no allowlist, so
        own-model chat targets at the prompt level only."""
        from .agent_tools import _require_doc_selection
        _require_doc_selection(doc_id)
        if not getattr(self, "api_key", None):
            return doc_id
        return None

    def openai_agent_config(
        self,
        *,
        include_management: bool = False,
        model: Optional[str] = None,
        model_settings: Optional[Any] = None,
        name: str = "PageIndex",
        collection_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Document QA ``Agent`` kwargs for the OpenAI Agents SDK in one
        call::

            agent = Agent(**client.openai_agent_config())

        Sugar over the explicit form — ``agent_instructions`` as the
        instructions and ``as_openai_tools`` as the tools (local mode:
        without page pictures for a model that takes none); clients with a
        configured ``chat_model`` — local mode, or cloud with
        ``chat_model=`` — also carry it (a plain cloud client omits
        ``model`` so the framework default applies). To target a folder,
        a collection or documents, prepend ``folder_context(folder_id)`` /
        ``collection_context(collection_id)`` /
        ``document_context(doc_id)`` to your first message; for a local
        collection or its documents, also pass ``collection_id=`` here,
        or the tools read the default collection. To
        customize further, switch to those methods directly. You run this
        config in your own environment, so its model auth comes from
        there — ``chat_backend`` does not travel with it.

        Prompt caching: OpenAI models cache server-side on their own;
        LiteLLM-routed Claude (Anthropic, Bedrock, Vertex, Foundry) gets
        its cache marks from the bundled ``model_settings``. Pass
        ``model_settings`` here to layer your own on top — your fields
        win and ``extra_args`` merge. Replacing the returned key
        wholesale drops the marks instead.

        Args:
            include_management (bool): Also expose tools that modify the
                library.
            model: Backend model name; overrides the local default. Same
                grammar as ``chat_model`` (LiteLLM names; bare names are
                OpenAI-compatible shorthand).
            model_settings: Your own ``ModelSettings``, merged on top of
                the bundled cache marks; included verbatim when no marks
                apply.
            name (str): Agent display name; in composition it also seeds
                the SDK-derived handoff and ``as_tool`` names.
            collection_id (str, optional): Local: the collection the tools
                read, as in ``chat(collection_id=...)``; without it the
                default one, of the documents submitted without a
                collection. An agent reads one, and is not told of others.
        """
        from .agent_tools import _base_instructions
        config: dict[str, Any] = {
            "name": name,
            "instructions": _base_instructions(self, include_management),
        }
        model = model or (self.chat_model if self._local_chat else None)
        pictures = True
        if model:
            config["model"] = _agents_sdk_model_name(model)
            if config["model"].startswith("litellm/"):
                # The runner resolves this model through LiteLLM in the
                # caller's process, outside our completion helpers.
                from .utils import _mute_litellm_bridge_usage_warning
                _mute_litellm_bridge_usage_warning()
                # Marks follow this lane's routing: the SDK strips litellm/
                # and LiteLLM resolves the rest (bare claude-* → Anthropic);
                # names without the prefix ride the SDK's OpenAI provider.
                from .local_chat import _litellm_claude_marks
                extra_args = _litellm_claude_marks(
                    config["model"].removeprefix("litellm/"))
                if extra_args:
                    from agents import ModelSettings
                    config["model_settings"] = ModelSettings(
                        extra_args=extra_args)
            from .local_chat import _takes_pictures
            pictures = _takes_pictures(model)
        from .integrations.openai_agents import build_openai_tools
        config["tools"] = build_openai_tools(
            self, include_management, pictures=pictures,
            collection=self._tools_collection(collection_id))
        if model_settings is not None:
            marks = config.get("model_settings")
            config["model_settings"] = (marks.resolve(model_settings)
                                        if marks else model_settings)
        return config

    def as_anthropic_tools(self, include_management: bool = False,
                           asynchronous: bool = False, *,
                           collection_id: Optional[str] = None) -> list:
        """
        Runnable tools for the Anthropic SDK's tool runner — pass to
        ``client.beta.messages.tool_runner(tools=...)`` (or
        ``anthropic_runner_config()`` for the whole setup in one call).
        The default flavor is for the sync ``Anthropic`` client; pass
        ``asynchronous=True`` for ``AsyncAnthropic``. For a manual
        ``messages.create`` loop, serialize with
        ``[tool.to_dict() for tool in ...]``. A cloud 401/403, a 429/5xx
        that outlived the bridge's retries, an unreachable server or a
        RATE_LIMITED / USAGE_LIMIT_REACHED tool error raises
        PageIndexAPIError, which the tool runner flattens into an
        is_error result.

        Cloud: the full live read tool set (search, folders, images — as
        enabled for your key), discovered from the PageIndex MCP server
        and executed from your process; the server's input schemas pass
        through verbatim (MCP and the Messages API share the schema
        shape), and results are the Anthropic SDK's own MCP conversion:
        content block lists, text as text and images (e.g.
        ``get_document_image``) as image blocks. The
        server-side alternative is the Messages API's beta
        MCP connector — ``mcp_servers=[{"type": "url", "name":
        "pageindex", "url": f"{BASE_URL}/mcp?tools=read",
        "authorization_token": <your PageIndex API key>}]`` (drop
        ``?tools=read`` for the full tool set) — with no client-side
        tools involved. Local: the in-process tools — the same set
        ``chat(protocol="messages")`` runs internally.

        Requires the ``anthropic`` extra
        (``pip install 'pageindex[anthropic]'``), imported only when this
        method is called.

        Args:
            include_management (bool): Also expose tools that modify the
                library. Local: adds ``remove_document``. Cloud: the URL
                is the gate — the default serves what the read-only
                endpoint (``?tools=read``) registers; True connects to
                the full ``/mcp`` list, with ``remove_document``.
            asynchronous (bool): Build ``beta_async_tool`` runnables for
                ``AsyncAnthropic`` (each tool call runs in a worker
                thread, keeping blocking I/O off your event loop). The
                sync and async runners each accept only their own flavor.
            collection_id (str, optional): Local: the collection the tools
                read, as in ``chat(collection_id=...)``; without it the
                default one, of the documents submitted without a
                collection. An agent reads one, and is not told of others.
        """
        from .integrations.anthropic_sdk import build_anthropic_tools
        return build_anthropic_tools(self, include_management, asynchronous,
                                     collection=self._tools_collection(collection_id))

    def anthropic_runner_config(
        self,
        model: Optional[str] = None,
        *,
        include_management: bool = False,
        asynchronous: bool = False,
        max_tokens: Optional[int] = None,
        max_turns: Optional[int] = None,
        thinking: Optional[dict] = None,
        collection_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Document QA ``tool_runner`` kwargs for the Anthropic SDK in one
        call — only your ``messages`` remain::

            runner = anthropic_client.beta.messages.tool_runner(
                **client.anthropic_runner_config(model="claude-sonnet-5-5"),
                messages=[{"role": "user", "content": "..."}],
            )

        Sugar over the explicit form — ``agent_instructions`` as the
        system prompt and ``as_anthropic_tools`` as the tools — plus the
        ``max_tokens`` default and 10-turn ``max_iterations`` bound
        ``chat(protocol="messages")`` uses,
        and a top-level ``cache_control`` so each loop turn re-reads the
        growing prompt from cache (pop the key if you place your own
        breakpoints — the API allows four; a ``bedrock/`` model omits it,
        as Bedrock's InvokeModel integration rejects it for Sonnet 4.5 and
        Opus 4.5). Unlike the chat lane,
        ``system`` here is the bare instructions string, without the chat
        header or its block-level breakpoint. To target a folder, a
        collection or documents, prepend ``folder_context(folder_id)`` /
        ``collection_context(collection_id)`` /
        ``document_context(doc_id)`` to your first message; for a local
        collection or its documents, also pass ``collection_id=`` here,
        or the tools read the default collection. To
        customize further, switch to those methods directly.

        Args:
            model: Model name, routing prefixes (``litellm/``,
                ``anthropic/``, ``bedrock/``, ``vertex_ai/``,
                ``azure_ai/``) stripped — your client is the transport
                and judges the id, so pair a routed prefix with that
                channel's own client class (``AnthropicBedrock``,
                ``AnthropicVertex``, ``AnthropicFoundry``). Unset: a
                ``chat_model`` you set carries over; the stock default
                raises rather than being sent.
            include_management (bool): Also expose tools that modify the
                library.
            asynchronous (bool): Build async runnables for
                ``AsyncAnthropic``.
            max_tokens: Per-turn output budget; default 8192.
            max_turns: Agent-loop bound; default 10.
            thinking: Anthropic ``thinking`` config, included in the
                kwargs; an enabled budget also lifts the ``max_tokens``
                default above it. Pass it here, not alongside the
                unpacked config, so the default stays valid.
            collection_id (str, optional): Local: the collection the tools
                read, as in ``chat(collection_id=...)``; without it the
                default one, of the documents submitted without a
                collection. An agent reads one, and is not told of others.
        """
        from .agent_tools import _base_instructions
        from .local_chat import _default_max_tokens, _validate_max_turns
        _validate_max_turns(max_turns)
        if not model and self._chat_model_stock:
            raise _needs_model("anthropic_runner_config()")
        model = model or self.chat_model
        if not model:
            # A cleared chat_model ('' or None) configures nothing —
            # same refusal as the stock default, never a {'model': ''}.
            raise _needs_model("anthropic_runner_config()")
        from .integrations.claude_agent_sdk import is_claude_code
        if is_claude_code(model):
            raise PageIndexAPIError(
                "claude-code/ models run on Claude Code; "
                "anthropic_runner_config() drives the Anthropic API — pass "
                "an API model, or use claude_agent_config() for your Claude "
                "Code login.")
        model, route = _claude_wire(model, "anthropic_runner_config()")
        return {
            "model": model,
            "max_tokens": (max_tokens if max_tokens is not None
                           else _default_max_tokens(thinking)),
            "system": _base_instructions(self, include_management),
            "tools": self.as_anthropic_tools(include_management, asynchronous,
                                             collection_id=collection_id),
            "max_iterations": max_turns if max_turns is not None else 10,
            **({"thinking": thinking} if thinking is not None else {}),
            **({} if route == "bedrock"
               else {"cache_control": {"type": "ephemeral"}}),
        }

    def as_claude_mcp(self, include_management: bool = False, *,
                      server_name: str = "pageindex",
                      collection_id: Optional[str] = None):
        """
        ``mcp_servers`` entry for the Claude Agent SDK: an in-process SDK
        MCP server, in both modes (requires ``claude-agent-sdk``;
        ``pip install 'pageindex[claude]'``).

        Cloud: a relay to the PageIndex MCP server — its tools,
        instructions and resources, fetched live for each session — that
        keeps the API key off the Claude Code CLI's command line (where a
        remote server config would carry it, readable by any local
        process). ``include_management`` picks the endpoint: the
        default relays the read-only one (``/mcp?tools=read``: the server
        registers only read-only tools), ``True`` the full tool set.
        Local: the agent tools over the local store, gated the same way at
        registration, reading the collection ``collection_id`` or, without
        it, the default one, of the documents submitted without a
        collection. ``server_name`` names the server — match it to the
        key you register the entry under.

        Cloud hosts that surface MCP server instructions receive the tool
        guidance natively — not the client's ``instructions``, which only
        ``system_prompt`` carries; passing both duplicates the guidance
        (harmless). ``system_prompt`` stays the recommended channel: it is
        guaranteed delivery, whole (Claude Code hands the model at most
        4,096 characters of a server's instructions), and the only channel
        local mode has.

        Usage (or ``claude_agent_config()`` for the whole bundle in one
        call)::

            options = ClaudeAgentOptions(
                system_prompt=client.agent_instructions(),
                mcp_servers={"pageindex": client.as_claude_mcp()},
                # Pre-approval only — the server itself is already gated.
                allowed_tools=["mcp__pageindex"],
                max_buffer_size=16 * 2**20,  # room for page pictures
            )
        """
        from .integrations.claude_agent_sdk import build_claude_mcp
        return build_claude_mcp(self, include_management,
                                server_name=server_name,
                                collection=self._tools_collection(collection_id))

    def claude_agent_config(
        self,
        *,
        include_management: bool = False,
        server_name: str = "pageindex",
        model: Optional[str] = None,
        collection_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Document QA ``ClaudeAgentOptions`` kwargs in one call::

            options = ClaudeAgentOptions(**client.claude_agent_config())

        Sugar over the explicit form — the managed system prompt
        (``agent_instructions``) and the server entry (``as_claude_mcp``,
        itself the tool gate) with its ``allowed_tools`` pre-approval,
        one ``include_management`` and ``server_name`` applied
        everywhere, and ``max_buffer_size``, room for page pictures;
        a chosen model adds ``model`` (and its route's ``env``
        switch) — those keys are then taken, so pop them from
        the result before passing your own ``model=``, ``env=`` or
        ``max_buffer_size=`` alongside the unpack. To target a folder, a collection or
        documents, prepend ``folder_context(folder_id)`` /
        ``collection_context(collection_id)`` /
        ``document_context(doc_id)`` to your prompt; for a local
        collection or its documents, also pass ``collection_id=`` here,
        or the tools read the default collection. To customize (your own system prompt, extra
        servers), switch to those methods directly.

        Args:
            include_management (bool): Also allow tools that modify the
                library.
            server_name (str): Key the server is registered under;
                locally also the name the SDK server declares.
            model (str, optional): Claude model, in the client's spelling
                or the SDK's own (aliases included) — routing prefixes
                are stripped and the SDK judges the id. A ``bedrock/``,
                ``vertex_ai/``, or ``azure_ai/`` prefix also rides along
                as that channel's ``CLAUDE_CODE_USE_*`` env switch, set
                to ``"1"`` — only that one: other switches in your
                environment stay yours, weighed by the CLI's own rules.
                ``anthropic/`` and bare spellings name a model, not a
                channel, and leave ``env`` out. ``claude-code/`` keeps
                your Claude Code login: the bare alias, with ``env``
                blanking ``ANTHROPIC_API_KEY``, ``ANTHROPIC_AUTH_TOKEN``
                and ``ANTHROPIC_BASE_URL``. Unset: a ``chat_model``
                you set is forwarded as written; the stock default, like
                a managed-chat client, leaves the SDK's own default in
                place.
            collection_id (str, optional): Local: the collection the tools
                read, as in ``chat(collection_id=...)``; without it the
                default one, of the documents submitted without a
                collection. An agent reads one, and is not told of others.
        """
        from .agent_tools import _base_instructions
        from .integrations.claude_agent_sdk import (
            CLAUDE_CODE_PREFIX, MAX_BUFFER_SIZE, SUBSCRIPTION_ENV, is_claude_code)
        # The stock default is not a choice: leave the SDK's own model.
        if not model and not self._chat_model_stock:
            model = self.chat_model
        route = None
        subscription = is_claude_code(model)
        if subscription:
            # already your Claude Code login: the bare alias, with no API
            # key or base URL from the environment rerouting it
            model = model.removeprefix(CLAUDE_CODE_PREFIX)
        if model or subscription:
            model, route = _claude_wire(model, "claude_agent_config()")
        return {
            "system_prompt": _base_instructions(self, include_management),
            "mcp_servers": {server_name: self.as_claude_mcp(
                include_management, server_name=server_name,
                collection_id=collection_id)},
            # Pre-approval only — the server itself is already gated (the
            # read-only endpoint on cloud, the registered set locally).
            "allowed_tools": [f"mcp__{server_name}"],
            "max_buffer_size": MAX_BUFFER_SIZE,
            **({"model": model} if model else {}),
            # Claude Code picks its transport from env switches; a route
            # prefix rides along as that one switch (the SDK merges env
            # over the inherited environment). Only the chosen switch:
            # the rest of the caller's environment is the caller's, and
            # how the CLI weighs its own switches is the CLI's business.
            **({"env": dict(SUBSCRIPTION_ENV)} if subscription
               else {"env": {_ROUTE_ENV[route]: "1"}}
               if route in _ROUTE_ENV else {}),
        }

    def agent_instructions(self, *, include_management: bool = False) -> str:
        """
        Orchestration guidance for document QA agents — pass as the agent's
        system prompt (or append to your own).

        Cloud: the live instructions the PageIndex MCP server serves for
        your key's tool set, fetched over the same session as
        ``agent_tools()`` — server-side guidance updates arrive without an
        SDK release. Raises PageIndexAPIError if the server cannot be
        reached. Local: the built-in guidance for the in-process tools.
        The client's ``instructions``, if set, follow the guidance.

        Static by design: document targeting is conversation content, not
        guidance — see ``document_context()``.

        ``include_management``: fetch the guidance for the full tool set,
        matching tools built with ``include_management=True`` (cloud;
        local guidance is a single set).
        """
        from .agent_tools import _base_instructions
        return _base_instructions(self, include_management)

    def document_context(self, doc_id: Union[str, list[str]],
                         collection_id: Optional[str] = None) -> str:
        """
        Document targeting text for the first user message: the target
        documents' names and metadata, and the directive to work within
        them. ``chat(doc_id=...)`` places it for you; on the framework
        routes you own the conversation, so lead with it yourself::

            Runner.run_sync(agent, [
                {"role": "user", "content": client.document_context(doc_id)},
                {"role": "user", "content": question},
            ])

        (or prepend it to the prompt text where the framework takes a
        string). Conversation content, not system prompt: it varies per
        request, so keeping it out of the system prompt leaves the cached
        prefix stable.

        ``doc_id``: a document ID or list of IDs, as in ``chat``. Raises
        PageIndexAPIError if a document does not exist. ``collection_id``,
        local only: the collection the documents are in, the same as the
        agent's tools are given. It must be given for documents of a
        collection: the tools find them by their path there, and in another
        collection that path may be another document's.
        """
        from .agent_tools import doc_targeting_block
        if doc_id is None:
            raise PageIndexAPIError("doc_id must be a string or a list of "
                                    "strings.")
        given = self._tools_collection(collection_id)
        block = cast(str, doc_targeting_block(self, doc_id))
        if not getattr(self, "api_key", None):
            place = self.get_document(
                doc_id if isinstance(doc_id, str) else doc_id[0])["collectionId"]
            if place != given:
                raise PageIndexAPIError(
                    "The documents were submitted without a collection: leave "
                    "collection_id out, here and for the agent's tools." if place is None
                    else f"The documents are in a collection: pass collection_id={place!r}, "
                    "here and for the agent's tools, which read one collection.",
                    status_code=400)
        return block

    def citation_prompt(self, format: str = "page") -> str:
        """
        The citation discipline for cited answers — grounding rules plus
        how each citation is written — as served by the PageIndex MCP
        server's ``cited_answer`` prompt — what own-model
        ``chat(citations=...)`` adds. Fetch it here to append to
        ``agent_instructions()`` for an agent you build with a framework —
        it is guidance, so it belongs in the system prompt.

        ``format`` picks how a citation is written: ``"page"`` (the
        ``<cite doc= page= block=/>`` tags PageIndex chat writes and
        renders — the default), ``"box"`` (the same tags, a
        page-level one also naming the part of the page as
        ``box="x0,y0,x1,y1"``) or ``"markdown"`` (a bracketed
        ``[doc, p. N]`` reference, for hosts that strip tags); a format
        the server does not serve raises. ``"cite"`` and
        ``"cite_with_boxes"``, the earlier names of ``"page"`` and
        ``"box"``, still work and warn. Local documents: the SDK's
        frozen copy of the same prompt; their page content has no blocks.
        """
        from .agent_tools import fetch_citation_prompt
        return fetch_citation_prompt(self, _citation_format(format or "page"))

    def get_citations(
        self,
        answer: str,
        doc_id: Optional[Union[str, list[str]]] = None,
        collection_id: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """
        The citations in a cited answer, each with the id of the document
        it names and, for a block-level citation on a cloud document, the
        block behind it from ``get_block()`` — page, bounding box, type and
        content: the managed chat's ``citations`` entries, plus ``doc_id``
        and the block's ``text``. Reads both tag formats PageIndex chat
        writes: ``<cite doc= page= block=/>`` (own-model
        ``chat(citations=True)``) and ``<doc=…;page=…;block=…>`` (the
        managed chat). The markdown format of
        ``citation_prompt()`` is prose for readers and is not parsed.

        Args:
            answer (str): The answer text, tags included.
            doc_id (str | list[str], optional): The documents the answer
                was about — what ``chat(doc_id=...)`` took. Citations name
                documents by name or by library path
                (``Research/2024/Q3.pdf``), and the ids come from here;
                without it they are looked up in what ``list_documents()``
                lists. With it, a cited path that none of them is at matches
                by its file name. Two documents sharing a cited name raise
                PageIndexAPIError naming both ids: pass ``doc_id`` to pick.
            collection_id (str, optional): The collection the answer was
                about, what ``chat(collection_id=...)`` took: its documents
                alone are looked up. Not with ``doc_id``.

        Returns:
            list: One dict per distinct citation: ``{'document', 'doc_id',
            'page'}`` for a page-level citation, plus ``'box'`` when it
            names the part of the page (``[x0, y0, x1, y1]``, fractions of
            the page's width and height from its top left), or ``'block_id'`` and
            the block's fields as ``get_block()`` returns them (``'bbox'``,
            ``'block_type'``, ...) for a block-level one. A document not in
            the library keeps ``doc_id: None``; a block the document does
            not have (a model's slip), or that cannot be looked up (local
            mode, a document you cannot read), keeps its citation without
            a bbox.
        """
        if not isinstance(answer, str):
            raise PageIndexAPIError("answer must be a str — the answer text "
                                    "with its citation tags.")
        if doc_id is not None and not isinstance(doc_id, (str, list)):
            raise PageIndexAPIError("doc_id must be a string or a list of "
                                    "strings.")
        if doc_id is not None and not doc_id:
            raise PageIndexAPIError("doc_id is empty. Pass the answer's "
                                    "document ids, or omit doc_id to "
                                    "resolve against your library.")
        if doc_id is not None and collection_id is not None:
            raise PageIndexAPIError("doc_id and collection_id both say what the "
                                    "answer was about: pass one of them.")
        citations = _parse_citations(answer)
        if not citations:
            return []
        cloud = bool(getattr(self, "api_key", None))
        if doc_id is not None:
            doc_ids = [doc_id] if isinstance(doc_id, str) else doc_id
            docs = [{**self.get_document(one_id), "id": one_id}
                    for one_id in dict.fromkeys(doc_ids)]
        else:
            from .agent_tools import _all_documents
            docs = _all_documents(self, collection_id=collection_id)
        names: dict[str, list[str]] = {}
        paths: dict[str, list[str]] = {}
        for doc in docs:
            for known, key in ((names, "name"), (paths, "path")):
                if doc.get(key) and doc.get("id"):
                    known.setdefault(doc[key], []).append(doc["id"])
        resolved: list[dict[str, Any]] = []
        for citation in citations:
            cited = citation["document"]
            ids = paths.get(cited, [])
            # A cloud answer may name a document in a folder by its name alone.
            if cloud or not ids:
                ids = ids + names.get(cited, [])
            if not ids and doc_id is not None:
                # A path none of them has, as when it was moved since, matches
                # by its file name within the scoped documents.
                ids = names.get(cited.rsplit("/", 1)[-1], [])
            ids = list(dict.fromkeys(ids))
            if len(ids) > 1:
                raise PageIndexAPIError(
                    f"{citation['document']!r} names {len(ids)} documents "
                    f"({', '.join(ids)}) — pass doc_id= to pick one.")
            entry: dict[str, Any] = {"document": citation["document"],
                                     "doc_id": ids[0] if ids else None,
                                     "page": citation["page"]}
            if "box" in citation:
                entry["box"] = citation["box"]
            block_id = citation.get("block_id")
            if block_id:
                entry["block_id"] = block_id
                if entry["doc_id"]:
                    try:
                        entry.update(self.get_block(entry["doc_id"], block_id))
                    except PageIndexAPIError as exc:
                        # Local raises carry no status; 429/5xx propagate.
                        if exc.status_code not in (None, 403, 404):
                            raise
            resolved.append(entry)
        return resolved

    def resolve_citations(
        self,
        answer: str,
        doc_id: Optional[Union[str, list[str]]] = None,
        collection_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Display-ready citations: the answer text with citation tags
        replaced by numbered markdown links, and each citation's full
        data from ``get_citations()`` plus an anchor and index.

        Tags (``<cite doc= page= block=/>`` and ``<doc=…;page=…>``)
        become ``[[1]](#pageindex-citation-01)``, one number per distinct
        citation, so a repeated citation reuses its number. The host
        renders the anchor targets from the ``anchor`` field.

        Args:
            answer (str): The answer text, tags included.
            doc_id (str | list[str], optional): As in ``get_citations()``.
            collection_id (str, optional): As in ``get_citations()``.

        Returns:
            dict: ``{'answer': str, 'citations': list}`` where each
            citation carries ``'anchor'``, ``'index'`` and the fields
            ``get_citations()`` returns (``'document'``, ``'doc_id'``,
            ``'page'``, ``'box'`` when the tag names one, and for
            block-level citations ``'block_id'`` plus,
            when the block could be read, ``'bbox'``, ``'block_type'``,
            ``'text'``).
        """
        entries = self.get_citations(answer, doc_id=doc_id, collection_id=collection_id)
        index: dict[Any, int] = {
            (c["document"], c["page"], c.get("block_id"),
             tuple(c["box"]) if "box" in c else None): i
            for i, c in enumerate(_parse_citations(answer), 1)}

        def link(m: re.Match) -> str:
            i = index.get(_citation_key(m))
            if not i:
                return m.group(0)
            return (f"[[{i}]](#pageindex-citation-{i:02d})"
                    f"{m.groupdict().get('inner') or ''}")

        return {
            "answer": _CITE_TAG_RE.sub(link, _OLD_CITATION_RE.sub(link, answer)),
            "citations": [{"anchor": f"pageindex-citation-{i:02d}", "index": i,
                           **entry} for i, entry in enumerate(entries, 1)],
        }

    def folder_context(self, folder_id: Optional[str] = None, *,
                       path: Optional[str] = None,
                       collection_id: Optional[str] = None) -> str:
        """
        Folder targeting text for the first user message, placed as
        ``document_context`` is (and ahead of it, the managed chat's
        order): the folder's name and metadata, and the directive to
        discover its documents there, rendered as the managed chat renders
        its own ``folder_id``. ``chat()`` places it for you, and takes the
        folder the same way: its ``path``, like ``"2024/Q3"``, or its
        ``folder_id``; for a folder of a collection, its ``path`` there with
        ``collection_id``, which a local agent's tools take too. ``"root"`` is the library itself: ``""``, nothing
        to place, as the managed chat places nothing for it. Raises
        PageIndexAPIError if the folder does not exist.
        """
        from .agent_tools import collection_targeting_block, folder_targeting_block
        if collection_id is not None:
            if path is None or folder_id is not None:
                raise PageIndexAPIError(
                    "A collection's folder is named by its path: pass path with "
                    "collection_id, without folder_id. For the whole collection, "
                    "call collection_context().")
            return cast(str, collection_targeting_block(self, collection_id, path)[0])
        if path is not None:
            folder_id = self._folder_at(path, folder_id) or "root"
        if folder_id is None:
            raise PageIndexAPIError("Pass the folder's path or folder_id.")
        return folder_targeting_block(self, folder_id) or ""

    def collection_context(self, collection_id: Optional[str] = None) -> str:
        """
        What a collection holds, as text for the first user message, placed
        as ``document_context`` is: its name and description, how the tools
        list and search it, its folders, and its documents' metadata fields
        with their values, so that your agent need not call a tool to find
        out. It changes as documents are added. Local: without
        ``collection_id``, the default collection; give the agent's tools
        the same ``collection_id``, as ``chat(collection_id=...)`` does. Cloud:
        it steers the agent, whose tools still reach your other documents.
        Raises PageIndexAPIError if the collection does not exist.
        """
        from .agent_tools import collection_block
        if collection_id is None and getattr(self, "api_key", None):
            raise PageIndexAPIError("collection_id must be a non-empty string.")
        return collection_block(self, collection_id)

    # ---------- FOLDER MANAGEMENT ----------

    def create_folder(
        self,
        name: str,
        description: Optional[str] = None,
        parent_folder_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Create a folder (workspace). A name another folder in the same place
        has raises PageIndexAPIError (HTTP 400).

        Args:
            name (str): The folder's name, or its path, ``"Research/2024"``:
                a folder of it that is not there yet is created too.
            description (str, optional): What the folder holds.
            parent_folder_id (str, optional): The ID of the folder to create
                it in. Without it, a top-level folder.

        Returns:
            dict: {'folder': {'id', 'name', 'description', 'parent_folder_id',
            'created_at', 'file_count', 'children_count'}}. Local mode keeps
            no 'created_at': it is None.
        """
        if "/" in name or "\\" in name:
            from .local_api import _collection_path
            *above, name = _collection_path(name, "Failed to create folder").split("/")
            there = {(row.get("parent_folder_id"), row["name"]): row["id"]
                     for row in self._api.list_folders()["folders"]} if above else {}
            for parent in above:
                inside = None if parent_folder_id == "root" else parent_folder_id
                parent_folder_id = (
                    there.get((inside, parent))
                    or there.get((inside, normalize_filename(parent)))
                    or self._api.create_folder(
                        name=parent, parent_folder_id=inside)["folder"]["id"])
        return self._api.create_folder(
            name=name, description=description, parent_folder_id=parent_folder_id,
        )

    def list_folders(self, parent_folder_id: Optional[str] = None,
                     collection_id: Optional[str] = None) -> dict[str, Any]:
        """
        List folders.

        Args:
            parent_folder_id (str, optional): A folder's ID, for its
                subfolders; "root" for the top-level folders alone. Without
                it, every folder.
            collection_id (str, optional): List a collection's folders, every
                one at any depth. Not with ``parent_folder_id`` (HTTP 400).

        Returns:
            dict: {'folders': [...], 'total'}; each folder has its 'path' and
            'document_count', the documents in it and in the folders below it.
            A folder of the library also has 'id', 'name', 'description',
            'parent_folder_id', 'created_at', 'updated_at' and
            'children_count'. Local mode keeps no times: both are None. Its
            'file_count', without the folders below, is there for code from
            before 'document_count'.
        """
        if collection_id is not None:
            if parent_folder_id is not None:
                raise PageIndexAPIError(
                    "Failed to list folders: a collection's folders have no IDs: "
                    "pass collection_id without parent_folder_id.", status_code=400)
            return self._api.list_collection_folders(collection_id)
        listing = self._api.list_folders(parent_folder_id=parent_folder_id)
        every = (listing if parent_folder_id is None
                 else self._api.list_folders())["folders"]
        by_id = {row["id"]: row for row in [*every, *listing["folders"]]}
        above: dict[str, list[str]] = {}  # each folder's IDs, itself first
        for folder_id in by_id:
            chain, current = [], folder_id
            while current in by_id and current not in chain:
                chain.append(current)
                current = by_id[current].get("parent_folder_id")
            above[folder_id] = chain
        counts: Counter = Counter()
        for folder_id, chain in above.items():
            counts.update(dict.fromkeys(chain, by_id[folder_id].get("file_count") or 0))
        return {**listing, "folders": [
            {**row, "path": "/".join(by_id[one]["name"] for one in reversed(above[row["id"]])),
             "document_count": counts[row["id"]]}
            for row in listing["folders"]]}

    def update_folder(self, folder_id: Optional[str] = None, path: Optional[str] = None,
                      *, new_path: Optional[str] = None, description: Optional[str] = None,
                      collection_id: Optional[str] = None) -> dict[str, Any]:
        """
        Rename a folder or move it, with everything in it, or change its
        description. Its documents keep their IDs, and the folder keeps its
        own; their paths change, and the old ones are gone.

        Args:
            folder_id (str, optional): The folder's ID.
            path (str, optional): Its path instead, ``"2024/Q3"``.
            new_path (str, optional): The path it gets: ``"2024/Q4"`` renames
                ``"2024/Q3"``, and ``"Archive/Q3"`` moves it. A folder is never
                merged with one that is there (HTTP 409) nor moved into itself
                (HTTP 400). In the library the folder to move it to has to
                exist (HTTP 404), and in the cloud its documents' metadata has
                to fit the fields declared there (HTTP 400).
            description (str, optional): What the folder holds.
            collection_id (str, optional): With ``path``, a folder of the
                collection, which has no description.

        Returns:
            dict: {'folder': {'id', 'name', 'description',
            'parent_folder_id'}}; of a collection, {'collection_id', 'path',
            'document_count'}: its new path and the documents in it.
        """
        from .local_api import _collection_path
        prefix = "Failed to update folder"
        if collection_id is not None:
            if path is None or new_path is None or (
                    folder_id is not None or description is not None):
                raise PageIndexAPIError(
                    f"{prefix}: a folder of a collection has a path and no more: pass "
                    "path and new_path with collection_id.", status_code=400)
            return self._api.move_collection_folder(collection_id, path, new_path)
        if path is not None:
            folder_id = self._folder_at(path, folder_id)
        if folder_id is None:
            raise PageIndexAPIError(
                f"{prefix}: pass the path or folder_id of one folder, not of the "
                "library itself.", status_code=400)
        name = parent_folder_id = None
        if new_path is not None:
            above, _, name = _collection_path(new_path, prefix).rpartition("/")
            parent_folder_id = self._folder_id(above) if above else "root"
        return self._api.update_folder(folder_id, name, description, parent_folder_id)

    def delete_folder(self, folder_id: Optional[str] = None, path: Optional[str] = None,
                      collection_id: Optional[str] = None) -> dict[str, Any]:
        """
        Delete a folder, with every document and subfolder in it. A document
        still queued or processing stays, with its folder, while the rest is
        deleted, and PageIndexAPIError (HTTP 409) is raised: call again once
        it has finished.

        Args:
            folder_id (str, optional): The folder's ID.
            path (str, optional): Its path instead, ``"2024/Q3"``. ``"/"``,
                everything there is, raises PageIndexAPIError (HTTP 400).
            collection_id (str, optional): With ``path``, delete that folder of
                the collection.

        Returns:
            dict: {'folder_id', 'deleted': True, 'deleted_documents',
            'deleted_folders', 'surviving_folders'}; of a collection,
            {'collection_id', 'path', 'deleted': True, 'deleted_documents'}.
        """
        prefix = "Failed to delete folder"
        if collection_id is not None:
            from .agent_tools import _all_documents
            from .local_api import _collection_path
            place = _collection_path(path or "", prefix)
            if folder_id is not None or not place:
                raise PageIndexAPIError(
                    f"{prefix}: pass the path of a folder of the collection; "
                    "delete_collection() deletes the whole of it.", status_code=400)
            documents = [doc for doc in _all_documents(
                self, collection_id=collection_id, path=place, recursive=True)
                if doc["path"] != place]
            if not documents:
                raise PageIndexAPIError(
                    f"{prefix}: no folder at path {place!r} in this collection.",
                    status_code=404)
            busy = []
            for doc in documents:
                try:
                    self._api.delete_document(doc["id"])
                except PageIndexAPIError as exc:
                    if exc.status_code == 409:
                        busy.append(doc["path"])
                    elif exc.status_code != 404:  # deleted meanwhile
                        raise
            if busy:
                raise PageIndexAPIError(
                    f"{prefix}: {len(busy)} of its {len(documents)} documents are still "
                    f"processing, {busy[0]!r} first: call again once they have "
                    "finished. The rest are deleted.", status_code=409)
            return {"collection_id": collection_id, "path": place, "deleted": True,
                    "deleted_documents": len(documents)}
        if path is not None:
            folder_id = self._folder_at(path, folder_id)
        if folder_id is None:
            raise PageIndexAPIError(
                f"{prefix}: pass the path or folder_id of one folder, not of the "
                "library itself.", status_code=400)
        return self._api.delete_folder(folder_id=folder_id)

    # ---------- COLLECTION MANAGEMENT ----------

    def create_collection(
        self,
        name: str,
        description: Optional[str] = None,
        metadata_schema: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """
        Create a collection: a flat set of documents beside the folders, with
        metadata fields of its own. A document is stored in a folder or in one
        collection (``submit_document(collection_id=...)``). A name another of
        your collections has raises PageIndexAPIError (HTTP 409), as does
        "default" locally: that is the collection of the documents submitted
        without one.

        Args:
            name (str): The collection's name.
            description (str, optional): What it holds.
            metadata_schema (dict, optional): The metadata fields its documents
                may have, e.g. ``{"fields": {"year": {"type": "number",
                "description": "Fiscal year"}}}``; type is "string", "number" or
                "boolean". ``metadata`` with another field or type is then
                refused (HTTP 400); a document may leave any field out. Without
                it, the collection learns its fields from its documents'
                metadata. ``get_collection(...)["metadata_schema"]`` of another
                collection can be given as it is.

        Returns:
            dict: {'collection': {'id', 'name', 'description'}}.
        """
        fields = None
        if metadata_schema is not None:
            fields = (metadata_schema.get("fields")
                      if isinstance(metadata_schema, dict) else None)
            if not isinstance(fields, dict):
                raise PageIndexAPIError(
                    "Failed to create collection: metadata_schema must be "
                    '{"fields": {...}}, e.g. {"fields": {"year": {"type": "number"}}}.')
        return self._api.create_collection(
            name=name, description=description, fields=fields)

    def update_collection(self, collection_id: str, *, name: Optional[str] = None,
                          description: Optional[str] = None) -> dict[str, Any]:
        """
        Rename a collection, or change its description. Its ID stays, and so
        do its documents and its metadata fields. A name another of your collections has raises
        PageIndexAPIError (HTTP 409).

        Returns:
            dict: {'collection': {'id', 'name', 'description'}}.
        """
        return self._api.update_collection(collection_id, name, description)

    def list_collections(self) -> dict[str, Any]:
        """
        List collections, newest first.

        Returns:
            dict: {'collections': [...], 'total'}; each collection is {'id',
            'name', 'description', 'metadata_schema', 'created_at',
            'document_count'}.
        """
        return self._api.list_collections()

    def get_collection(self, collection_id: str) -> dict[str, Any]:
        """
        Get one collection, as ``list_collections()`` gives it: {'id',
        'name', 'description', 'metadata_schema', 'created_at',
        'document_count'}. Raises PageIndexAPIError if you have no such
        collection.
        """
        for collection in self._api.list_collections()["collections"]:
            if collection["id"] == collection_id:
                return collection
        raise PageIndexAPIError(
            f"Collection not found: {collection_id}", status_code=404)

    def get_collection_id(self, name: str) -> str:
        """
        Look up a collection's ID by its name, in any case. Raises
        PageIndexAPIError if no collection has that name.
        """
        wanted = unicodedata.normalize("NFC", name.strip()).casefold()
        for collection in self._api.list_collections()["collections"]:
            if unicodedata.normalize("NFC", collection["name"]).casefold() == wanted:
                return collection["id"]
        raise PageIndexAPIError(
            f"No collection named {name!r} found.", status_code=404)

    def delete_collection(self, collection_id: str) -> dict[str, Any]:
        """
        Delete a collection and every document in it. A document still
        queued or processing stays, with the collection, while the rest is
        deleted, and PageIndexAPIError (HTTP 409) is raised: call again once
        it has finished.

        Returns:
            dict: {'collection_id', 'deleted': True, 'deleted_documents'}.
        """
        return self._api.delete_collection(collection_id=collection_id)

    # ---------- METADATA SCHEMAS ----------

    def create_metadata_schema(
        self,
        folder_id: Optional[str] = None,
        fields: Optional[dict[str, Any]] = None,
        *,
        collection_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Cloud-only; in both modes, a new collection takes its fields as
        ``create_collection(metadata_schema=...)``.

        Declare the metadata fields of a collection (``collection_id=``), or,
        with ``folder_id="root"``, of every document that is in none. A
        collection's documents follow only the collection's fields; declaring
        them replaces the ones it learned from its documents' metadata. Chat's
        metadata search filters, sorts and counts documents by these fields.
        ``metadata`` on a document may use only the fields of its place, with
        their types (HTTP 400 otherwise); a document may leave any of them
        out. A top-level folder (workspace) can have fields of its own too,
        which its documents and its subfolders' follow in place of the
        account's.
        Declaring also removes, from the documents these fields apply to, the
        metadata keys they don't declare or declare with another type;
        matching keys stay. Set once: a second call on the same folder or
        collection raises PageIndexAPIError (HTTP 409); to change the fields,
        call ``delete_metadata_schema()``, then declare them again.

        Args:
            folder_id (str, optional): "root", or a top-level folder's ID.
            fields (dict): Field name to spec, e.g.
                ``{"year": {"type": "number", "description": "Fiscal year"}}``;
                type is "string", "number" or "boolean".
            collection_id (str, optional): Collection ID, in place of
                ``folder_id``.

        Returns:
            dict: {'folder_id', 'schema'}; for a collection,
            {'collection_id', 'schema'}. 'schema' is {'fields': ...}.
        """
        return self._require_cloud(
            "create_metadata_schema is cloud-only — locally, a collection's fields "
            "are declared when it is made: create_collection(metadata_schema=...)."
        ).create_metadata_schema(
            folder_id=folder_id, fields=fields, collection_id=collection_id,
        )

    def get_metadata_schema(
        self,
        folder_id: Optional[str] = None,
        *,
        collection_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Get the metadata fields that apply to a folder's documents: from its
        top-level folder's schema, else the account's (``"root"``) schema.
        ``schema`` is None when neither has one; ``inherited`` is True when
        the fields come from a parent folder or the account. Folders are
        cloud-only here. With ``collection_id=``, or locally with nothing for
        the default collection: the collection's own fields, declared or learned
        (``schema['learned']`` is True), None when it has neither, counted
        from its documents that have not failed: ``documents`` is how many
        there are, and each field gives how many carry it (``documents``), a
        number's ``min`` and ``max``, and a string's 20 commonest ``values``
        as ``{'value', 'documents'}``; counts adding up to less than the
        field's ``documents`` mean more values exist.

        Args:
            folder_id (str, optional): Any folder ID, or "root" for the
                account-level fields alone. Cloud-only.
            collection_id (str, optional): Collection ID, in place of
                ``folder_id``.

        Returns:
            dict: {'folder_id', 'workspace_id', 'inherited', 'schema'}; for a
            collection, {'collection_id', 'documents', 'schema'}.
        """
        return self._api.get_metadata_schema(folder_id=folder_id,
                                             collection_id=collection_id)

    def delete_metadata_schema(
        self,
        folder_id: Optional[str] = None,
        *,
        collection_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Cloud-only. Delete the metadata fields declared on a collection
        (``collection_id=``), on the account with ``folder_id="root"``, or on
        a top-level folder (workspace), so they can be declared again with
        ``create_metadata_schema()``. It deletes only
        what this folder itself declares, and ``deleted`` is True even when
        that was nothing. A top-level folder's documents then fall back to the
        account's fields; to allow no metadata at all, declare
        ``create_metadata_schema(folder_id, {})``, which removes the metadata
        they carry. Documents keep their metadata until fields are declared
        again; a collection learns its fields again from that metadata. Where
        no fields are left, documents take none.

        Args:
            folder_id (str, optional): "root", or a top-level folder's ID.
            collection_id (str, optional): Collection ID, in place of
                ``folder_id``.

        Returns:
            dict: {'folder_id', 'deleted': True}; for a collection,
            {'collection_id', 'deleted': True}.
        """
        return self._require_cloud(
            "delete_metadata_schema is cloud-only — a local collection keeps the "
            "fields it was made with."
        ).delete_metadata_schema(folder_id=folder_id, collection_id=collection_id)

    # ---------- PATH HELPERS ----------

    def _folder_paths(self) -> dict[str, str]:
        return {row["id"]: row["path"] for row in self.list_folders()["folders"]}

    def get_document_path(self, doc_id: str) -> str:
        """
        Cloud-only: locally, ``get_document(doc_id)["path"]`` is it. A
        document's path: its folder's path and its name, e.g.
        ``"Research/Papers/attention.pdf"``. Just the name when the
        document sits outside the API's folders, as at the library root. Of
        a document in a collection, its path there.
        """
        self._require_cloud(
            'get_document_path is cloud-only: locally, get_document(doc_id)["path"] '
            "is it.")
        doc = self.get_document(doc_id)
        if doc.get("path"):  # that of one in a collection
            return doc["path"]
        folder = doc.get("folderId") and self._folder_paths().get(doc["folderId"])
        return f"{folder}/{doc['name']}" if folder else doc["name"]

    def get_folder_path(self, folder_id: str) -> str:
        """
        Cloud-only: locally, ``list_folders()`` gives each folder's path. A
        folder's path: its ancestors' names and its own, root first,
        e.g. ``"Research/Papers"``. Raises PageIndexAPIError if the folder
        does not exist.
        """
        self._require_cloud(
            "get_folder_path is cloud-only: locally, list_folders() gives each "
            "folder's path.")
        path = self._folder_paths().get(folder_id)
        if path is None:
            raise PageIndexAPIError(
                f"Folder {folder_id!r} not found.", status_code=404)
        return path

    def get_folder_id(self, path: str) -> str:
        """
        Cloud-only: locally, pass ``path`` itself, or take the ID from
        ``list_folders()``. The ID of the folder at ``path``, written as
        ``get_folder_path`` writes it, e.g. ``"Research/Papers"``. Raises
        PageIndexAPIError if no folder, or more than one, has that path.
        """
        self._require_cloud(
            "get_folder_id is cloud-only: locally, pass path= itself, or take the ID "
            "from list_folders().")
        return self._folder_id(path)

    def _folder_id(self, path: str) -> str:
        paths = self._folder_paths()
        ids = [fid for fid, p in paths.items() if p == path]
        if not ids and isinstance(path, str):
            bare = path.strip("/")
            # Creating a folder normalizes its name.
            named = "/".join(map(normalize_filename, bare.split("/")))
            ids = [fid for fid, p in paths.items() if p == bare] or [
                fid for fid, p in paths.items() if p == named]
        if not ids:
            raise PageIndexAPIError(
                f"No folder at path {path!r}.", status_code=404)
        if len(ids) != 1:
            raise PageIndexAPIError(
                f"{path!r} names {len(ids)} folders ({', '.join(ids)}).")
        return ids[0]

    def _require_cloud(self, message: str):
        from .cloud_api import CloudAPI
        if not isinstance(self._api, CloudAPI):
            raise PageIndexAPIError(message)
        return self._api


class PageIndexCloudClient(PageIndexClient):
    """Cloud mode — the class name says cloud, so the key may come from
    the environment: ``PageIndexCloudClient()`` reads PAGEINDEX_API_KEY.
    The shortest env-key cloud spelling."""

    _pin = "cloud"

    def __init__(
        self,
        api_key: Optional[str] = None,
        *,
        base_url: Optional[str] = None,
        index: Optional[Union[Mapping[str, Any], str]] = None,
        chat: Optional[Union[Mapping[str, Any], str]] = None,
        chat_model: Optional[str] = None,
        retrieve_model: Optional[str] = None,
        chat_backend: Optional[dict[str, Any]] = None,
        instructions: Optional[str] = None,
    ):
        if index is None:
            if api_key is None:
                api_key = _env_key()
            if not api_key:
                raise PageIndexAPIError(_NO_KEY.format("PageIndexCloudClient"))
        super().__init__(api_key, base_url=base_url, index=index, chat=chat,
                         chat_model=chat_model, retrieve_model=retrieve_model,
                         chat_backend=chat_backend, instructions=instructions)


class PageIndexLocalClient(PageIndexClient):
    """Local mode — documents stay on this machine. ``api_key`` is for Relevance
    Search and for outlines made in the cloud."""

    _pin = "local"

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        storage: Optional[Union[str, os.PathLike[str]]] = None,
        index: Optional[Union[Mapping[str, Any], str]] = None,
        chat: Optional[Union[Mapping[str, Any], str]] = None,
        index_model: Optional[str] = None,
        chat_model: Optional[str] = None,
        model: Optional[str] = None,
        summary_model: Optional[str] = None,
        summary_max_words: Optional[int] = None,
        summary_concurrency: Optional[int] = None,
        summary_reasoning_effort: Optional[str] = None,
        use_embedded_toc: Optional[bool] = None,
        optimize: Optional[str] = None,
        retrieve_model: Optional[str] = None,
        storage_path: Optional[Union[str, os.PathLike[str]]] = None,
        index_backend: Optional[dict[str, Any]] = None,
        chat_backend: Optional[dict[str, Any]] = None,
        instructions: Optional[str] = None,
        search: Optional[str] = None,
        outline: Optional[Literal["local", "cloud"]] = None,
    ):
        super().__init__(api_key, storage=storage, index=index, chat=chat,
                         index_model=index_model, chat_model=chat_model,
                         model=model, summary_model=summary_model,
                         summary_max_words=summary_max_words,
                         summary_concurrency=summary_concurrency,
                         summary_reasoning_effort=summary_reasoning_effort,
                         use_embedded_toc=use_embedded_toc, optimize=optimize,
                         retrieve_model=retrieve_model, storage_path=storage_path,
                         index_backend=index_backend, chat_backend=chat_backend,
                         instructions=instructions, search=search, outline=outline)


def _cloud_client(api_key: Optional[str], client: Optional[PageIndexClient],
                  name: str, own_key: Optional[str],
                  base_url: Optional[str] = None) -> PageIndexClient:
    """The cloud PageIndexClient that a cloud-only client works through.
    ``own_key`` is the environment variable its product's key was kept in,
    if it had one of its own."""
    if client is None:
        # Its own product's key before the other's: a person's two keys may
        # belong to two accounts.
        key = api_key if api_key is not None else _env_key(own_key)
        if not key:
            raise PageIndexAPIError(_NO_KEY.format(name))
        return PageIndexCloudClient(key, base_url=base_url)
    if api_key is not None or base_url is not None:
        raise PageIndexAPIError(
            f"{name} takes api_key and base_url, or client, not both.")
    client._require_cloud(
        f"{name} is cloud-only — the client given is in local mode. Pass one "
        "created with an api_key.")
    return client


_EARLIER_CITATION_FORMATS = {"cite": "page", "cite_with_boxes": "box"}


def _citation_format(format: str) -> str:
    """``format``, or the name it now has if it is an earlier one, which
    still works and warns."""
    now = _EARLIER_CITATION_FORMATS.get(format)
    if now is None:
        return format
    warnings.warn(
        f"citations format {format!r} is now {now!r}; {format!r} will be "
        "removed in a future release.", DeprecationWarning, stacklevel=3)
    return now


def _renamed(method: str, name: str, value: Any, **earlier: Any) -> Any:
    """``value``, or the one passed under an earlier name of the parameter
    ``name``, which still works and warns."""
    for old, given in earlier.items():
        if given is None:
            continue
        if value is not None:
            raise PageIndexAPIError(
                f"{method}() takes {name} once: {old} is its earlier name.")
        warnings.warn(
            f"{method}({old}=) is now {method}({name}=); {old}= will be "
            "removed in a future release.", DeprecationWarning, stacklevel=3)
        value = given
    return value


_EARLIER_PAGE_KEYS = {"page_index": "page", "markdown": "text"}


class _PageEntry(dict):
    """An entry of get_ocr(): its earlier keys still read, and warn."""

    def _now(self, key: Any) -> Optional[str]:
        now = _EARLIER_PAGE_KEYS.get(key)
        if now is None or not dict.__contains__(self, now):
            return None
        warnings.warn(f"'{key}' is now '{now}'; '{key}' will be removed in a "
                      "future release.", DeprecationWarning, stacklevel=3)
        return now

    def __missing__(self, key: Any) -> Any:
        now = self._now(key)
        if now is None:
            raise KeyError(key)
        return self[now]

    def get(self, key: Any, default: Any = None) -> Any:
        if dict.__contains__(self, key):
            return self[key]
        now = self._now(key)
        return default if now is None else self[now]

    def __contains__(self, key: Any) -> bool:
        return dict.__contains__(self, key) or self._now(key) is not None


def _known_format(format: str) -> str:
    if format not in ("json", "text"):
        raise PageIndexAPIError(
            f'format must be "json" or "text", not {format!r}.')
    return format


def _read_gap(started: float) -> float:
    """Seconds to the next read of a wait that began at ``started``."""
    return 0.5 if time.monotonic() - started < 5 else 2.0


def _warn_stored_as(file_path: str, stored: Optional[str], stacklevel: int) -> None:
    given = os.path.basename(file_path)
    if stored and stored != given:
        warnings.warn(
            f'Document "{given}" was stored as "{stored}".', stacklevel=stacklevel)


def _start_job(create: Callable[..., dict], documents: PageIndexClient,
               document: str, wait: bool, deadline: float) -> dict:
    """Starts a job, ``create(file_path=)`` or ``create(doc_id=)``, on the PDF
    at the path ``document``, sent with it, or on the document of that
    doc_id: one still processing is waited for, up to ``deadline``, when the
    job is to be waited for too."""
    if os.path.exists(document):
        return create(file_path=document)
    if document.lower().endswith(".pdf"):
        raise FileNotFoundError(document)
    try:
        return create(doc_id=document)
    except PageIndexAPIError as exc:
        if not wait or exc.status_code != 409:
            raise
    documents._wait_until_ready(document, deadline - time.monotonic())
    return create(doc_id=document)


def _warn_job_keeps_no_file(method: str, collection: Optional[str],
                            folder_id: Optional[str]) -> None:
    """collection= and folder_id= placed the document a PDF sent with a job
    was kept as; a PDF sent is no longer kept."""
    if collection is not None or folder_id is not None:
        warnings.warn(
            f"{method}(collection=, folder_id=) are no longer used: a PDF sent "
            "with a job is read for it alone and not kept as a document. To "
            "keep one, upload it with PageSearchClient.upload() and pass its "
            "doc_id; upload() takes a collection by ID, which "
            "documents.get_collection_id(name) looks up. collection= and "
            "folder_id= will be removed in a future "
            "release.", FutureWarning, stacklevel=3)


def _pageindex_alias(name: str) -> property:
    """``.pageindex``, the deprecated name of a cloud-only client's ``.documents``."""
    def warn() -> None:
        warnings.warn(f"{name}.pageindex is now .documents; .pageindex will be "
                      "removed in a future release.", DeprecationWarning,
                      stacklevel=3)

    def get(self) -> PageIndexClient:
        warn()
        return self.documents

    def set_(self, client: PageIndexClient) -> None:
        warn()
        self.documents = client

    def delete(self) -> None:
        warn()
        del self.documents

    return property(get, set_, delete)
