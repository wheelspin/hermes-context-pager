"""pagekeep r2.0a: checkpoint the turns context_paging pages out.

Why: context_paging's should_compress() is always False, so Hermes never reaches
memory_manager.on_pre_compress() and the provider (e.g. holographic) never writes its checkpoint.
This plugin makes that provider call at each pager cut. One hook (pre_api_request); the pager
(engine.py), the provider and warm_compaction are not changed.

Couplings (private names; a miss makes pagekeep IDLE AND LOUD, never wrong):
  - sys.modules["_hermes_user_context_engine.context_paging.engine"]._SESS_CUTS / _SESS_LOCK: the live cut state
    (the engine instance's _cuts IS this object). Resolved lazily per call.
  - agent.memory_caller_scope._claims / _claims_lock (provider registry) and caller_scope (core's owner gate)
  - agent.memory_manager._without_provider_invisible_display_data (v0.23.5+; fallback: agent.message_metadata.without_withheld_prompts),
    agent.memory_manager._redact_for_provider,
    agent.conversation_compression._direct_messages_for_pre_compress_memory (hygiene, as MemoryManager L763)
"""
from __future__ import annotations

import logging
import os
import re
import sys
import threading
import time
from collections import OrderedDict
from typing import Any, Optional

logger = logging.getLogger(__name__)

ENGINE_KEY = "_hermes_user_context_engine.context_paging.engine"
ENGINE_SUFFIX = ".context_paging.engine"
SEEN_MAX = 1024                      # same cap as the engine's CUT_SESSIONS_MAX
ROW_CHARS = 3000                     # per-row cap in the file record (head + tail)
NOTICE_RE = re.compile(r"Turns 0-(\d+) of this conversation are paged out of your context")
MAX_ATTEMPTS = 3                     # tries per (session, cut); then ERROR once and seen advances
FIRST_CAP_TURNS = 20                 # first write per (process, session) = newest 20 paged turns
FILE_CAP = 200                       # pagekeep's own files kept per home, oldest removed first
FILE_RE = re.compile(r"^[A-Za-z0-9_.-]+-\d+\.md$")  # pagekeep's own file names (only these are ever removed)
HYGIENE_NAMES = ("_redact_for_provider",)  # r2.0a: must appear in core's on_pre_compress
HYGIENE_SANITIZER_NAMES = ("_without_provider_invisible_display_data", "without_withheld_prompts")  # either one accepted

_ctx: Any = None
_LOCK = threading.RLock()
_seen: "OrderedDict[str, int]" = OrderedDict()   # session_id -> last cut handled (this process)
_attempts: "OrderedDict[tuple, int]" = OrderedDict()  # (session_id, cut) -> failed tries
_warned: set = set()                             # one-time log keys
_helpers: Optional[tuple] = None                 # (sanitize, _redact_for_provider, _direct_messages)
_idle_reason: Optional[str] = None               # latched only for couplings that cannot appear later
_engine_seen = False                             # "engine resolved" INFO logged


# -- couplings ----------------------------------------------------------------------------------------------------
def _load_helpers() -> tuple:
    from agent.memory_manager import _redact_for_provider
    from agent.conversation_compression import _direct_messages_for_pre_compress_memory
    try:
        from agent.memory_manager import _without_provider_invisible_display_data
        sanitize = _without_provider_invisible_display_data
    except ImportError:
        from agent.message_metadata import without_withheld_prompts
        sanitize = without_withheld_prompts
    return sanitize, _redact_for_provider, _direct_messages_for_pre_compress_memory


def _claims_registry() -> tuple:
    from agent import memory_caller_scope as mcs
    claims, lock = getattr(mcs, "_claims"), getattr(mcs, "_claims_lock")
    if not isinstance(claims, dict):
        raise TypeError("_claims is not a dict")
    return claims, lock, mcs.caller_scope


def _engine_module(session_id: str) -> Any:
    """The engine-loader copy of the pager module (the one with live cuts). The pager is imported twice
    (hermes_plugins.context_paging and _hermes_user_context_engine.context_paging); only this copy is live."""
    mod = sys.modules.get(ENGINE_KEY)
    if mod is not None and isinstance(getattr(mod, "_SESS_CUTS", None), dict):
        return mod
    for key, m in list(sys.modules.items()):
        if key.endswith(ENGINE_SUFFIX) and m is not None:
            cuts = getattr(m, "_SESS_CUTS", None)
            if isinstance(cuts, dict) and session_id in cuts:
                return m
    return None


def _once(key: str, level: int, msg: str, *args: Any) -> None:
    with _LOCK:
        if key in _warned:
            return
        _warned.add(key)
    logger.log(level, msg, *args)


# -- the engine's own turn rule (copied from context_paging engine.py, not imported) ---------------------------------
def _turns(body: list) -> list:
    starts = [i for i, m in enumerate(body) if isinstance(m, dict) and m.get("role") == "user"]
    if not starts or starts[0] != 0:
        starts = [0] + starts
    return [(a, starts[n + 1] if n + 1 < len(starts) else len(body)) for n, a in enumerate(starts)]


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") in
                        ("text", "input_text", "output_text"))
    return "" if content is None else str(content)


def _norm(s: str) -> str:
    return " ".join(s.split())


def _first_user(request_messages: Any) -> Optional[dict]:
    if not isinstance(request_messages, list):
        return None
    return next((m for m in request_messages if isinstance(m, dict) and m.get("role") == "user"), None)


def _notice_cut(first: Optional[dict]) -> Optional[int]:
    """The cut number the pager notice names, or None."""
    if first is None:
        return None
    hit = NOTICE_RE.search(_text(first.get("content")))
    return int(hit.group(1)) + 1 if hit else None


def _kept_row_matches(first: Optional[dict], hist_row: Any) -> bool:
    """The first kept request row is history[turns[cut].start] with the pager notice prepended
    (engine.py _with_notice: notice + blank line + the row's text). True when its text ends with the
    history row's text. No request user row or no history row = nothing to compare = True (the engine itself
    refuses a cut when request turns != history turns).
    r1b: Hermes replays user/assistant rows from their ``api_content`` sidecar (the wire bytes sent at the time),
    not from ``content``; the engine keys on the same sidecar. Compare against the sidecar when the history
    row has one, else ``content``."""
    if first is None or not isinstance(hist_row, dict):
        return True
    got = _norm(_text(first.get("content")))
    side = hist_row.get("api_content")
    if isinstance(side, str) and side and hist_row.get("role") in ("user", "assistant"):
        return got.endswith(_norm(side))
    return got.endswith(_norm(_text(hist_row.get("content"))))


# -- provider ------------------------------------------------------------------------------------------------------
def _v2(p: Any) -> bool:
    try:
        return int(getattr(p, "pre_compress_checkpoint_api_version", 1) or 1) >= 2
    except (TypeError, ValueError):
        return False


def _v2_provider(session_id: str) -> tuple:
    """(the ONE v2 provider for this session or None, session matches, v2 claims in this
    profile, all in-home claim info for diagnostic). Owner gate: MemoryManager._owner_allows
    (memory_manager.py) is `not self._providers or caller_scope(self._bound_scope, "hook ...") is not None`;
    caller_scope (memory_caller_scope.py) refuses when the caller's home key != the bound home key. A claim
    stores that bound key, so caller_scope({"hermes_home": key, "home_key": key}) is the same
    test on the same keys, run by core's own function.
    Returns 4-tuple (provider, n_found, in_home, all_info) where all_info is a list of
    (hex_id, _session_id, alive, matched) for every in-home claim (incl. dead refs), for diagnostic."""
    claims, lock, caller_scope = _claims_registry()
    with lock:
        entries = list(claims.values())
    found, in_home, all_info = [], 0, []
    for entry in entries:
        if not (isinstance(entry, tuple) and len(entry) == 2):  # unknown shape = skip, loud once
            _once("claimshape", logging.WARNING, "pagekeep: _claims entry shape changed (%s); entry skipped",
                  type(entry).__name__)
            continue
        ref, key = entry
        p = ref() if callable(ref) else None
        if not _v2(p if p is not None else ref):  # dead refs still not v2
            if p is None:
                continue  # dead non-v2: uninteresting
            continue  # live non-v2
        if caller_scope({"hermes_home": key, "home_key": key}, "hook pagekeep on_pre_compress") is None:
            continue
        alive = p is not None
        sid = str(getattr(p, "_session_id", "") or "") if alive else "dead"
        matched = alive and sid == session_id
        all_info.append((hex(id(p)) if alive else hex(id(ref)), sid, alive, matched))
        if not alive:
            continue
        in_home += 1
        if matched:
            found.append(p)
    return (found[0] if len(found) == 1 else None), len(found), in_home, all_info


# -- file record ---------------------------------------------------------------------------------------------------
def _cap(s: str) -> str:
    if len(s) <= ROW_CHARS:
        return s
    half = ROW_CHARS // 2
    return s[:half] + f"\n[... {len(s) - ROW_CHARS} chars ...]\n" + s[-half:]


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name or "session")[:120] or "session"


def _prune(d: str) -> int:
    """Keep at most FILE_CAP of pagekeep's own files (name pattern FILE_RE), oldest first out. Never others."""
    own = []
    for n in os.listdir(d):
        if FILE_RE.match(n):
            path = os.path.join(d, n)
            try:
                st = os.lstat(path)
            except OSError:
                continue
            if os.path.isfile(path) and not os.path.islink(path):
                own.append((st.st_mtime, path))
    own.sort()
    gone = 0
    for _, path in own[:max(0, len(own) - FILE_CAP)]:
        try:
            os.unlink(path)
            gone += 1
        except OSError:
            pass
    return gone


def _write_file(session_id: str, a: int, b: int, evidence: list) -> str:
    from hermes_constants import get_hermes_home
    d = os.path.join(str(get_hermes_home()), "pagekeep")
    os.makedirs(d, mode=0o700, exist_ok=True)
    os.chmod(d, 0o700)
    path = os.path.join(d, f"{_safe(session_id)}-{b}.md")
    stamp = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    lines = [f"Pagekeep {session_id} cut {a}->{b} {stamp}", ""]
    for m in evidence:
        lines.append(("Request: " if m.get("role") == "user" else "Reply: ") + _cap(_text(m.get("content"))))
        lines.append("")
    view = memoryview("\n".join(lines).encode("utf-8", "replace"))
    tmp = path + ".tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.fchmod(fd, 0o600)
        while view:  # a short write is continued until every byte is out
            view = view[os.write(fd, view):]
    finally:
        os.close(fd)
    os.replace(tmp, path)
    gone = _prune(d)
    return path + (f" (pruned {gone})" if gone else "")


# -- settings (hot: PluginContext.get_config(key, default) reads config per call) -----------------------------------
def _setting(key: str, default: bool) -> bool:
    try:
        v = _ctx.get_config(key, default) if _ctx is not None and callable(getattr(_ctx, "get_config", None)) else default
    except Exception:
        return default
    if isinstance(v, str):
        return v.strip().lower() not in ("false", "0", "no", "off", "")
    return bool(v) if v is not None else default


# -- the hook ------------------------------------------------------------------------------------------------------
def on_pre_api_request(session_id: Any = None, conversation_history: Any = None, request_messages: Any = None,
                       **_: Any) -> None:
    try:
        _handle(str(session_id or ""), conversation_history, request_messages)
    except Exception as exc:  # never raises into the turn
        _once("unexpected:" + type(exc).__name__, logging.WARNING, "pagekeep: unexpected %s; request untouched",
              type(exc).__name__)
    return None


def _mark(session_id: str, cut: int) -> None:
    with _LOCK:
        _seen[session_id] = cut
        _seen.move_to_end(session_id)
        while len(_seen) > SEEN_MAX:
            _seen.popitem(last=False)


def _fail(key: tuple, why: str, seen: int, cut: int, session_id: str) -> None:
    """Count a failed try; at MAX_ATTEMPTS log ERROR once and advance seen (the turns remain in history)."""
    with _LOCK:
        n = _attempts[key] = _attempts.get(key, 0) + 1
        while len(_attempts) > SEEN_MAX:
            _attempts.popitem(last=False)
    if n == 1 and n < MAX_ATTEMPTS:
        logger.warning("pagekeep: checkpoint try %d/%d failed (%s) cut %d->%d session=%s; retry next call", n,
                       MAX_ATTEMPTS, why, seen, cut, session_id)
    if n >= MAX_ATTEMPTS:
        logger.error("pagekeep: checkpoint failed (%s) cut %d->%d session=%s after %d tries; turns %d-%d not "
                     "checkpointed (still in history)", why, seen, cut, session_id, n, seen, cut - 1)
        _mark(session_id, cut)


def _handle(session_id: str, history: Any, request_messages: Any) -> None:
    global _engine_seen
    if _idle_reason is not None or not session_id:
        return
    mod = _engine_module(session_id)
    if mod is None:
        _once("noengine", logging.WARNING, "pagekeep: idle: context_paging engine module not found yet (key %s)",
              ENGINE_KEY)
        return
    if not _engine_seen:
        _engine_seen = True
        logger.info("pagekeep: engine resolved %s (loaded copies: %s)", mod.__name__,
                    ", ".join(sorted(k for k in sys.modules if k.endswith(ENGINE_SUFFIX))))
    lock = getattr(mod, "_SESS_LOCK", None) or _LOCK
    with lock:
        cut = int(mod._SESS_CUTS.get(session_id, 0) or 0)
    with _LOCK:
        first_time = session_id not in _seen
        seen = _seen.get(session_id, 0)
    if cut < seen:  # the engine reset this session or the history was rewritten: re-baseline
        logger.warning("pagekeep: cut decreased %d->%d (session=%s); re-baselined", seen, cut, session_id)
        _mark(session_id, cut)
        return
    if cut == seen:
        return  # common path: one dict read per API call
    if not isinstance(history, list) or not history:
        _once("nohist:" + session_id, logging.WARNING, "pagekeep: cut %d but no conversation_history (session=%s)",
              cut, session_id)
        return

    key = (session_id, cut)
    first = _first_user(request_messages)
    notice = _notice_cut(first)
    if notice is not None and notice != cut:
        logger.warning("pagekeep: cut mismatch engine=%d notice=%d (session=%s)", cut, notice, session_id)

    turns = _turns(history)
    last = len(turns) - 1
    b_turn = min(cut, last)
    b_idx = turns[b_turn][0]
    # A shifted slice is a wrong checkpoint: skip, never write on the engine value alone.
    if not _kept_row_matches(first, history[b_idx] if b_idx < len(history) else None):
        logger.warning("pagekeep: slice mismatch: first kept request row != history turn %d (session=%s)", b_turn,
                       session_id)
        _fail(key, "slice mismatch", seen, cut, session_id)
        return

    a_turn = seen
    if first_time and b_turn - a_turn > FIRST_CAP_TURNS:  # bound the first write after a (re)start
        a_turn = b_turn - FIRST_CAP_TURNS
        _once("deferred:" + session_id, logging.INFO, "pagekeep: deferred %d older turns (recoverable by "
              "search_history) session=%s", a_turn - seen, session_id)
    a_idx = turns[min(a_turn, last)][0]
    rows = history[a_idx:b_idx]

    t0 = time.monotonic()
    if not _setting("write", True):
        logger.info("pagekeep: would checkpoint turns %d-%d (%d rows) session=%s", a_turn, cut - 1, len(rows),
                    session_id)
        _mark(session_id, cut)
        return

    sanitize, redact, direct = _helpers  # type: ignore[misc]
    text_ms = prov_ms = file_ms = prune_ms = 0
    try:
        evidence = direct(redact(sanitize(list(rows))))
        provider, n, in_home, all_info = _v2_provider(session_id)
        t1 = time.monotonic()
        text_ms = int((t1 - t0) * 1000)
        if n > 1:  # ambiguous -> FILE, with diagnostic
            diag = " ".join(f"{h}:sid={s}:alive={'y' if a else 'n'}:match={'y' if m else 'n'}"
                            for h, s, a, m in all_info)
            logger.warning("pagekeep: %d v2 providers claim session=%s claims=[%s]; FILE path",
                           n, session_id, diag)
        elif n == 0 and in_home:
            diag = " ".join(f"{h}:sid={s}:alive={'y' if a else 'n'}:match={'y' if m else 'n'}"
                            for h, s, a, m in all_info)
            logger.warning("pagekeep: session mismatch (provider _session_id != hook session) session=%s, %d v2 "
                           "provider(s) in this profile claims=[%s]; FILE path", session_id, in_home, diag)
        if provider is not None:
            result = provider.on_pre_compress(evidence, require_checkpoint=False)
            where = " ".join(((result or "").strip() or "nothing new").split())[:300]
            t2 = time.monotonic()
            prov_ms = int((t2 - t1) * 1000)
        elif _setting("file_fallback", True):
            where = "FILE " + _write_file(session_id, a_turn, cut, evidence)
            t2 = time.monotonic()
            file_ms = int((t2 - t1) * 1000)
        else:
            where = "skipped (no v2 provider, file_fallback off)"
    except Exception as exc:
        _fail(key, type(exc).__name__, seen, cut, session_id)
        return
    ms = int((time.monotonic() - t0) * 1000)
    logger.info("pagekeep: cut %d->%d turns %d-%d session=%s -> %s (%d ms) text=%d prov=%d file=%d prune=%d",
                seen, cut, a_turn, cut - 1, session_id, where, ms,
                text_ms, prov_ms, file_ms, prune_ms)
    _mark(session_id, cut)


def on_session_reset(session_id: Any = None, **_: Any) -> None:
    """A reset conversation starts at cut 0."""
    with _LOCK:
        _seen.pop(str(session_id or ""), None)


# -- register + self-test ------------------------------------------------------------------------------------------
def _hygiene_check() -> str:
    """Core's on_pre_compress must name _redact_for_provider AND one of
    _without_provider_invisible_display_data (v0.23.5+) or without_withheld_prompts. Warn-only."""
    import inspect
    from agent.memory_manager import MemoryManager
    src = inspect.getsource(MemoryManager.on_pre_compress)
    missing = [n for n in HYGIENE_NAMES if n not in src]
    if not any(n in src for n in HYGIENE_SANITIZER_NAMES):
        missing.append(" | ".join(HYGIENE_SANITIZER_NAMES))
    if missing:
        logger.warning("pagekeep: hygiene chain drifted (missing %s); re-read owed; writes continue",
                       ", ".join(missing))
        return "drifted"
    return "clean"


def _self_test() -> Optional[str]:
    global _helpers
    bits, reason = [], None
    try:
        _helpers = _load_helpers()
        bits.append("helpers=y")
    except Exception as exc:
        bits.append("helpers=n")
        reason = reason or f"core hygiene helpers not importable ({type(exc).__name__})"
    try:
        _claims_registry()
        bits.append("claims=y")
    except Exception as exc:
        bits.append("claims=n")
        reason = reason or f"memory_caller_scope _claims/caller_scope not usable ({type(exc).__name__})"
    try:
        from hermes_constants import get_hermes_home, hermes_home_key  # noqa: F401
        bits.append("home=y")
    except Exception as exc:
        bits.append("home=n")
        reason = reason or f"hermes_constants home helpers missing ({type(exc).__name__})"
    try:
        bits.append("hygiene=" + _hygiene_check())
    except Exception as exc:
        bits.append(f"hygiene=unreadable({type(exc).__name__})")
        logger.warning("pagekeep: hygiene chain unreadable (%s); re-read owed; writes continue", type(exc).__name__)
    mod = sys.modules.get(ENGINE_KEY)
    bits.append("engine=" + ("y" if mod is not None and isinstance(getattr(mod, "_SESS_CUTS", None), dict)
                             else "later"))  # resolved per call
    logger.info("pagekeep: self-test %s", " ".join(bits))
    return reason


def register(ctx: Any) -> None:
    global _ctx, _idle_reason
    _ctx = ctx
    _idle_reason = _self_test()
    if _idle_reason:
        logger.warning("pagekeep: idle: %s", _idle_reason)
    ctx.register_hook("pre_api_request", on_pre_api_request)
    ctx.register_hook("on_session_reset", on_session_reset)


__all__ = ["register", "on_pre_api_request", "on_session_reset"]
