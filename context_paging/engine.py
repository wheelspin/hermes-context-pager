"""context_paging: a Hermes context engine that pages old turns out of the request instead of compacting.

Port of the idea in pi-context-paging (rochecompaan) to the Hermes ContextEngine seam.

How it works:
- The persisted history is never changed. select_context() picks what goes into ONE request.
- While the request fits the window, it is sent unchanged (select_context returns None).
- When it does not fit, the oldest whole turns are cut until the kept history is at most keep_tokens.
  The cut point stays fixed until the window fills again, so the request prefix is stable between cuts.
- A paging notice goes at the front of the first kept turn. It holds excerpts copied from the paged
  turns (user messages, the last final replies), never model-written text, and names the recovery tools.
- If the current turn alone is over keep_tokens, its oldest whole tool rounds (call + results) become
  one-line stubs with read_context_output ids. A tool call and its result are never split.
- Four tools read the full history: search_history, browse_history, load_history, read_context_output.

LOG CONTRACT (invariant since r3f): log-line parsers grep these lines by their prefix
tokens. The following log-line formats are STABLE and must stay BYTE-IDENTICAL: "context_paging: cut A -> B
turns paged ...", "context_paging: kept_real=N after cut k (...)", "context_paging: fail-open #n (...)",
"context_paging: measured ...", "context_paging: unpaired ...", "context_paging: pairing check: ...", the
settings/handed-to lines. New output goes on NEW lines with their own prefix ("context_paging: ALARM <kind> ",
"context_paging: C3 ...") and never contains an old token such as "kept_real=", "fail-open #" or "turns paged".
An edit that changes a stable line or reuses a stable token breaks the contract.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
from collections import OrderedDict
from typing import Any, Optional

try:
    from agent.context_engine import ContextEngine
except Exception:  # unit tests without Hermes on the path
    class ContextEngine:  # type: ignore[no-redef]
        last_prompt_tokens = 0
        last_completion_tokens = 0
        last_total_tokens = 0
        threshold_tokens = 0
        context_length = 0
        compression_count = 0
        threshold_percent = 0.75

logger = logging.getLogger(__name__)

NAME = "context_paging"
DEFAULTS: dict[str, Any] = {
    "window_tokens": 64000,      # cut when the request is over this
    "keep_tokens": 40000,        # history kept after a cut (head and notice not counted)
    "notice_user_chars": 6000,   # total chars of copied user messages in the notice
    "notice_user_each": 600,     # chars per copied user message
    "notice_reply_turns": 3,     # final replies copied from the newest paged turns
    "notice_reply_each": 800,
    # r3a: cut on REAL tokens. window_real_tokens > 0 turns it on; the two limits
    # above are then not used. Real = estimate x the session's max real/estimate ratio seen so far (ratio_default
    # before the first response). Fit test without a cut: last prompt_tokens + estimate of the rows added since x ratio.
    "window_real_tokens": 0,
    "keep_real_tokens": 0,
    "ratio_default": 2.90,
    # r5 R2P: two-part keep sizing. ratio_head 0 = OFF (exact r4 sizing).
    # Shipping values (in-sample): 3.12 / 0.90 / 0.8-1.8.
    "ratio_head": 0.0,
    "keep_margin": 0.90,
    "body_band_min": 0.8,
    "body_band_max": 1.8,
}
NOTICE_TAG = "[context paging notice]"
RATIO_MIN, RATIO_MAX = 1.2, 4.0  # r3b: real/estimate band a paired response must fall in

# r3f: LOGGING ONLY; nothing below changes what select_context returns.
# Alarms carry one grep-able token: "context_paging: ALARM <kind>", kind in ALARM_KINDS.
ALARM_KINDS = ("recut_after_rebuild", "cut_rate", "fail_open")
CUT_RATE_GAP_TURNS = 2       # a cut within <= this many turns of the session's previous cut = ALARM cut_rate
CUT_SESSIONS_MAX = 1024
# Sessions that have had a cut. SCOPE = IN-PROCESS (module level): it survives an agent rebuild (clone_for_agent or
# a new engine instance in the same Hermes process), so a cut from 0 for a session listed here means the engine lost
# its cut state = ALARM recut_after_rebuild. A Hermes runtime restart empties it; that is correct (a new process
# starts its cut state from 0 by design and is not a rebuild). on_session_reset removes the session (a new
# conversation, not a rebuild). Ordered for the size cap only.
_CUT_SESSIONS: "OrderedDict[str, None]" = OrderedDict()
# r5: the per-session cut point, measurements and cut index live at MODULE scope (in-process), keyed by the
# session id the engine took ONCE at on_session_start, capped at CUT_SESSIONS_MAX with the same LRU eviction.
# An agent rebuild (clone_for_agent / new init) in the same process inherits them. Forks get a fresh id at
# agent_init. All mutation under _SESS_LOCK (gateway threads).
# r6.1: persisted to disk after each cut so a process restart recovers cut state. _restore_state() populates
# these at module load; _persist_state() writes after mutation.
_SESS_CUTS: "OrderedDict[str, int]" = OrderedDict()
_SESS_MEAS: "OrderedDict[str, dict[str, Any]]" = OrderedDict()
_SESS_CUT_IDX: "OrderedDict[str, int]" = OrderedDict()
_SESS_LOCK = threading.RLock()

# r6.1: disk persistence for cut state across process restarts.
# Multiple Hermes processes (e.g. agent + gateway) may share this engine file and state path.
# Locking uses a separate .lock file (never replaced) so flock always targets the same inode.
# Tmp file created with os.open for explicit 0o600 mode. POSIX only (fcntl).
try:
    import fcntl
except ImportError:
    fcntl = None  # type: ignore[assignment]  # non-POSIX: persistence disabled, paging works in-memory

_STATE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".pager-state.json")
_LOCK_FILE = _STATE_FILE + ".lock"
_MEAS_REQUIRED_KEYS = ("sent_est", "real", "ratio_max", "cut_at")  # guard restored meas dicts
_DIRTY_SIDS: set = set()  # R1: sessions this process has set through _cut_turns.setter (not load-time)
_RESET_SIDS: set = set()  # B-1: sessions reset in this process, to be removed from disk


def _restore_state() -> int:
    """Load persisted cut state from disk into the module-scope dicts. Returns count of sessions restored."""
    if fcntl is None:
        return 0
    try:
        lock_fd = os.open(_LOCK_FILE, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_SH)
            with open(_STATE_FILE, "r", encoding="utf-8") as f:
                d = json.load(f)
        finally:
            os.close(lock_fd)
        if not isinstance(d, dict):
            return 0
        n = 0
        for sid, rec in d.items():
            if not isinstance(rec, dict):
                continue
            cuts = rec.get("cuts")
            if isinstance(cuts, int) and cuts > 0:
                _SESS_CUTS[sid] = cuts
            meas = rec.get("meas")
            if isinstance(meas, dict) and all(k in meas for k in _MEAS_REQUIRED_KEYS):
                _SESS_MEAS[sid] = meas
            cidx = rec.get("cut_idx")
            if isinstance(cidx, int):
                _SESS_CUT_IDX[sid] = cidx
            if sid in _SESS_CUTS:
                _CUT_SESSIONS[sid] = None
                n += 1
        # Enforce cap
        while len(_SESS_CUTS) > CUT_SESSIONS_MAX:
            evicted = next(iter(_SESS_CUTS))
            _SESS_CUTS.pop(evicted, None)
            _SESS_MEAS.pop(evicted, None)
            _SESS_CUT_IDX.pop(evicted, None)
            _CUT_SESSIONS.pop(evicted, None)
        return n
    except FileNotFoundError:
        return 0
    except Exception as exc:
        logger.warning("context_paging: r6.1 restore failed (%s); starting empty", exc)
        return 0


def _persist_state() -> None:
    """Merge this process's cut state into the shared state file. Called under _SESS_LOCK by the caller.
    Locking via a separate .lock file (never replaced) so concurrent processes always flock the same inode.
    After a restart, restored measurements let projection use the session's last-known ratio rather than
    the default; the measurement anchor (last real prompt_tokens for the response that follows the cut)
    is not usable, so the first post-restart projection falls back to est x ratio."""
    if fcntl is None:
        return
    try:
        lock_fd = os.open(_LOCK_FILE, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            # Read existing state
            existing: dict = {}
            try:
                with open(_STATE_FILE, "r", encoding="utf-8") as f:
                    existing = json.load(f)
            except (FileNotFoundError, json.JSONDecodeError, ValueError):
                pass
            if not isinstance(existing, dict):
                existing = {}
            # R1: merge only sessions THIS process has cut (not load-time restored values)
            for sid in _DIRTY_SIDS:
                if sid in _SESS_CUTS:
                    existing.pop(sid, None)  # reinsert at end to preserve recency for the cap
                    rec: dict[str, Any] = {"cuts": _SESS_CUTS[sid]}
                    if sid in _SESS_MEAS:
                        rec["meas"] = _SESS_MEAS[sid]
                    if sid in _SESS_CUT_IDX:
                        rec["cut_idx"] = _SESS_CUT_IDX[sid]
                    existing[sid] = rec
            # B-1 fix: remove sessions this process explicitly reset
            for sid in _RESET_SIDS:
                existing.pop(sid, None)
            _DIRTY_SIDS.clear()  # R1: written to disk; next cut re-marks
            _RESET_SIDS.clear()
            # NOTE-4 fix: cap the on-disk file to prevent unbounded growth
            while len(existing) > CUT_SESSIONS_MAX:
                oldest = next(iter(existing))
                del existing[oldest]
            # NOTE-1 fix: write tmp with explicit 0o600 mode
            tmp = _STATE_FILE + ".tmp.%d" % os.getpid()
            tmp_fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
                json.dump(existing, f, ensure_ascii=False, separators=(",", ":"))
            os.replace(tmp, _STATE_FILE)
        finally:
            os.close(lock_fd)
    except Exception as exc:
        logger.warning("context_paging: r6.1 persist failed (%s); paging continues in-memory", exc)


# r6.1: restore at module load
_r61_restored = _restore_state()
if _r61_restored > 0:
    logger.info("context_paging: r6.1 restored %d session(s) from %s", _r61_restored, _STATE_FILE)


def _c3_tail(actual: int, m: dict[str, Any]) -> str:
    """r3f C3: tail of the "C3 kept after cut" line. kept_err = actual_kept vs predicted_kept (est x ratio_sel).
    trigger_vs_last = trigger_projected_real vs last_measured_real, the newest
    measured request before the cut. The request that fired the trigger is never sent uncut, so its own
    prompt_tokens do not exist; trigger_vs_last is the margin the projection added on top of the last real
    measurement. Never raises (update_from_response must not fail)."""
    try:
        pred, trig, last = int(m.get("cut_pred") or 0), int(m.get("cut_trig") or 0), int(m.get("cut_last") or 0)
        s = f" predicted_kept={pred}"
        s += f" kept_err={(actual - pred) / pred * 100:+.1f}%" if pred else " kept_err=n/a"
        s += f" trigger_projected_real={trig} last_measured_real={last}"
        s += f" trigger_vs_last={(trig - last) / last * 100:+.1f}%" if last else " trigger_vs_last=n/a"
        return s
    except Exception:
        return " C3 n/a"


def read_settings(get_config: Any) -> dict[str, Any]:
    s = dict(DEFAULTS)
    if get_config is None:
        return s
    for k, d in DEFAULTS.items():
        try:
            v = get_config(k, d)
        except Exception:
            v = d
        if isinstance(d, float):  # r5: float keys, finite and in range
            fv = None
            if not isinstance(v, bool):
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    fv = None
            if fv is not None and math.isfinite(fv) and _float_ok(k, fv):
                s[k] = fv
            elif v is not None and v != d:
                logger.warning("context_paging: invalid setting %s=%r; using %r", k, v, d)
        elif isinstance(v, int) and not isinstance(v, bool) and v > 0:
            s[k] = v
        elif v is not None and v != d:
            logger.warning("context_paging: invalid setting %s=%r; using %r", k, v, d)
    if not 0 < s["body_band_min"] < s["body_band_max"]:  # r5: swapped/zero pair guard
        logger.warning("context_paging: invalid setting body_band=%r-%r; using %r-%r", s["body_band_min"],
                       s["body_band_max"], DEFAULTS["body_band_min"], DEFAULTS["body_band_max"])
        s["body_band_min"], s["body_band_max"] = DEFAULTS["body_band_min"], DEFAULTS["body_band_max"]
    if s["keep_tokens"] >= s["window_tokens"]:
        logger.warning("context_paging: keep_tokens >= window_tokens; using defaults")
        s["window_tokens"], s["keep_tokens"] = DEFAULTS["window_tokens"], DEFAULTS["keep_tokens"]
    return s


def _float_ok(k: str, v: float) -> bool:
    """r5: ranges for float settings. ratio_head 0 = OFF."""
    if k == "ratio_head":
        return 0.0 <= v <= 10.0
    if k == "keep_margin":
        return 0.0 < v <= 1.0
    return v > 0.0


def _config_entry() -> tuple[Optional[dict[str, Any]], str]:
    """r3c: plugins.entries.context_paging.settings from the same file Hermes reads.
    Hermes's load_config_readonly() first (HERMES_HOME config.yaml, env-expanded); a direct yaml read of
    HERMES_HOME/config.yaml only if that import fails. Returns (settings or None, reason)."""
    cfg, why = None, ""
    try:
        from hermes_cli.config import load_config_readonly
        cfg = load_config_readonly()
    except Exception as e:  # noqa: BLE001 - any failure falls through to the direct file read
        why = f"load_config_readonly {type(e).__name__}"
        try:
            import os
            import yaml
            from hermes_constants import get_hermes_home
            with open(os.path.join(str(get_hermes_home()), "config.yaml"), encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
        except Exception as e2:  # noqa: BLE001
            return None, f"{why}; config.yaml {type(e2).__name__}"
    if not isinstance(cfg, dict):
        return None, (why + "; " if why else "") + "config not a mapping"
    ent = ((cfg.get("plugins") or {}).get("entries") or {}).get("context_paging")
    st = ent.get("settings") if isinstance(ent, dict) else None
    if not isinstance(st, dict):
        return None, (why + "; " if why else "") + "no plugins.entries.context_paging.settings"
    return dict(st), why


def load_settings(get_config: Any) -> tuple[dict[str, Any], str, str]:
    """r3c: (settings, source, reason). Precedence: ctx.get_config when Hermes provides one (source=ctx), else
    the config file entry (source=config), else DEFAULTS (source=default, reason logged)."""
    if callable(get_config):
        return read_settings(get_config), "ctx", ""
    st, why = _config_entry()
    if st is None:
        return dict(DEFAULTS), "default", why
    return read_settings(lambda k, d: st.get(k, d)), "config", why


def settings_line(s: dict[str, Any], source: str, reason: str = "") -> str:
    """r3c mandatory handoff line; logged at registration so the host can verify settings."""
    real = int(s.get("window_real_tokens") or 0) > 0
    w, k = (s["window_real_tokens"], s.get("keep_real_tokens") or 0) if real else (s["window_tokens"], s["keep_tokens"])
    return (f"context_paging: settings: mode={'real' if real else 'est'} window={w} keep={k} source={source}"
            + (f" reason={reason}" if reason else ""))


# ---------------------------------------------------------------- helpers

def _text(msg: dict[str, Any]) -> str:
    c = msg.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return " ".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") in ("text", "input_text"))
    return "" if c is None else str(c)


# r4: search terms. Lowercase, apostrophes dropped (don't = dont), a short stoplist,
# one suffix (ing/es/ed/s) dropped when >= 4 chars remain, then the first 6 chars (kilometers/kilometres -> kilome).
_STOP = frozenset("a an the and or of to in on for is are was were be it i you me my we our your this that with as at "
                  "by do did what which who when how use used say said word words".split())
_HISTORY_TOOLS = frozenset(("search_history", "browse_history", "load_history", "read_context_output"))
_APOS = re.compile(r"[\u2019']")


def _norm(s: str) -> str:
    return _APOS.sub("", s.lower())


def _norm_view(s: str) -> str:
    """Same length mapping as _norm's index space: the snippet is cut from the normalized text."""
    return _APOS.sub("", s)


def _stem(w: str) -> str:
    w = _norm(w).strip(".,;:!?\"()[]{}<>*`")
    # r4c: y/ies words stem to the shared root (studies/study -> stud), so the anchored
    # match finds the exact word in both directions.
    if w.endswith("ies") and len(w) - 3 >= 3:
        return w[:-3][:6]
    if w.endswith("y") and len(w) - 1 >= 3:
        return w[:-1][:6]
    for suf in ("ing", "es", "ed", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            w = w[: -len(suf)]
            break
    return w[:6]


def _search_terms(query: str) -> list[str]:
    raw = [w for w in query.split() if w]
    terms: list[str] = []
    for w in raw:
        s = _stem(w)
        if len(s) >= 3 and _norm(w).strip(".,;:!?\"()[]{}<>*`") not in _STOP and s not in terms:
            terms.append(s)
    if not terms:
        terms = [s for s in dict.fromkeys(_stem(w) for w in raw) if s]
    return terms


def _estimate(msgs: list[dict[str, Any]]) -> int:
    try:
        from agent.model_metadata import estimate_messages_tokens_rough
        return int(estimate_messages_tokens_rough(msgs))
    except Exception:
        return sum(len(json.dumps(m, default=str)) for m in msgs) // 4


def _is_turn_start(msg: dict[str, Any]) -> bool:
    return msg.get("role") == "user"


def _turns(body: list[dict[str, Any]]) -> list[tuple[int, int]]:
    """Split a history list into turns: [start, end) index pairs; a turn starts at each user message.
    Rows before the first user message (rare) form turn 0 on their own."""
    starts = [i for i, m in enumerate(body) if _is_turn_start(m)]
    if not starts or starts[0] != 0:
        starts = [0] + starts
    return [(a, starts[n + 1] if n + 1 < len(starts) else len(body)) for n, a in enumerate(starts)]


def _key(msg: dict[str, Any]) -> tuple[str, str]:
    """History-match key. Hermes sends replayed user/assistant rows from their ``api_content`` sidecar (exact
    bytes sent at the time, e.g. a '[Workspace::v1: ...]' line prepended) and pops it from the request copy, while
    ``conversation_messages`` clones keep raw ``content`` plus the sidecar. Key on the sidecar when present so both
    sides compare the wire bytes (r2e; without this, an early version failed open on every request)."""
    side = msg.get("api_content")
    if isinstance(side, str) and side and msg.get("role") in ("user", "assistant"):
        return (str(msg.get("role")), " ".join(side.split())[:200])
    return (str(msg.get("role")), " ".join(_text(msg).split())[:200])


def _head_len(request_messages: list[dict[str, Any]], conversation_messages: Any) -> Optional[int]:
    """r5: the ONE head split for every path (fits, cut, fail-open, last resort) = the split _select uses:
    the first non-system request row whose key matches conversation_messages[0]. None when it cannot be found."""
    if not conversation_messages:
        return None
    first = _key(conversation_messages[0])
    return next((i for i, m in enumerate(request_messages) if m.get("role") != "system" and _key(m) == first), None)


def _call_ids(msg: dict[str, Any]) -> list[str]:
    return [str(tc.get("id")) for tc in (msg.get("tool_calls") or []) if isinstance(tc, dict) and tc.get("id")]


def pairing_problems(msgs: list[dict[str, Any]]) -> list[str]:
    """Two-way check: every tool result has its call, every call has its result."""
    calls: set[str] = set()
    results: set[str] = set()
    for m in msgs:
        calls.update(_call_ids(m))
        if m.get("role") == "tool" and m.get("tool_call_id"):
            results.add(str(m["tool_call_id"]))
    out = [f"result-without-call:{i}" for i in sorted(results - calls)]
    out += [f"call-without-result:{i}" for i in sorted(calls - results)]
    return out


def _rounds(turn: list[dict[str, Any]]) -> list[tuple[int, int]]:
    """Tool rounds inside one turn (index 0 = the user opener, not a round): an assistant message with
    tool_calls plus the tool results right after it."""
    out, i = [], 1
    while i < len(turn):
        m = turn[i]
        if m.get("role") == "assistant" and m.get("tool_calls"):
            j = i + 1
            while j < len(turn) and turn[j].get("role") == "tool":
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


# ---------------------------------------------------------------- engine

class ContextPagingEngine(ContextEngine):

    def __init__(self, settings: Optional[dict[str, Any]] = None) -> None:
        self._s = dict(settings or DEFAULTS)
        self._cuts: OrderedDict[str, int] = _SESS_CUTS  # session_id -> turns paged out; r5 module scope
        self._session_id = ""
        self.cuts = 0                # cuts this session (eval metric)
        self.round_pages = 0         # current-turn rounds stubbed (eval metric)
        self.pairing_misses = 0      # two-way assert misses (logged, never raised)
        self.fail_opens = 0          # history-match failures (eval gate: 0 per run)
        self.compression_count = 0
        self.threshold_percent = 0.95
        self.context_length = 0
        self.threshold_tokens = 0
        self._meas: OrderedDict[str, dict[str, Any]] = _SESS_MEAS  # r3a: session -> sent_est, real, ratio_max; r5
        self.unpaired = 0            # r3b: responses whose ratio fell outside the band
        self._body_est: Optional[int] = None  # r3b: set by _select, read by _sent
        # r3f alarm counters (per engine instance, like the other eval counters) + per-session turn index of the
        # last cut (for ALARM cut_rate). Selection never reads any of these.
        self.alarm_recut_after_rebuild = 0
        self.alarm_cut_rate = 0
        self.alarm_fail_open = 0
        self._cut_idx: OrderedDict[str, int] = _SESS_CUT_IDX  # r5 module scope
        self.r2p_fallbacks = 0          # r5 R2P fallback count, per instance like the other counters
        self._head_now = 0              # r5: head estimate of the request being selected (set in select_context)

    MAX_SESSIONS = CUT_SESSIONS_MAX  # r5: the module dicts share _CUT_SESSIONS's cap (was 64 per instance)

    # -- r3a real-token measure
    def _real_mode(self) -> bool:
        return int(self._s.get("window_real_tokens") or 0) > 0

    def _m(self) -> dict[str, Any]:
        with _SESS_LOCK:
            m = self._meas.get(self._session_id)
            if m is None:
                m = self._meas[self._session_id] = {"sent_est": 0, "sent_body": 0, "real": 0, "ratio_max": 0.0,
                                                    "cut_at": 0, "ratio_last": 0.0, "cut_pending": 0,
                                                    "sent_head": 0, "ratio_body": 0.0, "notice_est": 0,
                                                    "unpaired_since": 0}  # r6.0: band starvation anchor
                while len(self._meas) > self.MAX_SESSIONS:
                    self._meas.popitem(last=False)
            self._meas.move_to_end(self._session_id)
            return m

    def _ratio(self) -> float:
        r = self._m()["ratio_max"]
        return r if r > 0 else float(self._s.get("ratio_default") or 2.90)

    def _ratio_sel(self) -> float:
        """r3d: SELECTION sizes keep/window with the session's LATEST measured ratio (the trigger
        stays on ratio_max via _ratio/_projected_real, which bounds any over-keep). No measurement yet = _ratio()."""
        r = self._m().get("ratio_last") or 0.0
        return r if r > 0 else self._ratio()

    def _projected_real(self, est_now: int, base: str = "sent_est") -> int:
        """Real tokens of a request whose estimate is est_now. With a measured last request and no cut since, it
        is that request's prompt_tokens + the rows added since x ratio; else est_now x ratio. base = the estimate
        of the sent request in the same shape as est_now (r3b: "sent_body" = head + kept turns, no notice)."""
        m, r = self._m(), self._ratio()
        b = m.get(base) or 0
        if m["real"] > 0 and b > 0 and est_now >= b and self._cut_turns == m["cut_at"] and not m.get("unpaired_since"):  # r6.0: doubt drops the anchor
            return int(m["real"] + (est_now - b) * r)
        return int(est_now * r)

    @property
    def _cut_turns(self) -> int:
        return self._cuts.get(self._session_id, 0)

    @_cut_turns.setter
    def _cut_turns(self, value: int) -> None:
        with _SESS_LOCK:
            self._cuts[self._session_id] = int(value)
            self._cuts.move_to_end(self._session_id)
            _DIRTY_SIDS.add(self._session_id)  # R1: mark as this process's own cut
            while len(self._cuts) > self.MAX_SESSIONS:
                self._cuts.popitem(last=False)
            _persist_state()  # r6.1: survive process restarts

    # -- required surface
    @property
    def name(self) -> str:
        return NAME

    def on_session_start(self, session_id: str, **kwargs: Any) -> None:
        # Per-session cut state: switching sessions keeps each session's own cut.
        self._session_id = str(session_id or "")

    def on_session_reset(self) -> None:
        super_reset = getattr(super(), "on_session_reset", None)
        if callable(super_reset):
            super_reset()
        with _SESS_LOCK:
            self._cuts.pop(self._session_id, None)
            self._meas.pop(self._session_id, None)
            self.cuts = self.round_pages = 0
            _CUT_SESSIONS.pop(self._session_id, None)  # r3f: a reset is a new conversation, not a rebuild
            self._cut_idx.pop(self._session_id, None)
            _RESET_SIDS.add(self._session_id)  # B-1 fix: mark for removal from disk
            _persist_state()  # r6.1: remove session from disk

    def update_from_response(self, usage: dict[str, Any]) -> None:
        usage = usage or {}
        self.last_prompt_tokens = int(usage.get("prompt_tokens") or 0)
        self.last_completion_tokens = int(usage.get("completion_tokens") or 0)
        self.last_total_tokens = int(usage.get("total_tokens") or 0) or self.last_prompt_tokens + self.last_completion_tokens
        if self._real_mode():  # r3a: the ratio of the request this response answers
            m = self._m()
            if self.last_prompt_tokens > 0 and m["sent_est"] > 0:
                r = self.last_prompt_tokens / m["sent_est"]
                if not RATIO_MIN <= r <= RATIO_MAX:  # r3b: an unpaired response (e.g. a fork's) never sets the ratio
                    self.unpaired += 1
                    m["unpaired_since"] = m.get("unpaired_since", 0) + 1  # r6.0: band starvation anchor
                    if m.get("cut_pending"):
                        m["cut_deferred"] = int(m.get("cut_deferred") or 0) + 1
                    logger.info("context_paging: unpaired real=%d est=%d ratio=%.2f outside %.1f-%.1f, skipped "
                                "(unpaired=%d session=%s) since=%d", self.last_prompt_tokens, m["sent_est"], r,
                                RATIO_MIN, RATIO_MAX, self.unpaired, self._session_id or "-",
                                m["unpaired_since"])
                    return
                m["real"] = self.last_prompt_tokens
                m["unpaired_since"] = 0  # r6.0: accepted measurement re-arms the anchor
                m["ratio_last"] = r
                self._derive_body(m)  # r5 R2P
                if m.get("cut_pending"):  # r3d: the first measured request after a cut = kept_real observed
                    # r3e: name the ratio_sel the cut used; 'deferred' when unpaired responses came first
                    logger.info("context_paging: kept_real=%d after cut %d (keep_real=%d window_real=%d ratio_sel_used=%.2f%s) "
                                "(session=%s)", self.last_prompt_tokens, m["cut_pending"],
                                int(self._s.get("keep_real_tokens") or 0), int(self._s.get("window_real_tokens") or 0),
                                m.get("cut_ratio_sel") or 0.0,
                                " deferred=%d" % m["cut_deferred"] if m.get("cut_deferred") else "", self._session_id or "-")
                    # r3f C3: own line (the kept_real line above is stable per the log contract)
                    logger.info("context_paging: C3 kept after cut %d actual_kept=%d%s (session=%s)", m["cut_pending"],
                                self.last_prompt_tokens, _c3_tail(self.last_prompt_tokens, m), self._session_id or "-")
                    m["cut_pending"] = 0
                    m["cut_deferred"] = 0
                if r > m["ratio_max"]:
                    m["ratio_max"] = r
                logger.info("context_paging: measured real=%d est=%d ratio=%.2f ratio_max=%.2f (session=%s)",
                            self.last_prompt_tokens, m["sent_est"], r, m["ratio_max"], self._session_id or "-")

    def _r2p_on(self) -> bool:
        return self._real_mode() and float(self._s.get("ratio_head") or 0.0) > 0.0

    def _derive_body(self, m: dict[str, Any]) -> None:
        """r5 R2P: ratio_body = (real - ratio_head x sent_head) / (sent_est - sent_head) from the
        measured request. Degenerate (head0 | body0 | neg | band) -> ratio_body cleared (selection uses ratio_last
        until the next valid derivation) + one WARNING line, counted on the fallback row. Never raises."""
        try:
            if not self._r2p_on():
                return
            rh = float(self._s["ratio_head"])
            sh, se, real = int(m.get("sent_head") or 0), int(m.get("sent_est") or 0), int(m.get("real") or 0)
            why, rb = None, 0.0
            if sh <= 0:
                why = "head0"
            elif se - sh <= 0:
                why = "body0"
            elif real - rh * sh <= 0:
                why = "neg"
            else:
                rb = (real - rh * sh) / (se - sh)
                if not float(self._s["body_band_min"]) <= rb <= float(self._s["body_band_max"]):
                    why = "band"
            if why is None:
                m["ratio_body"] = rb
                return
            m["ratio_body"] = 0.0
            self.r2p_fallbacks += 1
            logger.warning("context_paging: R2P fallback reason=%s count=%d ratio_body=%.3f (session=%s)", why,
                           self.r2p_fallbacks, rb, self._session_id or "-")
        except Exception:
            pass

    def should_compress(self, prompt_tokens: int | None = None) -> bool:
        return False  # paging replaces compaction

    def compress(self, messages, current_tokens=None, focus_topic=None, force=False, memory_context=""):
        return messages  # passthrough; manual /compress is a no-op

    def has_content_to_compress(self, messages) -> bool:
        return False

    def update_model(self, model, context_length, base_url="", api_key="", provider="", api_mode="") -> None:
        self.context_length = int(context_length or 0)
        self.threshold_tokens = int(self.context_length * self.threshold_percent)

    def clone_for_agent(self) -> "ContextPagingEngine":
        c = ContextPagingEngine(self._s)
        c.context_length, c.threshold_tokens = self.context_length, self.threshold_tokens
        return c

    def get_status(self) -> dict[str, Any]:
        st = {"last_prompt_tokens": max(self.last_prompt_tokens, 0), "threshold_tokens": self.threshold_tokens,
              "context_length": self.context_length,
              "usage_percent": min(100, self.last_prompt_tokens / self.context_length * 100) if self.context_length else 0,
              "compression_count": self.compression_count}
        st.update({"paging_cut_turns": self._cut_turns, "paging_cuts": self.cuts,
                   "paging_round_pages": self.round_pages, "paging_pairing_misses": self.pairing_misses,
                   "paging_fail_opens": self.fail_opens, "paging_unpaired": self.unpaired,
                   "paging_alarm_recut_after_rebuild": self.alarm_recut_after_rebuild,
                   "paging_alarm_cut_rate": self.alarm_cut_rate, "paging_alarm_fail_open": self.alarm_fail_open,
                   "paging_r2p_fallbacks": self.r2p_fallbacks})
        return st

    # -- selection
    def _limits(self, budget_tokens: int) -> tuple[int, int]:
        if self._real_mode():  # r3a: real limits -> estimate units at the session ratio
            w, k = int(self._s["window_real_tokens"]), int(self._s.get("keep_real_tokens") or 0)
            if budget_tokens and w > int(budget_tokens * 0.9):
                scale = int(budget_tokens * 0.9) / w
                w, k = int(w * scale), int(k * scale)
            # r3d: KEEP (sizing) on the latest measured ratio; WINDOW stays on ratio_max because
            # _fail_open sends a request unchanged when its estimate is under it (a lower ratio there could overflow).
            # r3e: keep never exceeds the window at ratio_max (a low single ratio_last sample
            # must not size a first post-cut request past the model window)
            wr = int(w / self._ratio())
            return wr, min(int(k / self._ratio_sel()), wr)
        w, k = self._s["window_tokens"], self._s["keep_tokens"]
        if budget_tokens and w > int(budget_tokens * 0.9):
            scale = int(budget_tokens * 0.9) / w
            w, k = int(w * scale), int(k * scale)
        return w, k

    def select_context(self, request_messages, *, conversation_messages=None, incoming_message=None, budget_tokens=0):
        if not request_messages:
            return None
        window, keep = self._limits(budget_tokens)
        self._head_now = 0
        if self._r2p_on():  # r5: head estimate of THIS request, same split on every path; 0 = not found
            try:
                h = _head_len(request_messages, conversation_messages)
                self._head_now = _estimate(request_messages[:h]) if h else 0
            except Exception:
                self._head_now = 0
        try:
            out, reason = self._select(request_messages, conversation_messages, window, keep)
        except Exception as e:  # never let the host fail open on an over-window request
            out, reason = None, f"exception {type(e).__name__}"
        if reason is None:
            self._sent(out if out is not None else request_messages)
            return out
        try:
            fo = self._fail_open(request_messages, window, keep, reason)
            self._sent(fo if fo is not None else request_messages)
            return fo
        except Exception as e:  # last resort: head + current turn only
            logger.warning("context_paging: positional selection failed (%s); sending head + current turn",
                           type(e).__name__)
            req = request_messages
            h = next((i for i, m in enumerate(req) if m.get("role") == "user"), len(req))
            last = max((i for i, m in enumerate(req) if m.get("role") == "user"), default=None)
            lr = None if last is None else list(req[:h]) + [dict(m) for m in req[last:]]
            self._sent(lr if lr is not None else req)  # r3b
            return lr

    def _sent(self, msgs) -> None:
        """r3a: remember the estimate of the request that goes out (the next response's ratio uses it)."""
        if self._real_mode():
            try:
                m = self._m()
                m["sent_est"], m["cut_at"] = _estimate(msgs), self._cut_turns
                m["sent_head"] = int(self._head_now or 0)  # r5 (0 -> R2P fallback head0)
                body = getattr(self, "_body_est", None)
                m["sent_body"] = body if body is not None else 0  # r3b: set by _select on the cut path only
            except Exception:
                pass
            finally:
                self._body_est = None

    def _fits(self, request_messages, window) -> bool:
        """No cut yet: does the request fit? r3a: projected real <= window_real; else the estimate <= window."""
        est = _estimate(request_messages)
        if self._real_mode():
            return self._projected_real(est) <= int(self._s["window_real_tokens"])
        return est <= window

    def _over(self, est_kept: int, window: int) -> bool:
        """r3b: the re-cut trigger with a cut in place. Real mode: projected real of the kept request >
        window_real (measured base when no cut since the measured request); else the estimate > window."""
        if self._real_mode():
            return self._projected_real(est_kept, "sent_body") > int(self._s["window_real_tokens"])
        return est_kept > window

    def _fail_open(self, req, window, keep, reason):
        """History match failed. Under the window: send unchanged. Over it: positional selection that needs no
        history match (head = rows before the first user row; newest whole turns up to keep)."""
        self.fail_opens += 1
        over = _estimate(req) > window
        logger.warning("context_paging: fail-open #%d (%s); %s (session=%s)", self.fail_opens, reason,
                       "positional selection" if over else "under window, sent unchanged", self._session_id or "-")
        self.alarm_fail_open += 1  # r3f: the line above is stable per the log contract
        logger.warning("context_paging: ALARM fail_open count=%d (session=%s)", self.alarm_fail_open,
                       self._session_id or "-")
        if not over:
            return None
        h = next((i for i, m in enumerate(req) if m.get("role") == "user"), len(req))
        head, body = req[:h], req[h:]
        if not body:
            return None
        turns = _turns(body)
        last = len(turns) - 1
        tok = [_estimate(body[a:b]) for a, b in turns]
        cut = 0
        while cut < last and sum(tok[cut:]) > keep:
            cut += 1
        kept = [dict(m) for m in body[turns[cut][0]:]]
        cur_a = turns[last][0] - turns[cut][0]
        if _estimate(kept[cur_a:]) > keep:
            kept = kept[:cur_a] + self._stub_rounds(kept[cur_a:], keep, None)
        if cut > 0:
            kept[0] = self._with_notice(kept[0], self._notice(body, turns, cut))
        out = list(head) + kept
        self._check_pairs(out)
        return out

    def _check_pairs(self, out):
        probs = pairing_problems(out)
        if probs:
            self.pairing_misses += len(probs)
            logger.warning("context_paging: pairing check: %s (session=%s)", ",".join(probs[:6]), self._session_id or "-")

    def _alarm_on_cut(self, prev: int, turn_idx: int) -> None:
        """r3f C2: alarms raised by a cut. Counters + WARNING lines only; never raises into selection."""
        try:
            sid = self._session_id
            if not sid:
                return
            _SESS_LOCK.acquire()
            if prev == 0 and sid in _CUT_SESSIONS:
                self.alarm_recut_after_rebuild += 1
                logger.warning("context_paging: ALARM recut_after_rebuild count=%d cuts=%d (session=%s)",
                               self.alarm_recut_after_rebuild, self.cuts, sid)
            _CUT_SESSIONS[sid] = None
            _CUT_SESSIONS.move_to_end(sid)
            while len(_CUT_SESSIONS) > CUT_SESSIONS_MAX:
                _CUT_SESSIONS.popitem(last=False)
            p = self._cut_idx.get(sid)
            if p is not None and turn_idx - p <= CUT_RATE_GAP_TURNS:
                self.alarm_cut_rate += 1
                logger.warning("context_paging: ALARM cut_rate count=%d gap_turns=%d (session=%s)",
                               self.alarm_cut_rate, turn_idx - p, sid)
            self._cut_idx[sid] = turn_idx
            self._cut_idx.move_to_end(sid)
            while len(self._cut_idx) > self.MAX_SESSIONS:
                self._cut_idx.popitem(last=False)
        except Exception:
            pass
        finally:
            try:
                _SESS_LOCK.release()
            except RuntimeError:
                pass

    def _select(self, request_messages, conversation_messages, window, keep):
        """Returns (selection or None, None) on the normal path, or (None, reason) to fail open."""
        if self._cut_turns == 0 and self._fits(request_messages, window):
            return None, None  # fits: byte-identical request
        if not conversation_messages:
            return None, "no conversation_messages"
        # Head = everything before the first history row (system prompt, prefill, MOA context).
        h = _head_len(request_messages, conversation_messages)  # r5: same split as every other path
        if h is None:
            return None, "history start not found in request"
        head, body = request_messages[:h], request_messages[h:]
        turns = _turns(body)
        conv_turns = _turns(conversation_messages)
        if len(turns) != len(conv_turns):
            return None, f"request turns {len(turns)} != history turns {len(conv_turns)}"
        last = len(turns) - 1  # current turn, never paged as a whole

        cut = min(self._cut_turns, last)
        tok = [_estimate(body[a:b]) for a, b in turns]
        r2p = None
        if self._r2p_on() and float(self._m().get("ratio_body") or 0.0) > 0.0:
            # r5 R2P: keep target real = keep_real x keep_margin INCLUDING head + notice.
            mm, rh = self._m(), float(self._s["ratio_head"])
            rb, ne, he = float(mm["ratio_body"]), int(mm.get("notice_est") or 0), _estimate(head)
            kb = (int(self._s.get("keep_real_tokens") or 0) * float(self._s["keep_margin"]) - rh * he - rb * ne) / rb
            r2p = {"rb": rb, "rh": rh, "ne": ne, "he": he, "kb": int(kb), "why": "ok"}
            if kb <= 0:  # head alone over target: keep the current turn only
                r2p["why"], kb = "head_over_keep", 0
                self.r2p_fallbacks += 1
                logger.warning("context_paging: R2P fallback reason=head_over_keep count=%d (session=%s)",
                               self.r2p_fallbacks, self._session_id or "-")
            keep = min(int(kb), window)  # r3e cap kept: keep never exceeds the window
        if self._over(_estimate(head) + sum(tok[cut:]), window) or cut != self._cut_turns:
            new = cut
            while new < last and sum(tok[new:]) > keep:
                new += 1
            if new != self._cut_turns:
                # r3f C3: read BEFORE any state below changes (_projected_real depends on _cut_turns vs cut_at).
                c3 = None
                if self._real_mode():
                    c3 = {"trig": self._projected_real(_estimate(head) + sum(tok[cut:]), "sent_body"),
                          "pred": (int(r2p["rh"] * r2p["he"] + r2p["rb"] * (sum(tok[new:]) + r2p["ne"])) if r2p
                                   else int((_estimate(head) + sum(tok[new:])) * self._ratio_sel())),
                          "last": int(self._m().get("real") or 0)}
                prev = self._cut_turns
                self.cuts += 1
                freed = sum(tok[self._cut_turns:new]) if new > self._cut_turns else 0
                logger.info("context_paging: cut %d -> %d turns paged (session=%s)%s", self._cut_turns, new,
                            self._session_id or "-",
                            f" ratio_sel={self._ratio_sel():.2f} ratio_max={self._ratio():.2f} freed_est={freed}"
                            f" freed_real~{int(freed * self._ratio_sel())} window_est={window} keep_est={keep}"
                            f" kept_est={sum(tok[new:])}" if self._real_mode() else "")
                if self._real_mode():
                    mm = self._m()
                    mm["cut_pending"], mm["cut_ratio_sel"], mm["cut_deferred"] = self.cuts, self._ratio_sel(), 0
                    mm["cut_trig"], mm["cut_pred"], mm["cut_last"] = c3["trig"], c3["pred"], c3["last"]
                    # r3f C3: own line (the cut line above is stable per the log contract)
                    logger.info("context_paging: C3 at cut %d (%d -> %d) trigger_projected_real=%d window_target=%d "
                                "predicted_kept=%d keep_target=%d last_measured_real=%d (session=%s)", self.cuts,
                                prev, new, c3["trig"], int(self._s.get("window_real_tokens") or 0), c3["pred"],
                                int(self._s.get("keep_real_tokens") or 0), c3["last"], self._session_id or "-")
                self._alarm_on_cut(prev, last)
                if r2p:  # r5: own line (cut / C3 lines stay byte-identical); feeds the head-share quartile split
                    tot = r2p["he"] + sum(tok[new:])
                    logger.info("context_paging: R2P at cut %d head_est=%d notice_est=%d kept_est=%d ratio_head=%.2f "
                                "ratio_body=%.3f keep_body_est=%d head_share=%.3f mode=%s (session=%s)", self.cuts,
                                r2p["he"], r2p["ne"], sum(tok[new:]), r2p["rh"], r2p["rb"], r2p["kb"],
                                (r2p["he"] / tot) if tot else 0.0, r2p["why"], self._session_id or "-")
            cut = self._cut_turns = new

        kept = [dict(m) for m in body[turns[cut][0]:]]
        # Current turn alone too big: stub its oldest whole tool rounds.
        cur_a = turns[last][0] - turns[cut][0]
        if _estimate(kept[cur_a:]) > keep:
            kept = kept[:cur_a] + self._stub_rounds(kept[cur_a:], keep, conv_turns[last][0])
        if cut > 0:
            _nt = self._notice(conversation_messages, conv_turns, cut)
            kept[0] = self._with_notice(kept[0], _nt)
            if self._r2p_on():  # r5: notice estimate for the next keep_body_est (previous notice is used)
                try:
                    self._m()["notice_est"] = _estimate([{"role": "user", "content": _nt}])
                except Exception:
                    pass
        self._body_est = _estimate(head) + sum(tok[cut:])  # r3b: shape of _over's est_kept
        out = list(head) + kept
        self._check_pairs(out)
        return out, None

    def _stub_rounds(self, turn: list[dict[str, Any]], keep: int, base: Optional[int]) -> list[dict[str, Any]]:
        """Whole rounds only: the assistant call stays, each of its results becomes a stub with the same
        tool_call_id, so call and result stay paired. The newest round is never stubbed."""
        out = list(turn)
        for a, b in _rounds(turn)[:-1]:
            if _estimate(out) <= keep:
                break
            for i in range(a, b):
                m = out[i]
                if m.get("role") == "tool":
                    where = (f"read_context_output(id=\"m{base + i}\")" if base is not None
                             else "find it with search_history")
                    out[i] = {**m, "content": f"[paged out: tool output {len(_text(m))} chars; {where}]"}
            self.round_pages += 1
        return out

    def _notice(self, conv: list[dict[str, Any]], conv_turns: list[tuple[int, int]], cut: int) -> str:
        s = self._s
        users: list[str] = []
        budget = s["notice_user_chars"]
        for t in range(cut - 1, -1, -1):  # newest paged first, until the cap
            a, b = conv_turns[t]
            u = next((m for m in conv[a:b] if m.get("role") == "user"), None)
            if u is None:
                continue
            txt = " ".join(_text(u).split())
            if txt.startswith(NOTICE_TAG):
                continue
            txt = txt[: s["notice_user_each"]]
            if len(txt) > budget:
                break
            budget -= len(txt)
            users.append(f"- turn {t}: {txt}")
        users.reverse()
        replies: list[str] = []
        for t in range(cut - 1, max(-1, cut - 1 - s["notice_reply_turns"]), -1):
            a, b = conv_turns[t]
            r = next((m for m in reversed(conv[a:b]) if m.get("role") == "assistant" and _text(m).strip()
                      and not m.get("tool_calls")), None)
            if r is not None:
                replies.append(f"- turn {t}: {' '.join(_text(r).split())[: s['notice_reply_each']]}")
        replies.reverse()
        return "\n".join([
            NOTICE_TAG,
            f"Turns 0-{cut - 1} of this conversation are paged out of your context. They are NOT deleted.",
            "Before you rely on an earlier preference, decision, name or result, check for it with "
            "search_history(query), browse_history(start, end), load_history(turn) or read_context_output(id).",
            "If the user mentions something you cannot see here (a date, name, rule or earlier result), "
            "search_history for it BEFORE you ask them.",  # r4
            "Earlier user messages (copied, may be cut short):", *(users or ["- (none)"]),
            "Your last final replies before the cut (copied):", *(replies or ["- (none)"]),
            "[end of notice; the conversation continues below]",
        ])

    @staticmethod
    def _with_notice(msg: dict[str, Any], notice: str) -> dict[str, Any]:
        m = dict(msg)
        c = m.get("content")
        if isinstance(c, list):
            m["content"] = [{"type": "text", "text": notice + "\n\n"}] + list(c)
        else:
            m["content"] = f"{notice}\n\n{c if c is not None else ''}"
        return m

    # -- tools
    def get_tool_schemas(self) -> list[dict[str, Any]]:
        def fn(name, desc, props, req):
            return {"name": name, "description": desc,
                    "parameters": {"type": "object", "properties": props, "required": req}}
        return [
            fn("search_history", "Search this conversation's full history, including turns paged out of your "
               "context. Use one or two distinctive words from what you are looking for (a name, number or rare "
               "word), not a sentence, e.g. search_history(query=\"Valtonen\"). Any word may match; results are "
               "ranked by how many query words they contain. No hit: try another word or spelling, or browse_history. "
               "Returns turn numbers, message ids and snippets.",
               {"query": {"type": "string"}, "max_results": {"type": "integer", "default": 8}}, ["query"]),
            fn("browse_history", "List turns start..end of this conversation (user message and final reply, cut short).",
               {"start": {"type": "integer"}, "end": {"type": "integer"}}, ["start"]),
            fn("load_history", "Return the full text of one turn of this conversation.",
               {"turn": {"type": "integer"}, "offset": {"type": "integer", "default": 0}}, ["turn"]),
            fn("read_context_output", "Return one message (for example a paged tool output) by id, e.g. \"m123\".",
               {"id": {"type": "string"}, "offset": {"type": "integer", "default": 0},
                "limit": {"type": "integer", "default": 12000}}, ["id"]),
        ]

    def handle_tool_call(self, name: str, args: dict[str, Any], **kwargs: Any) -> str:
        msgs = [m for m in (kwargs.get("messages") or []) if isinstance(m, dict)]
        turns = _turns(msgs) if msgs else []
        try:
            if name == "search_history":
                terms = _search_terms(str(args.get("query", "")))  # r4: any-word, stemmed, ranked
                if not terms:
                    return json.dumps({"error": "empty query"})
                n = max(1, min(int(args.get("max_results") or 8), 25))
                # r4b: never match the history tools' own earlier results (a missed search
                # echoes its terms and would outrank the fact on the retry the tool text asks for).
                pats = {w: re.compile(r"\b" + re.escape(w)) for w in terms}
                own = {tc.get("id") for m in msgs for tc in (m.get("tool_calls") or []) if isinstance(tc, dict)
                       and (tc.get("function") or {}).get("name") in _HISTORY_TOOLS}
                found = []
                for t, (a, b) in enumerate(turns):
                    if t == len(turns) - 1 and len(turns) > 1:
                        continue  # r4b: the current turn is in context already; it only competes with the history
                    for i in range(a, b):
                        if msgs[i].get("role") == "tool" and msgs[i].get("tool_call_id") in own:
                            continue
                        txt = _text(msgs[i])
                        if txt.startswith(NOTICE_TAG):
                            txt = txt.split("[end of notice; the conversation continues below]", 1)[-1]
                        low = _norm(txt)
                        got = [w for w in terms if pats[w].search(low)]  # r4b (a): stem anchored at a word start
                        if got:
                            found.append((len(got), t < self._cut_turns, msgs[i].get("role") == "user", i, t, got, txt, low))
                # r4b (b): count, then paged-out turns first (what search is for), then user role, then newest
                found.sort(key=lambda h: (-h[0], -h[1], -h[2], -h[3]))
                hits = []
                for c, _, _, i, t, got, txt, low in found[:n]:
                    p = pats[got[0]].search(low).start()
                    hits.append({"turn": t, "id": f"m{i}", "role": msgs[i].get("role"), "paged": t < self._cut_turns,
                                 "matched": got, "snippet": " ".join(_norm_view(txt)[max(0, p - 150): p + 250].split())})
                out = {"total_turns": len(turns), "paged_turns": self._cut_turns, "terms": terms,
                       "total_matches": len(found), "hits": hits}
                if not hits:
                    out["hint"] = "no match: try one other distinctive word or spelling, or browse_history"
                return json.dumps(out, ensure_ascii=False)
            if name == "browse_history":
                s = max(0, int(args.get("start") or 0))
                e = min(len(turns) - 1, int(args.get("end") if args.get("end") is not None else s + 9), s + 19)
                rows = []
                for t in range(s, e + 1):
                    a, b = turns[t]
                    u = next((m for m in msgs[a:b] if m.get("role") == "user"), None)
                    r = next((m for m in reversed(msgs[a:b]) if m.get("role") == "assistant" and _text(m).strip()), None)
                    rows.append({"turn": t, "user": " ".join(_text(u).split())[:200] if u else "",
                                 "reply": " ".join(_text(r).split())[:200] if r else ""})
                return json.dumps({"total_turns": len(turns), "turns": rows}, ensure_ascii=False)
            if name == "load_history":
                t = int(args.get("turn"))
                if not 0 <= t < len(turns):
                    return json.dumps({"error": f"turn out of range 0-{len(turns) - 1}"})
                a, b = turns[t]
                parts = []
                for i in range(a, b):
                    m = msgs[i]
                    extra = ""
                    if m.get("tool_calls"):
                        extra = " tool_calls=" + json.dumps([tc.get("function", {}).get("name") for tc in m["tool_calls"]])
                    parts.append(f"[m{i} {m.get('role')}{extra}]\n{_text(m)}")
                full = "\n\n".join(parts)
                off = max(0, int(args.get("offset") or 0))
                return json.dumps({"turn": t, "chars": len(full), "offset": off, "text": full[off: off + 12000],
                                   "more": off + 12000 < len(full)}, ensure_ascii=False)
            if name == "read_context_output":
                mid = re.fullmatch(r"m(\d+)", str(args.get("id", "")).strip())
                if not mid or int(mid.group(1)) >= len(msgs):
                    return json.dumps({"error": "unknown id"})
                txt = _text(msgs[int(mid.group(1))])
                off = max(0, int(args.get("offset") or 0))
                lim = max(1, min(int(args.get("limit") or 12000), 24000))
                return json.dumps({"id": args["id"], "chars": len(txt), "offset": off, "text": txt[off: off + lim],
                                   "more": off + lim < len(txt)}, ensure_ascii=False)
        except Exception as e:
            return json.dumps({"error": f"{type(e).__name__}: {e}"})
        return json.dumps({"error": f"Unknown context engine tool: {name}"})
