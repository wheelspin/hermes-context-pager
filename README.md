# hermes-context-pager

> **Status: experimental (0.2.0).** Used in production on one deployment since November 2026. In production use, no fail-open events, no broken tool pairing, and no over-window keeps have been observed; but sizing is loose and re-cuts are frequent. See [Known limitations](#known-limitations).

Two plugins for [Hermes Agent](https://github.com/NousResearch/hermes-agent) that **page old turns out of the request** instead of compacting (summarizing) them. The full conversation history is preserved and accessible through four recovery tools.

| Plugin | What it does | Required? |
|--------|-------------|-----------|
| **context_paging** | Context engine — decides what to cut, builds the paging notice, provides recovery tools | Yes |
| **pagekeep** | Delivers the paged-out turns to the memory provider's checkpoint (or a file fallback) that paging would otherwise skip | Optional |

Ported from the idea in [pi-context-paging](https://github.com/rochecompaan/pi-context-paging) (Roche Compaan) to the Hermes `ContextEngine` interface.

## How it works

### context_paging (the engine)

- The persisted history is never changed. `select_context()` picks what goes into each request.
- While the request fits the token window, it is sent unchanged.
- When it exceeds the window, the oldest whole turns are cut until the kept history fits within `keep_tokens`. The cut point stays fixed until the window fills again, keeping the request prefix stable between cuts.
- A **paging notice** is inserted at the front of the first kept turn. It holds excerpts copied from the paged turns (user messages, the last final replies) and names the recovery tools.
- If the current turn alone exceeds `keep_tokens`, its oldest whole tool rounds (call + results) become one-line stubs with `read_context_output` ids. Tool calls and results are never split.
- **Four tools** let the model read the full history:
  - `search_history(query)` -- stemmed any-word search, ranked by match count
  - `browse_history(start, end)` -- list turns with summaries
  - `load_history(turn)` -- full text of one turn
  - `read_context_output(id)` -- one message by id (e.g. a paged tool output)

### pagekeep (the checkpoint companion)

context_paging's `should_compress()` is always False, so Hermes never reaches `memory_manager.on_pre_compress()` and the memory provider (e.g. holographic) never writes its checkpoint of the paged turns. The turns stay in the conversation history either way (paging never changes it); what is missing without pagekeep is the memory provider's checkpoint of them.

pagekeep hooks `pre_api_request`, detects each new cut, and:
1. Sanitizes the paged rows (same hygiene pipeline as `MemoryManager.on_pre_compress`)
2. Calls the memory provider's `on_pre_compress()` with the evidence if the provider is **v2** (`pre_compress_checkpoint_api_version >= 2`), **or**
3. Writes a 0600 file record under `$HERMES_HOME/pagekeep/` as a fallback — this is the default when no v2 provider serves the session (note: the file contains redacted conversation text from the paged turns, up to 3000 chars per row, capped at 200 files)

Safety: pagekeep verifies slice alignment before every write (the first kept request row must end with the corresponding history row's text). When either row is absent the check passes; a mismatch retries up to 3 times, then logs ERROR and skips — it never writes a misaligned checkpoint.

## Real-token mode

When `window_real_tokens > 0`, the engine sizes cuts using the **actual** `prompt_tokens` from the API response (the real/estimate ratio of the session), not the rough character-based estimate. This handles caching, prompt prefixes, and tokenizer variance that make estimates unreliable at scale.

## Two-part keep sizing

When `ratio_head > 0`, the engine splits the request into head (system prompt, prefill) and body (conversation turns), applying separate ratio estimates to each. This prevents head-heavy requests from over-cutting the conversation body.

## Installation

This repo contains two plugin directories. Copy one or both into your Hermes plugins folder:

```bash
# Clone the repository
git clone https://github.com/wheelspin/hermes-context-pager.git

# Copy the context engine (required)
cp -r hermes-context-pager/context_paging ~/.hermes/plugins/context_paging

# Copy the checkpoint companion (optional, recommended for long sessions)
cp -r hermes-context-pager/pagekeep ~/.hermes/plugins/pagekeep
```

Then set the context engine in your Hermes `config.yaml`:

```yaml
context:
  engine: context_paging
```

Tested with Hermes v0.23.5; not yet tested on v1.0.0. The context_paging plugin directory must be writable by the Hermes process (for the `.pager-state.json` state file). Run `hermes plugins validate` to check import compatibility on your version.

## Configuration

### context_paging

Settings can be provided in `config.yaml` under the plugin entry, or via the Hermes `get_config` callback at registration time:

```yaml
plugins:
  entries:
    context_paging:
      settings:
        # -- Estimate mode (default) --
        window_tokens: 64000      # cut when the request exceeds this
        keep_tokens: 40000        # history tokens kept after a cut
        notice_user_chars: 6000   # total chars of copied user messages in the notice
        notice_user_each: 600     # chars per copied user message
        notice_reply_turns: 3     # final replies copied from the newest paged turns
        notice_reply_each: 800    # chars per copied reply

        # -- Real-token mode (set window_real_tokens > 0 to enable) --
        # window_real_tokens: 900000
        # keep_real_tokens: 600000
        # ratio_default: 2.90     # used before the first measurement

        # -- Two-part keep sizing (set ratio_head > 0 to enable) --
        # ratio_head: 0.0         # head ratio; 0 = OFF
        # keep_margin: 0.90       # fraction of keep budget to target
        # body_band_min: 0.8      # min acceptable body ratio
        # body_band_max: 1.8      # max acceptable body ratio
```

**Note:** The ratio values (2.90, 3.12, 0.8-1.8) were fitted on one deployment with one tokenizer. Measure your own from the `context_paging: measured real=N est=M ratio=R` log lines before tuning.

The `config_schema` in `plugin.yaml` lists the six estimate-mode settings. The seven real-token and two-part sizing settings above are config-file only.

### pagekeep

```yaml
plugins:
  entries:
    pagekeep:
      settings:
        write: true               # false = log-only, no provider call, no file
        file_fallback: true       # write a 0600 file when no v2 memory provider serves the session
```

pagekeep has no required configuration. It auto-detects the context_paging engine module and the memory provider at runtime.

## Dependencies

### context_paging

**Required (stdlib only):** `json`, `logging`, `math`, `os`, `re`, `threading`, `collections`, `typing`. On POSIX: `fcntl` (for state persistence file locking; gracefully absent on non-POSIX).

**Optional (graceful fallback if absent):**
- `agent.context_engine.ContextEngine` -- Hermes base class (a stub is used in tests)
- `agent.model_metadata.estimate_messages_tokens_rough` -- token estimator (falls back to `len(json.dumps(m)) // 4`)
- `hermes_cli.config.load_config_readonly` -- config file reader (falls back to direct YAML read)
- `hermes_constants.get_hermes_home` -- Hermes home path
- `yaml` -- used only in the config-file fallback path

### pagekeep

**Required (stdlib only):** `logging`, `os`, `re`, `sys`, `threading`, `time`, `collections`, `typing`.

**Required (Hermes internals — graceful fallback on import failure makes pagekeep idle):**
- `agent.memory_manager._redact_for_provider` -- provider sanitization
- `agent.memory_manager._without_provider_invisible_display_data` (v0.23.5+) or `agent.message_metadata.without_withheld_prompts` -- display-data sanitization
- `agent.conversation_compression._direct_messages_for_pre_compress_memory` -- message extraction
- `agent.memory_caller_scope._claims`, `_claims_lock`, `caller_scope` -- provider registry and owner gate
- `hermes_constants.get_hermes_home`, `hermes_home_key` -- home path for file fallback

If any coupling is missing, pagekeep logs a warning and stays idle — it never crashes or corrupts the turn.

## Log contract

### context_paging

The engine writes structured log lines prefixed with `context_paging:` that are designed to be stable and grep-able. Key lines include:
- `context_paging: settings: mode=... window=... keep=...` -- settings at registration
- `context_paging: cut N -> M turns paged` -- a cut happened
- `context_paging: measured real=N est=M ratio=R` -- real-token measurement
- `context_paging: kept_real=N after cut K` -- kept tokens after a cut (real mode)
- `context_paging: fail-open #N` -- history match failed, fallback used
- `context_paging: unpaired real=N est=M ratio=R` -- response ratio outside band
- `context_paging: ALARM <kind>` -- diagnostic alarm (logging only, never affects selection)

Alarm kinds: `recut_after_rebuild`, `cut_rate`, `fail_open`.

### pagekeep

- `pagekeep: self-test helpers=y claims=y home=y hygiene=clean engine=later` -- startup self-test
- `pagekeep: engine resolved <module>` -- context_paging engine found
- `pagekeep: cut N->M turns A-B session=S -> <destination>` -- checkpoint written
- `pagekeep: idle: <reason>` -- a coupling is missing; pagekeep will not write
- `pagekeep: slice mismatch` -- safety check failed; checkpoint skipped
- `pagekeep: checkpoint failed (<reason>) ... after N tries` -- gave up after retries (turns still in history)

The format of these lines is a stable contract. New output uses new prefixes and never reuses tokens from existing lines.

## Known limitations

- **Oversized single turn:** the current turn is never paged as a whole. One very large turn (from the main agent or a subagent) can still exceed the model's context window.
- **Process restart:** cut state is persisted to a `.pager-state.json` file alongside the engine (added in 0.2.0). On restart, sessions with prior cuts are restored from disk, including the last-known real/estimate ratio (`ratio_max`). The measurement anchor (`cut_at` — the real `prompt_tokens` of the response that follows the cut) is not usable after restart, so the first post-restart projection falls back to `est × ratio`; an over-window request will still be cut correctly. Each process writes only the sessions it has itself cut, so multiple Hermes processes sharing the same engine directory (e.g. agent + gateway) do not overwrite each other's state. Locking uses a sidecar `.pager-state.json.lock` file (never replaced) for correct mutual exclusion. **POSIX only** (`fcntl`); on non-POSIX platforms persistence is disabled and paging works in-memory.
- **Compress is a no-op:** while this engine is active, Hermes's built-in `/compress` command and `should_compress` are disabled. Paging replaces compaction.
- **Search is stem-match only:** `search_history` uses a simple word-stem matcher, not semantic search. Use one or two distinctive words, not a sentence.
- **Sizing precision:** the kept-tokens prediction after a cut has a median error of ~20% in production. Cuts are conservative (keep under window) but may leave more headroom than intended.
- **Re-cut frequency:** about a third of cuts occur within two turns of the previous cut on the one production deployment. Each cut restarts provider prompt caching from the new cut point.
- **pagekeep slice mismatch after restart:** the first API call after a restart may hit a slice mismatch if the restored cut state doesn't align with the current request. pagekeep retries up to 3 times, then skips. The paged turns are still in the conversation history and accessible via recovery tools; they are just not checkpointed to the provider for that cut.

## Code comments

The `rN` tags in code comments (e.g. `r3a`, `r5`) are internal revision markers from the development history. They are left in place for traceability.

## Attribution

context_paging is ported from [pi-context-paging](https://github.com/rochecompaan/pi-context-paging) by Roché Compaan (MIT). See [NOTICE](NOTICE) for the upstream license.

## License

MIT. See [LICENSE](LICENSE).
