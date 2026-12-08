"""context_paging: a standalone context engine plugin for Hermes Agent."""
from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def register(ctx: Any) -> None:
    if not callable(getattr(ctx, "register_context_engine", None)):
        logger.warning("context_paging: this Hermes has no register_context_engine; nothing registered")
        return
    from .engine import ContextPagingEngine, load_settings, settings_line
    # Hermes's context-engine collector has no get_config; the engine then reads
    # plugins.entries.context_paging.settings from the config Hermes loads. The settings line is mandatory.
    s, source, reason = load_settings(getattr(ctx, "get_config", None))
    engine = ContextPagingEngine(s)
    logger.info(settings_line(s, source, reason))
    ctx.register_context_engine(engine)   # some Hermes paths return None on success; no verdict from the return
    logger.info("context_paging: engine handed to Hermes (proof of use = 'context_paging:' lines on over-window turns)")


__all__ = ["register"]
