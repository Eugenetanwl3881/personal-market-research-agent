"""Optional Langfuse tracing for one complete research request.

Tracing is deliberately opt-in. Importing this module never imports Langfuse or
contacts a telemetry service, which keeps normal local runs and tests offline.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar, Token
import os
import sys
from time import perf_counter
from typing import Any, Iterator


_ACTIVE_RUN: ContextVar["TelemetryRun | None"] = ContextVar(
    "market_research_telemetry_run",
    default=None,
)

_TRUNCATED_FINISH_REASONS = {"length", "max_tokens", "token_limit"}


def classify_root_outcome(
    state: dict[str, Any],
    *,
    answer_truncated: bool = False,
) -> str:
    """Classify the user-visible result for the root research observation.

    A request can complete with an incomplete data set, so an error does not
    automatically mean that the whole request failed. Evidence plus an error
    is ``partial``; an error without a usable answer/evidence is ``failed``.
    """
    if state.get("intent") == "refused":
        return "refused"

    if not state.get("final_answer"):
        return "failed"

    has_evidence = any((
        state.get("quote"),
        state.get("news"),
        state.get("context"),
        state.get("calculation"),
        state.get("news_status") == "no_results",
        state.get("context_status") == "no_results",
    ))
    if state.get("errors") or answer_truncated:
        return "partial" if has_evidence else "failed"

    return "success"


class _NullObservation:
    """No-op observation returned when tracing is disabled or unavailable."""

    def update(self, **_: Any) -> None:
        return None


def _enabled_from_environment() -> bool:
    value = os.getenv("LANGFUSE_TRACING_ENABLED", "false").strip().lower()
    return value in {"1", "true", "yes", "on"}


def _load_langfuse() -> tuple[Any, Any]:
    """Load Langfuse only when a user explicitly enables tracing."""
    from langfuse import get_client
    from langfuse.langchain import CallbackHandler

    return get_client, CallbackHandler


class TelemetryRun:
    """Own the root observation and callback handler for one CLI question."""

    def __init__(self, question: str) -> None:
        self._submitted_at = perf_counter()
        self._first_answer_recorded = False
        self._answer_truncated = False
        self.question_length = len(question)
        self.enabled = _enabled_from_environment()
        self.warning: str | None = None
        self._client: Any | None = None
        self._handler: Any | None = None
        self._root: Any | None = None
        self._root_context: Any | None = None
        self._token: Token[TelemetryRun | None] | None = None
        self._result_output: dict[str, Any] | None = None

    def __enter__(self) -> "TelemetryRun":
        if not self.enabled:
            return self

        if not os.getenv("LANGFUSE_PUBLIC_KEY") or not os.getenv("LANGFUSE_SECRET_KEY"):
            self._disable(
                "Langfuse tracing is enabled but LANGFUSE_PUBLIC_KEY or "
                "LANGFUSE_SECRET_KEY is missing. Continuing without tracing."
            )
            return self

        try:
            get_client, callback_handler = _load_langfuse()
            self._client = get_client()
            self._handler = callback_handler()
            self._root_context = self._client.start_as_current_observation(
                as_type="span",
                name="market_research",
                input={"question_length": self.question_length},
                metadata={
                    "application": "market-research-assistant",
                    "framework": "langgraph",
                },
            )
            self._root = self._root_context.__enter__()
            self._token = _ACTIVE_RUN.set(self)
        except Exception as exc:
            self._disable(
                f"Langfuse could not be initialized ({type(exc).__name__}). "
                "Continuing without tracing."
            )
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        if not self.enabled:
            return None

        try:
            if self._root is not None:
                output = self._result_output or {}
                output = {
                    **output,
                    "outcome": "failed" if exc_type else output.get("outcome", "failed"),
                }
                self._safe_root_update(
                    output=output,
                )
        finally:
            if self._root_context is not None:
                try:
                    self._root_context.__exit__(exc_type, exc, traceback)
                except Exception:
                    # Telemetry must never hide or replace an application error.
                    pass
            if self._token is not None:
                _ACTIVE_RUN.reset(self._token)
            if self._client is not None:
                try:
                    # A CLI process can exit before Langfuse's batch worker sends
                    # its final events, so flush once at the end of the request.
                    self._client.flush()
                except Exception:
                    pass
        return None

    def _disable(self, warning: str) -> None:
        self.enabled = False
        self.warning = warning
        self._client = None
        self._handler = None
        self._root = None
        self._root_context = None

    def graph_config(self) -> dict[str, Any]:
        """Return the LangGraph config that enables nested callback tracing."""
        if not self.enabled or self._handler is None:
            return {}
        return {
            "callbacks": [self._handler],
            "run_name": "market_research",
        }

    def record_result(self, state: dict[str, Any]) -> None:
        """Attach safe aggregate outcome metadata without storing answer text."""
        if not self.enabled or self._root is None:
            return
        error_count = len(state.get("errors", []))
        self._result_output = {
            "outcome": classify_root_outcome(
                state,
                answer_truncated=self._answer_truncated,
            ),
            "answer_truncated": self._answer_truncated,
            "news_status": state.get("news_status", "unknown"),
            "step_count": len(state.get("steps", [])),
            "error_count": error_count,
            "quote_count": len(state.get("quote", {})),
            "news_count": len(state.get("news", [])),
        }
        self._safe_root_update(output=self._result_output)

    def record_first_answer_text(self, text: str) -> None:
        """Measure CLI question acceptance to first answer body, once per run.

        Progress events and heading-only sections do not end the wait. Streamed
        model text and deterministic answers both count. No text is exported.
        """
        if not self.enabled or self._root is None or self._first_answer_recorded:
            return
        if not any(line.strip() and not line.lstrip().startswith("#")
                   for line in text.splitlines()):
            return
        milliseconds = (perf_counter() - self._submitted_at) * 1000
        self._first_answer_recorded = True
        self._safe_root_update(
            metadata={"time_to_first_answer_text_ms": round(milliseconds, 2)}
        )

    def record_completion(self, section: str, finish_reason: str) -> None:
        """Keep provider completion reasons visible at the request level."""
        if not self.enabled or self._root is None:
            return
        if finish_reason in _TRUNCATED_FINISH_REASONS:
            self._answer_truncated = True
        self._safe_root_update(
            metadata={
                f"finish_reason_{section}": finish_reason,
                "answer_truncated": self._answer_truncated,
            }
        )

    def _safe_root_update(self, **kwargs: Any) -> None:
        try:
            self._root.update(**kwargs)
        except Exception:
            pass


@contextmanager
def telemetry_span(name: str, *, metadata: dict[str, Any] | None = None) -> Iterator[Any]:
    """Create a nested span when an active Langfuse run is available.

    The helper is intentionally fail-safe: a tracing SDK failure does not make
    Yahoo, Tavily, RAG, or the CLI fail.
    """
    run = _ACTIVE_RUN.get()
    if run is None or not run.enabled or run._client is None:
        yield _NullObservation()
        return

    try:
        context = run._client.start_as_current_observation(
            as_type="span",
            name=name,
            metadata=metadata or {},
        )
        observation = context.__enter__()
    except Exception:
        yield _NullObservation()
        return

    try:
        yield observation
    except BaseException:
        try:
            context.__exit__(*sys.exc_info())
        except Exception:
            pass
        raise
    else:
        try:
            context.__exit__(None, None, None)
        except Exception:
            pass


def record_model_completion(section: str, finish_reason: str) -> None:
    """Record a model finish reason on the current request if available."""
    run = _ACTIVE_RUN.get()
    if run is not None:
        run.record_completion(section, finish_reason)
