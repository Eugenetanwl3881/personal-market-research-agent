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

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatGeneration, LLMResult


_ACTIVE_RUN: ContextVar["TelemetryRun | None"] = ContextVar(
    "market_research_telemetry_run",
    default=None,
)

_TRUNCATED_FINISH_REASONS = {"length", "max_tokens", "token_limit"}
_REDACTED = "[redacted]"
_SENSITIVE_KEYS = {
    "question",
    "prompt",
    "content",
    "excerpt",
    "final_answer",
    "news",
    "context",
    "tool_messages",
    "messages",
    "article",
    "raw_content",
    "input",
    "inputs",
    "output",
    "outputs",
    "query",
    "response",
    "text",
}
_SAFE_STRING_KEYS = {
    "ticker",
    "tickers",
    "currency",
    "source",
    "publisher",
    "price_type",
    "price_timestamp",
    "trading_date",
    "retrieved_at",
    "freshness_status",
    "freshness_note",
    "news_status",
    "outcome",
    "finish_reason",
    "model",
    "name",
    "type",
    "status",
}


def _mask_message(message: BaseMessage) -> BaseMessage | dict[str, Any]:
    """Copy a LangChain message without its prompt or tool-result content."""
    if not _content_masking_enabled():
        return message
    updates: dict[str, Any] = {
        "content": _REDACTED,
        "additional_kwargs": {},
    }
    if hasattr(message, "tool_calls"):
        updates["tool_calls"] = []
    if hasattr(message, "invalid_tool_calls"):
        updates["invalid_tool_calls"] = []
    try:
        return message.model_copy(update=updates)
    except AttributeError:
        return {"type": getattr(message, "type", "message"), "content": _REDACTED}


def _mask_value(value: Any, *, key: str | None = None) -> Any:
    """Recursively redact content-bearing callback payloads.

    Safe scalar metadata such as tickers, counts, timestamps, and statuses is
    retained. Unknown strings are redacted by default.
    """
    if not _content_masking_enabled():
        return value

    normalized_key = key.lower() if isinstance(key, str) else None
    if normalized_key in _SENSITIVE_KEYS:
        return _REDACTED
    if isinstance(value, BaseMessage):
        return _mask_message(value)
    if isinstance(value, Document):
        return {
            "page_content": _REDACTED,
            "metadata": _mask_value(value.metadata, key="metadata"),
        }
    if isinstance(value, dict):
        return {str(item_key): _mask_value(item_value, key=str(item_key))
                for item_key, item_value in value.items()}
    if isinstance(value, (list, tuple)):
        masked = [_mask_value(item, key=normalized_key) for item in value]
        return type(value)(masked) if isinstance(value, tuple) else masked
    if isinstance(value, str):
        return value if normalized_key in _SAFE_STRING_KEYS else _REDACTED
    return value


def _mask_messages(messages: list[list[BaseMessage]]) -> list[list[BaseMessage | dict[str, Any]]]:
    if not _content_masking_enabled():
        return messages
    return [[_mask_message(message) for message in group] for group in messages]


def _mask_llm_result(response: LLMResult) -> LLMResult:
    """Preserve usage/model metadata while removing generated text."""
    if not _content_masking_enabled():
        return response
    generations = []
    for group in response.generations:
        masked_group = []
        for generation in group:
            updates = {"text": _REDACTED}
            if isinstance(generation, ChatGeneration):
                updates["message"] = _mask_message(generation.message)
            try:
                masked_group.append(generation.model_copy(update=updates))
            except AttributeError:
                masked_group.append(generation)
        generations.append(masked_group)
    return response.model_copy(update={"generations": generations})


def _masked_callback_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    return {key: _mask_value(value, key=key) for key, value in kwargs.items()}


def _content_masking_enabled() -> bool:
    value = os.getenv("LANGFUSE_MASK_CONTENT", "false").strip().lower()
    return value in {"1", "true", "yes", "on"}


def _build_masked_callback_handler(callback_handler: type) -> type:
    """Create a Langfuse callback that redacts payloads at export time."""
    class MaskedCallbackHandler(callback_handler):
        def on_chain_start(self, serialized, inputs, *, run_id, parent_run_id=None,
                           tags=None, metadata=None, **kwargs):
            return super().on_chain_start(
                serialized,
                _mask_value(inputs, key="inputs"),
                run_id=run_id,
                parent_run_id=parent_run_id,
                tags=tags,
                metadata=_mask_value(metadata, key="metadata"),
                **_masked_callback_kwargs(kwargs),
            )

        def on_chain_end(self, outputs, *, run_id, parent_run_id=None, **kwargs):
            return super().on_chain_end(
                _mask_value(outputs, key="outputs"),
                run_id=run_id,
                parent_run_id=parent_run_id,
                **_masked_callback_kwargs(kwargs),
            )

        def on_chat_model_start(self, serialized, messages, *, run_id,
                                parent_run_id=None, tags=None, metadata=None, **kwargs):
            return super().on_chat_model_start(
                serialized,
                _mask_messages(messages),
                run_id=run_id,
                parent_run_id=parent_run_id,
                tags=tags,
                metadata=_mask_value(metadata, key="metadata"),
                **_masked_callback_kwargs(kwargs),
            )

        def on_llm_start(self, serialized, prompts, *, run_id, parent_run_id=None,
                         tags=None, metadata=None, **kwargs):
            return super().on_llm_start(
                serialized,
                [_REDACTED if _content_masking_enabled() else prompt for prompt in prompts],
                run_id=run_id,
                parent_run_id=parent_run_id,
                tags=tags,
                metadata=_mask_value(metadata, key="metadata"),
                **_masked_callback_kwargs(kwargs),
            )

        def on_llm_end(self, response, *, run_id, parent_run_id=None, **kwargs):
            return super().on_llm_end(
                _mask_llm_result(response),
                run_id=run_id,
                parent_run_id=parent_run_id,
                **_masked_callback_kwargs(kwargs),
            )

        def on_tool_start(self, serialized, input_str, *, run_id, parent_run_id=None,
                          tags=None, metadata=None, **kwargs):
            return super().on_tool_start(
                serialized,
                _REDACTED if _content_masking_enabled() else input_str,
                run_id=run_id,
                parent_run_id=parent_run_id,
                tags=tags,
                metadata=_mask_value(metadata, key="metadata"),
                **_masked_callback_kwargs(kwargs),
            )

        def on_tool_end(self, output, *, run_id, parent_run_id=None, **kwargs):
            return super().on_tool_end(
                _mask_value(output, key="output"),
                run_id=run_id,
                parent_run_id=parent_run_id,
                **_masked_callback_kwargs(kwargs),
            )

        def on_retriever_start(self, serialized, query, *, run_id, parent_run_id=None,
                               tags=None, metadata=None, **kwargs):
            return super().on_retriever_start(
                serialized,
                _REDACTED if _content_masking_enabled() else query,
                run_id=run_id,
                parent_run_id=parent_run_id,
                tags=tags,
                metadata=_mask_value(metadata, key="metadata"),
                **_masked_callback_kwargs(kwargs),
            )

        def on_retriever_end(self, documents, *, run_id, parent_run_id=None, **kwargs):
            return super().on_retriever_end(
                [_mask_value(document) for document in documents],
                run_id=run_id,
                parent_run_id=parent_run_id,
                **_masked_callback_kwargs(kwargs),
            )

        def on_custom_event(self, name, data, *, run_id, tags=None, metadata=None, **kwargs):
            return super().on_custom_event(
                name,
                _mask_value(data),
                run_id=run_id,
                tags=tags,
                metadata=_mask_value(metadata, key="metadata"),
                **_masked_callback_kwargs(kwargs),
            )

    MaskedCallbackHandler.__name__ = "MaskedCallbackHandler"
    return MaskedCallbackHandler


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

    return get_client, _build_masked_callback_handler(CallbackHandler)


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
