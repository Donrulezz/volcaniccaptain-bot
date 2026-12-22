"""Optional Sentry Agent Tracing for VolcanicCaptain-bot.

Nothing here runs unless the SENTRY_DSN environment variable is set, so the bot
behaves exactly as before without it.

Trace layout for one bot run:

    forecast run <mode>                       (root span, one per GitHub Actions run)
    └── invoke_agent VolcanicCaptain          (gen_ai.invoke_agent, one per question)
        ├── execute_tool web_research         (gen_ai.execute_tool, research step)
        │   └── chat gemini/...               (gen_ai.chat, created by the LiteLLM integration)
        ├── execute_tool research_fallback    (only when web research failed)
        ├── chat gemini/...                   (one per forecast sample)
        └── chat gemini/...                   (parser calls that turn text into numbers)

Every question gets its own Sentry conversation id, so the Conversations view
shows one replay per question per run.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
from typing import Any, Iterator

logger = logging.getLogger(__name__)

AGENT_NAME = "VolcanicCaptain"
_enabled = False


def _env(name: str, default: str = "") -> str:
    value = os.getenv(name, "")
    return value.strip() if value.strip() else default


def tracing_enabled() -> bool:
    return _enabled


def init_tracing(run_mode: str, transport: Any = None) -> bool:
    """Start Sentry if SENTRY_DSN is set. Returns True when tracing is on.

    `transport` is only for local tests (captures envelopes instead of sending).
    """
    global _enabled
    dsn = _env("SENTRY_DSN")
    if not dsn:
        logger.info("Sentry tracing off (SENTRY_DSN is not set)")
        return False

    import sentry_sdk
    from sentry_sdk.integrations.litellm import LiteLLMIntegration

    options: dict[str, Any] = dict(
        dsn=dsn,
        traces_sample_rate=1.0,
        # Prompts and answers are public Metaculus question text and the bot's
        # own reasoning, so they are recorded to make the traces debuggable.
        data_collection={"gen_ai": {"inputs": True, "outputs": True}},
        integrations=[LiteLLMIntegration()],
        environment=_env("SENTRY_ENVIRONMENT", run_mode),
        release=_env("GITHUB_SHA", "local")[:12],
    )
    if transport is not None:
        options["transport"] = transport
    sentry_sdk.init(**options)
    _isolate_llm_calls()
    sentry_sdk.set_tag("bot.run_mode", run_mode)
    run_id = _env("GITHUB_RUN_ID")
    if run_id:
        sentry_sdk.set_tag("github.run_id", run_id)
    _enabled = True
    logger.info("Sentry tracing on (environment=%s)", options["environment"])
    return True


def _isolate_llm_calls() -> None:
    """Give every LiteLLM call its own forked Sentry scope.

    The LiteLLM integration opens the chat span in LiteLLM's input callback and
    closes it in the success callback. For async calls LiteLLM runs the success
    callback later, in a background task, so without this the chat span stays
    "current" on the caller's scope and the next model call is nested under the
    previous one. A forked scope per call keeps sibling calls as siblings.
    """
    import sentry_sdk
    from forecasting_tools import GeneralLlm

    if getattr(GeneralLlm._call_litellm, "_sentry_isolated", False):
        return
    original = GeneralLlm._call_litellm

    async def _call_litellm_in_own_scope(self: Any, prompt: Any) -> Any:
        with sentry_sdk.new_scope():
            return await original(self, prompt)

    _call_litellm_in_own_scope._sentry_isolated = True  # type: ignore[attr-defined]
    GeneralLlm._call_litellm = _call_litellm_in_own_scope  # type: ignore[method-assign]


def _text_messages(role: str, text: str) -> str:
    return json.dumps([{"role": role, "parts": [{"type": "text", "content": text}]}])


def _mark_error(span: Any, error: BaseException) -> None:
    span.status = "error"
    span.set_attribute("error.type", type(error).__name__)
    span.set_attribute("sentry.status.message", repr(error)[:500])


@contextlib.contextmanager
def run_span(run_mode: str) -> Iterator[Any]:
    """Root span for one bot run. No-op when tracing is off."""
    if not _enabled:
        yield None
        return
    import sentry_sdk

    with sentry_sdk.start_span(
        name=f"forecast run {run_mode}",
        attributes={"sentry.op": "function", "bot.run_mode": run_mode},
    ) as span:
        yield span


@contextlib.contextmanager
def question_span(question: Any) -> Iterator[Any]:
    """One gen_ai.invoke_agent span per Metaculus question."""
    if not _enabled:
        yield None
        return
    import sentry_sdk
    import sentry_sdk.ai

    question_id = getattr(question, "id_of_question", None) or getattr(question, "id_of_post", None)
    question_type = type(question).__name__
    question_text = getattr(question, "question_text", "") or ""
    with sentry_sdk.new_scope():
        conversation = f"q{question_id}-run{_env('GITHUB_RUN_ID', 'local')}"
        sentry_sdk.ai.set_conversation_id(conversation)
        sentry_sdk.set_tag("metaculus.question_type", question_type)
        with sentry_sdk.start_span(
            name=f"invoke_agent {AGENT_NAME}",
            attributes={
                "sentry.op": "gen_ai.invoke_agent",
                "gen_ai.operation.name": "invoke_agent",
                "gen_ai.agent.name": AGENT_NAME,
                "gen_ai.input.messages": _text_messages("user", question_text),
                "metaculus.question.id": str(question_id),
                "metaculus.question.type": question_type,
                "metaculus.question.url": getattr(question, "page_url", "") or "",
            },
        ) as span:
            try:
                yield span
            except Exception as error:
                _mark_error(span, error)
                sentry_sdk.capture_exception(error)
                raise


def record_question_result(span: Any, report: Any) -> None:
    """Attach the final forecast, cost and time to the question span."""
    if span is None:
        return
    prediction = getattr(report, "prediction", None)
    span.set_attribute("gen_ai.output.messages", _text_messages("assistant", str(prediction)[:4000]))
    price = getattr(report, "price_estimate", None)
    if isinstance(price, (int, float)):
        span.set_attribute("forecast.cost_usd_estimate", float(price))
    minutes = getattr(report, "minutes_taken", None)
    if isinstance(minutes, (int, float)):
        span.set_attribute("forecast.minutes", float(minutes))
    errors = getattr(report, "errors", None) or []
    span.set_attribute("forecast.error_count", len(errors))


@contextlib.contextmanager
def tool_span(tool_name: str, description: str, arguments: dict[str, Any]) -> Iterator[Any]:
    """gen_ai.execute_tool span around a research step."""
    if not _enabled:
        yield None
        return
    import sentry_sdk

    with sentry_sdk.start_span(
        name=f"execute_tool {tool_name}",
        attributes={
            "sentry.op": "gen_ai.execute_tool",
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.agent.name": AGENT_NAME,
            "gen_ai.tool.name": tool_name,
            "gen_ai.tool.description": description,
            "gen_ai.tool.call.arguments": json.dumps(arguments),
        },
    ) as span:
        try:
            yield span
        except Exception as error:
            _mark_error(span, error)
            raise


@contextlib.contextmanager
def wait_span(resource: str) -> Iterator[Any]:
    """Time spent queueing for a shared resource, kept apart from the work itself."""
    if not _enabled:
        yield None
        return
    import sentry_sdk

    with sentry_sdk.start_span(
        name=f"wait for {resource}", attributes={"sentry.op": "queue.wait"}
    ) as span:
        yield span


def record_tool_result(span: Any, result: str) -> None:
    if span is None:
        return
    span.set_attribute("gen_ai.tool.call.result", json.dumps(result[:4000]))
    span.set_attribute("research.chars", len(result))


async def drain() -> None:
    """Let LiteLLM finish its background success callbacks for this question.

    They close the chat spans. LiteLLM runs them in a queue on the event loop,
    so the last model call before the loop closes otherwise loses its span.
    Never raises and never waits more than 5 seconds.
    """
    if not _enabled:
        return
    import asyncio

    try:
        from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

        await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=5)
    except Exception as error:
        logger.debug("LiteLLM callback drain skipped: %r", error)


def flush() -> None:
    if _enabled:
        import sentry_sdk

        sentry_sdk.flush(timeout=10)
