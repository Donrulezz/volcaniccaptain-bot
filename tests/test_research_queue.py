"""Research queueing must not count as research time. No network, no API keys.

Run:  uv run python tests/test_research_queue.py
Three questions want research at once, but only one may run at a time. The
second one fails, which must still free the slot and use the fallback.
"""

import asyncio
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["SENTRY_DSN"] = "https://public@example.invalid/1"

from sentry_sdk.transport import Transport

import tracing
from main import FallTemplateBot2026

WORK = 0.3
spans = []


class CaptureTransport(Transport):
    def capture_envelope(self, envelope):
        for item in envelope.items:
            payload = item.payload.json
            if item.type == "span":
                spans.extend(payload.get("items", []))


async def research(question):
    await asyncio.sleep(WORK)
    if question.id == 2:
        raise RuntimeError("429 RESOURCE_EXHAUSTED (simulated)")
    return f"research {question.id}"


class FakeLlm:
    async def invoke(self, prompt):
        return "fallback"


bot = SimpleNamespace(
    _concurrency_limiter=asyncio.Semaphore(1),
    _run_research_primary=research,
    _get_research_prompt=lambda question, researcher: "prompt",
    get_llm=lambda purpose, kind=None: FakeLlm() if kind == "llm" else "test/model",
)


async def main():
    questions = [SimpleNamespace(id=i, page_url=f"https://example/q/{i}") for i in (1, 2, 3)]
    return await asyncio.wait_for(
        asyncio.gather(*(FallTemplateBot2026.run_research(bot, q) for q in questions)), 10
    )


assert tracing.init_tracing("test_questions", transport=CaptureTransport)
with tracing.run_span("test_questions"):
    results = asyncio.run(main())
tracing.flush()

seconds = lambda name: [round(s["end_timestamp"] - s["start_timestamp"], 2) for s in spans if s.get("name") == name]
work, waits = seconds("execute_tool web_research"), sorted(seconds("wait for research slot"))
print("results:", results)
print("tool seconds:", work, "| wait seconds:", waits)
assert results == ["research 1", "fallback", "research 3"], results
assert not bot._concurrency_limiter.locked(), "the research slot was not released"
assert len(work) == 3 and all(w < WORK * 1.7 for w in work), "tool time includes queueing"
assert waits[0] < 0.1 and waits[2] > WORK * 1.5, "queueing is not visible as its own span"
print("OK")
