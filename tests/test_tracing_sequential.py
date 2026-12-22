"""Regression test for two span bugs. No network, no API keys.

Run:  uv run python tests/test_tracing_sequential.py            (both fixes on, must pass)
      uv run python tests/test_tracing_sequential.py --no-fix   (shows the broken trace)

One question, four model calls in a row, and then the event loop closes. This
is how the bot runs (one question at a time). test_tracing_local.py runs two
questions at once, and that hides both bugs.
  1. A chat span was nested under the previous chat span.
  2. The last chat span of the run was lost.
"""

import asyncio
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["SENTRY_DSN"] = "https://public@example.invalid/1"

from forecasting_tools import GeneralLlm
from sentry_sdk.transport import Transport

import tracing

FIX = "--no-fix" not in sys.argv
CALLS = 4
spans = []


class CaptureTransport(Transport):
    def capture_envelope(self, envelope):
        for item in envelope.items:
            if item.type == "span":
                spans.extend(item.payload.json["items"])


async def main():
    question = SimpleNamespace(id_of_question=1, question_text="Will X happen?", page_url="https://example/q/1")
    with tracing.question_span(question):
        for n in range(CALLS):
            await GeneralLlm(model="gemini/gemini-flash-latest", mock_response="12%").invoke(f"sample {n}")
        if FIX:
            await tracing.drain()


if not FIX:
    tracing._isolate_llm_calls = lambda: None
assert tracing.init_tracing("test_questions", transport=CaptureTransport)
with tracing.run_span("test_questions"):
    asyncio.run(main())
tracing.flush()

by_id = {s["span_id"]: s for s in spans}


def show(span_id, depth=0):
    for s in spans:
        if s.get("parent_span_id") == span_id:
            print("  " * depth + s["name"])
            show(s["span_id"], depth + 1)


root = next(s for s in spans if s["name"].startswith("forecast run"))
print(root["name"])
show(root["span_id"], 1)
chats = [s for s in spans if s["name"].startswith("chat")]
nested = [s for s in chats if by_id.get(s.get("parent_span_id"), {}).get("name", "").startswith("chat")]
print(f"chat spans: {len(chats)} of {CALLS}; nested under another chat: {len(nested)}")
if FIX:
    assert len(chats) == CALLS, "a chat span was lost"
    assert not nested, "a chat span is nested under another chat span"
    print("OK")
