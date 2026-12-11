"""Local check of the Sentry span layout. No network, no API keys.

Run:  uv run python tests/test_tracing_local.py
LiteLLM's mock_response stands in for Gemini, and a capturing transport stands
in for sentry.io, so this shows exactly which spans the bot would send.
"""

import asyncio
import json
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["SENTRY_DSN"] = "https://public@example.invalid/1"

import litellm
from forecasting_tools import GeneralLlm
from sentry_sdk.transport import Transport

import tracing

captured = []


class CaptureTransport(Transport):
    def capture_envelope(self, envelope):
        for item in envelope.items:
            payload = item.payload.json if item.payload.json is not None else None
            captured.append((item.type, payload))


USE_GENERAL_LLM = "--raw" not in sys.argv


async def llm(text, answer):
    if USE_GENERAL_LLM:
        # Same path as the bot: GeneralLlm -> _call_litellm -> litellm.acompletion
        return await GeneralLlm(model="gemini/gemini-flash-latest", mock_response=answer).invoke(text)
    r = await litellm.acompletion(model="gemini/gemini-flash-latest", messages=[{"role": "user", "content": text}], mock_response=answer)
    return r.choices[0].message.content


async def fake_question_flow(question, research_fails: bool):
    with tracing.question_span(question) as qspan:
        try:
            with tracing.tool_span("web_research", "search", {"question_url": question.page_url}) as tspan:
                if research_fails:
                    raise RuntimeError("429 RESOURCE_EXHAUSTED (simulated)")
                tracing.record_tool_result(tspan, await llm("research " + question.question_text, "Base rate is low."))
        except RuntimeError:
            with tracing.tool_span("research_fallback", "no web", {}) as fspan:
                tracing.record_tool_result(fspan, await llm("fallback", "No web access. Base rate 10%."))
        for _ in range(2):
            await llm("forecast", "Probability: 12%")
        tracing.record_question_result(qspan, SimpleNamespace(prediction=0.12, price_estimate=0.004, minutes_taken=0.5, errors=[]))


async def main():
    q1 = SimpleNamespace(id_of_question=1, id_of_post=11, question_text="Will X happen?", page_url="https://example/q/11")
    q2 = SimpleNamespace(id_of_question=2, id_of_post=22, question_text="Will Y happen?", page_url="https://example/q/22")
    await asyncio.gather(fake_question_flow(q1, False), fake_question_flow(q2, True))


assert tracing.init_tracing("test_questions", transport=CaptureTransport)
with tracing.run_span("test_questions"):
    asyncio.run(main())
tracing.flush()

spans = []
for kind, payload in captured:
    if not payload:
        continue
    if kind == "span":
        spans.extend(payload.get("items", []))
    elif kind == "transaction":
        spans.append(payload)
by_id = {s.get("span_id"): s for s in spans}
print(f"captured {len(spans)} spans, item types: {sorted({k for k, _ in captured})}")
for s in spans:
    parent = by_id.get(s.get("parent_span_id"), {}).get("name", "-")
    attrs = s.get("attributes", {})
    get = lambda k: (attrs.get(k) or {}).get("value") if isinstance(attrs.get(k), dict) else attrs.get(k)
    print(f"{s.get('name'):42} parent={parent:30} status={s.get('status')} conv={get('gen_ai.conversation.id')} model={get('gen_ai.request.model')}")
names = [s.get("name") for s in spans]
assert names.count("invoke_agent VolcanicCaptain") == 2, names
assert "execute_tool research_fallback" in names, names
chats = [s for s in spans if (s.get("name") or "").startswith("chat")]
assert len(chats) == 6, f"expected 6 chat spans, got {len(chats)}"
if USE_GENERAL_LLM:
    bad = [s for s in chats if by_id.get(s.get("parent_span_id"), {}).get("name", "").startswith("chat")]
    assert not bad, "a chat span is nested under another chat span"
print("OK")
