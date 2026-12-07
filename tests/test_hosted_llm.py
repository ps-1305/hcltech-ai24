"""Hosted LLM client tests with a mocked HTTP server: no key, no network."""
from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from policyqa.answer.schema import Draft
from policyqa.llm_hosted import FallbackLLM, HostedLLM

GOOD = {"answer": "Within 14 days [1].", "citations": [{"evidence_id": "d:p1:s0:c0", "quote": "within 14 days"}],
        "version_note": "", "conflicts": [], "insufficient_evidence": False, "missing": ""}


def reply(content, status=200, headers=None):
    body = {"choices": [{"message": {"content": content if isinstance(content, str) else json.dumps(content)}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20}}
    return httpx.Response(status, json=body if status == 200 else {"error": "x"}, headers=headers)


def llm_with(handler, **kw) -> HostedLLM:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return HostedLLM(model=kw.pop("model", "openai/gpt-oss-120b"), client=client, **kw)


def run(llm, **kw):
    return asyncio.run(llm.parse(system="sys", messages=[{"role": "user", "content": "q"}], output_format=Draft, **kw))


def test_parse_success_sends_schema_and_json_mode():
    seen = {}

    def handler(req):
        seen.update(json.loads(req.content))
        return reply(GOOD)

    parsed, rec, _ = run(llm_with(handler), effort="low", tag="t")
    assert parsed.answer.startswith("Within 14 days") and parsed.citations[0].evidence_id == "d:p1:s0:c0"
    assert seen["response_format"] == {"type": "json_object"} and seen["reasoning_effort"] == "low"
    assert "evidence_id" in seen["messages"][0]["content"]          # schema is in the system message
    assert rec["input_tokens"] == 100 and rec["output_tokens"] == 20


def test_bad_json_is_resampled_then_gives_up():
    calls = []

    def handler(req):
        calls.append(1)
        return reply("not json at all")

    parsed, rec, _ = run(llm_with(handler), retries=2)
    assert parsed is None and len(calls) == 3 and rec["attempts"] == 3


def test_rate_limit_is_retried(monkeypatch):
    async def no_sleep(_):
        return None

    monkeypatch.setattr(asyncio, "sleep", no_sleep)
    state = {"n": 0}

    def handler(req):
        state["n"] += 1
        return reply("", 429, {"retry-after": "1"}) if state["n"] < 3 else reply(GOOD)

    parsed, _, _ = run(llm_with(handler))
    assert parsed is not None and state["n"] == 3


def test_model_without_json_mode_retries_without_it():
    seen = []

    def handler(req):
        body = json.loads(req.content)
        seen.append("response_format" in body)
        return reply("", 400) if "response_format" in body else reply(GOOD)

    parsed, _, _ = run(llm_with(handler, model="some-other-model"))
    assert parsed is not None and seen == [True, False]


def test_missing_key_is_rejected():
    with pytest.raises(ValueError):
        HostedLLM(api_key="")


def test_fallback_uses_local_when_hosted_fails():
    class Broken:
        model = "hosted"

        async def parse(self, **kw):
            raise httpx.ConnectError("no network")

    class Local:
        model = "local"

        async def parse(self, **kw):
            return "ok", {}, {}

    llm = FallbackLLM(Broken(), Local())
    assert asyncio.run(llm.parse()) == ("ok", {}, {}) and llm.model == "local" and "ConnectError" in llm.last_error
