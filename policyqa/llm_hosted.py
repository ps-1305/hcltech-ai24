"""Hosted LLM through an OpenAI-compatible chat API (Groq by default), plus a fallback wrapper.

Same `parse()` as the local LLM, so the pipeline does not know which one answers:
    parse(system=, messages=, output_format=<Pydantic class>, ...) -> (parsed_or_None, record, raw)

The model is asked for one JSON object (JSON mode); the reply is then checked against
the Pydantic schema, and re-sampled up to `retries` times if it does not fit. Rate
limits (429) and brief server errors are retried with a wait. If the hosted call
fails for any reason, FallbackLLM answers with the local model instead.
"""
from __future__ import annotations

import asyncio
import json
import time

import httpx

from policyqa.config import GROQ_API_KEY, GROQ_BASE_URL, GROQ_MODEL

RETRY_CODES = {429, 500, 502, 503, 504}


class HostedLLM:
    def __init__(self, model: str = GROQ_MODEL, api_key: str = GROQ_API_KEY, base_url: str = GROQ_BASE_URL,
                 max_tokens: int = 1500, timeout: float = 60.0, client: httpx.AsyncClient | None = None):
        if not api_key and client is None:
            raise ValueError("GROQ_API_KEY is not set")
        self.model, self.base_url, self.max_tokens = model, base_url.rstrip("/"), max_tokens
        self.client = client or httpx.AsyncClient(timeout=timeout, headers={"Authorization": f"Bearer {api_key}"})

    async def _chat(self, payload: dict) -> dict:
        r = None
        for delay in (3, 8, 15, 25, None):                   # wait and retry on rate limits (free tier: 8000 tokens/min)
            r = await self.client.post(f"{self.base_url}/chat/completions", json=payload)
            if r.status_code not in RETRY_CODES:
                r.raise_for_status()
                return r.json()
            if delay is None:
                break
            try:
                wait = float(r.headers.get("retry-after") or delay)
            except ValueError:
                wait = delay
            await asyncio.sleep(min(wait + 0.5, 30))
        r.raise_for_status()
        return r.json()

    def _payload(self, system: str, messages: list, output_format, effort, max_tokens, temperature: float) -> dict:
        schema = json.dumps(output_format.model_json_schema())
        sys = f"{system}\n\nReply with ONE JSON object only, matching this JSON schema:\n{schema}"
        payload = {"model": self.model,
                   "messages": [{"role": "system", "content": sys}] + [
                       {"role": m["role"], "content": m["content"]} for m in messages],
                   "response_format": {"type": "json_object"}, "temperature": temperature,
                   "max_completion_tokens": max_tokens or self.max_tokens}
        if "gpt-oss" in self.model:                          # reasoning model: keep the reasoning short
            payload["reasoning_effort"] = "low" if effort == "low" else "medium"
        return payload

    async def parse(self, *, system: str, messages: list, output_format, effort: str | None = None,
                    max_tokens: int | None = None, tag: str = "", retries: int = 2):
        t0, usage_in, usage_out, parsed, data = time.time(), 0, 0, None, {}
        for attempt in range(retries + 1):
            payload = self._payload(system, messages, output_format, effort, max_tokens,
                                    temperature=0.0 if attempt == 0 else 0.3)
            try:
                data = await self._chat(payload)
            except httpx.HTTPStatusError as e:
                if e.response.status_code != 400 or "response_format" not in payload:
                    raise
                payload.pop("response_format")               # this model has no JSON mode: rely on the prompt
                data = await self._chat(payload)
            usage = data.get("usage") or {}
            usage_in += usage.get("prompt_tokens", 0) or 0
            usage_out += usage.get("completion_tokens", 0) or 0
            try:
                parsed = output_format.model_validate_json(data["choices"][0]["message"]["content"])
                break
            except Exception:
                parsed = None
        record = {"tag": tag, "model": self.model, "stop_reason": "end_turn", "input_tokens": usage_in,
                  "output_tokens": usage_out, "cache_read": 0, "cache_write": 0, "fallback": False,
                  "cost_usd": 0.0, "seconds": round(time.time() - t0, 2), "attempts": attempt + 1}
        return parsed, record, data


class FallbackLLM:
    """Try the hosted model; on any error (network, key, quota) answer with the local one."""

    def __init__(self, primary, secondary):
        self.primary, self.secondary = primary, secondary
        self.model = primary.model
        self.last_error = ""

    async def parse(self, **kw):
        try:
            self.model = self.primary.model
            return await self.primary.parse(**kw)
        except Exception as e:                               # noqa: BLE001 - any failure falls back
            self.last_error = f"{type(e).__name__}: {e}"
            self.model = self.secondary.model
            return await self.secondary.parse(**kw)
