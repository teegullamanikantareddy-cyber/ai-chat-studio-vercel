"""Vercel-ready FastAPI backend for AI Chat Studio.

Features:
- Multi-provider LLM support (Groq, Google Gemini, OpenAI) via OpenAI-compatible SDK
- Auto-detects provider from API key prefix (gsk_..., AIza..., sk-...)
- Secure env var authentication (never exposes keys to the frontend)
- Conversation memory (system / user / assistant) + sliding-window trimming
- Real-time SSE token streaming for instant replies
- Structured JSON mode validated with Pydantic
- Robust error handling + automatic HTTP 404 model fallback
- Token usage & estimated USD cost tracking
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Generator
from dataclasses import dataclass
from typing import Any, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    OpenAI,
    RateLimitError,
)
from pydantic import BaseModel, Field, ValidationError

load_dotenv()

app = FastAPI(title="AI Chat Studio API")


# ---------------------------------------------------------------------------
# Provider & Model Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelConfig:
    input_cost_per_1m: float
    output_cost_per_1m: float
    note: str = ""


@dataclass(frozen=True)
class ProviderConfig:
    key_name: str
    display_name: str
    env_var: str
    base_url: str | None
    key_url: str
    supports_stream_usage: bool
    models: dict[str, ModelConfig]


PROVIDERS: dict[str, ProviderConfig] = {
    "groq": ProviderConfig(
        key_name="groq",
        display_name="Groq (Fastest Free)",
        env_var="GROQ_API_KEY",
        base_url="https://api.groq.com/openai/v1",
        key_url="https://console.groq.com/keys",
        supports_stream_usage=True,
        models={
            "openai/gpt-oss-20b": ModelConfig(0.075, 0.30, "Ultra-fast free-tier model"),
            "openai/gpt-oss-120b": ModelConfig(0.15, 0.60, "Stronger reasoning"),
            "llama-3.3-70b-versatile": ModelConfig(0.59, 0.79, "Meta Llama 3.3 70B"),
            "llama-3.1-8b-instant": ModelConfig(0.05, 0.08, "Ultra-fast Llama 8B"),
        },
    ),
    "gemini": ProviderConfig(
        key_name="gemini",
        display_name="Google Gemini (Free)",
        env_var="GEMINI_API_KEY",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        key_url="https://aistudio.google.com/apikey",
        supports_stream_usage=False,
        models={
            "gemini-3.8-flash": ModelConfig(0.30, 2.50, "Recommended Gemini Flash"),
            "gemini-3.5-flash-lite": ModelConfig(0.10, 0.40, "Fast & lowest cost"),
        },
    ),
    "openai": ProviderConfig(
        key_name="openai",
        display_name="OpenAI",
        env_var="OPENAI_API_KEY",
        base_url=None,
        key_url="https://platform.openai.com/api-keys",
        supports_stream_usage=True,
        models={
            "gpt-5.4-mini": ModelConfig(0.40, 1.60, "Balanced speed & reasoning"),
            "gpt-4o-mini": ModelConfig(0.15, 0.60, "Legacy low-cost model"),
        },
    ),
}

DEFAULT_SYSTEM = (
    "You are a helpful, clear, and concise AI assistant. "
    "Provide accurate explanations and practical examples when useful."
)

STRUCTURED_ADDENDUM = (
    "\n\nRespond ONLY with a valid JSON object matching this exact schema "
    "(no markdown fences, no extra prose):\n"
    "{\n"
    '  "summary": "one-sentence TL;DR",\n'
    '  "answer": "clear detailed answer",\n'
    '  "key_points": ["point 1", "point 2"],\n'
    '  "follow_up_questions": ["question 1", "question 2"],\n'
    '  "confidence": "high" | "medium" | "low"\n'
    "}"
)


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------

class StructuredReply(BaseModel):
    summary: str = Field(..., description="One-sentence TL;DR.")
    answer: str = Field(..., description="Main answer in Markdown.")
    key_points: list[str] = Field(default_factory=list)
    follow_up_questions: list[str] = Field(default_factory=list)
    confidence: Literal["low", "medium", "high"] = Field(default="high")


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    provider: str = "groq"
    model: str = ""
    api_key: str = ""
    system_instruction: str = DEFAULT_SYSTEM
    messages: list[ChatMessage]
    temperature: float = Field(default=0.7, ge=0.0, le=1.5)
    max_tokens: int = Field(default=512, ge=64, le=2048)
    max_history_messages: int = Field(default=12, ge=2, le=30)
    structured_mode: bool = False
    demo_mode: bool = False
    stream: bool = True


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def detect_key_provider(api_key: str) -> str | None:
    key = api_key.strip()
    if key.startswith("gsk_"):
        return "groq"
    if key.startswith("AIza"):
        return "gemini"
    if key.startswith("sk-"):
        return "openai"
    return None


def get_env_key(provider_key: str) -> str:
    env_var = PROVIDERS[provider_key].env_var
    val = os.getenv(env_var, "").strip()
    if val and not val.startswith("your_"):
        return val
    return ""


def estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4) if text else 0


def estimate_cost_usd(provider_key: str, model_name: str, p_tok: int, c_tok: int) -> float:
    cfg = PROVIDERS[provider_key].models.get(model_name)
    if not cfg:
        return 0.0
    return (p_tok / 1_000_000) * cfg.input_cost_per_1m + (c_tok / 1_000_000) * cfg.output_cost_per_1m


def make_client(provider_key: str, api_key: str, timeout: float = 25.0) -> OpenAI:
    provider = PROVIDERS[provider_key]
    kwargs: dict[str, Any] = {"api_key": api_key, "timeout": timeout, "max_retries": 1}
    if provider.base_url:
        kwargs["base_url"] = provider.base_url
    return OpenAI(**kwargs)


def list_live_models(provider_key: str, api_key: str) -> list[str]:
    provider = PROVIDERS[provider_key]
    client = make_client(provider_key, api_key, timeout=8.0)
    skip = (
        "embedding", "embed", "tts", "whisper", "audio", "transcribe",
        "image", "imagen", "veo", "moderation", "guard", "safeguard",
        "aqa", "sora", "realtime", "compound", "playai", "orpheus",
    )
    found: list[str] = []
    for item in getattr(client.models.list(), "data", []):
        raw_id = str(getattr(item, "id", "")).strip()
        if not raw_id:
            continue
        cleaned = raw_id.removeprefix("models/")
        low = cleaned.lower()
        if any(tok in low for tok in skip):
            continue
        if provider_key == "gemini" and not low.startswith("gemini"):
            continue
        if provider_key == "openai" and not low.startswith(("gpt", "o1", "o3", "o4")):
            continue
        if cleaned not in found:
            found.append(cleaned)
    preferred = [m for m in provider.models if m in found]
    others = sorted(m for m in found if m not in preferred)
    return (preferred + others) or list(provider.models.keys())


def build_messages(
    system_instruction: str,
    history: list[ChatMessage],
    max_history: int,
    structured_mode: bool,
) -> list[dict[str, str]]:
    sys_text = (system_instruction or "").strip() or DEFAULT_SYSTEM
    if structured_mode:
        sys_text += STRUCTURED_ADDENDUM
    msgs = [{"role": "system", "content": sys_text}]
    for item in history[-max_history:]:
        if item.content.strip():
            msgs.append({"role": item.role, "content": item.content.strip()})
    return msgs


def parse_structured(raw: str) -> StructuredReply | None:
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        s, e = text.find("{"), text.rfind("}")
        if s == -1 or e <= s:
            return None
        try:
            data = json.loads(text[s : e + 1])
        except json.JSONDecodeError:
            return None
    if not isinstance(data, dict):
        return None
    try:
        return StructuredReply.model_validate(data)
    except ValidationError:
        return None


def format_error(provider: ProviderConfig, model_name: str, exc: Exception) -> str:
    if isinstance(exc, AuthenticationError):
        return f"Authentication failed for {provider.display_name}. Check your {provider.env_var}."
    if isinstance(exc, RateLimitError):
        return f"Rate limit reached for {provider.display_name}. Wait a moment and retry."
    if isinstance(exc, APITimeoutError):
        return f"Request to {provider.display_name} timed out. Please try again."
    if isinstance(exc, APIConnectionError):
        return f"Could not connect to {provider.display_name}."
    if isinstance(exc, APIStatusError):
        detail = getattr(exc, "message", "") or ""
        return f"{provider.display_name} HTTP {exc.status_code} ({model_name}): {detail}"
    return f"Unexpected error: {exc}"


def create_with_fallback(
    client: OpenAI,
    provider_key: str,
    api_key: str,
    kwargs: dict[str, Any],
    structured_mode: bool,
) -> tuple[Any, str]:
    tried = str(kwargs["model"])
    try:
        return client.chat.completions.create(**kwargs), tried
    except BadRequestError as exc:
        err = str(exc).lower()
        if structured_mode and "response_format" in err:
            kwargs.pop("response_format", None)
            return client.chat.completions.create(**kwargs), tried
        if "max_tokens" in err and "max_completion_tokens" in err:
            kwargs["max_completion_tokens"] = kwargs.pop("max_tokens")
            return client.chat.completions.create(**kwargs), tried
        if "stream_options" in err:
            kwargs.pop("stream_options", None)
            return client.chat.completions.create(**kwargs), tried
        raise
    except APIStatusError as exc:
        if exc.status_code == 404:
            live = list_live_models(provider_key, api_key)
            fallback = next((m for m in live if m != tried), None)
            if fallback:
                kwargs["model"] = fallback
                return client.chat.completions.create(**kwargs), fallback
        raise


def sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload)}\n\n"


# ---------------------------------------------------------------------------
# Routes (works under both /api/chat and rewritten /api/*)
# ---------------------------------------------------------------------------

@app.get("/api/chat")
@app.get("/api/status")
def status() -> dict[str, Any]:
    configured = {k: bool(get_env_key(k)) for k in PROVIDERS}
    default_provider = next((k for k, ok in configured.items() if ok), "groq")
    return {
        "status": "ok",
        "configured_providers": configured,
        "default_provider": default_provider,
        "providers": {
            k: {
                "display_name": p.display_name,
                "env_var": p.env_var,
                "key_url": p.key_url,
                "models": list(p.models.keys()),
            }
            for k, p in PROVIDERS.items()
        },
    }


@app.post("/api/chat")
def chat(req: ChatRequest, request: Request):
    if not req.messages or not req.messages[-1].content.strip():
        return JSONResponse({"error": "Please enter a non-empty message."}, status_code=400)

    override_key = req.api_key.strip()
    detected = detect_key_provider(override_key) if override_key else None
    provider_key = detected or (req.provider if req.provider in PROVIDERS else "groq")
    provider = PROVIDERS[provider_key]
    api_key = override_key or get_env_key(provider_key)
    model_name = req.model.strip() or next(iter(provider.models))
    if detected and detected != req.provider and req.model not in provider.models:
        model_name = next(iter(provider.models))

    last_user_msg = req.messages[-1].content.strip()

    # Demo Mode fallback (works without any API key)
    if req.demo_mode or not api_key:
        is_auto_demo = not api_key and not req.demo_mode
        if req.structured_mode:
            s = StructuredReply(
                summary=f"Demo preview response for: {last_user_msg[:70]}",
                answer=(
                    "You're viewing **Demo Mode**. Add a free **Groq** (`gsk_...`) or "
                    "**Google Gemini** (`AIza...`) key in the sidebar (or in Vercel "
                    "Environment Variables) for live, instant AI replies!"
                ),
                key_points=[
                    "Groq delivers ultra-fast streaming responses on a free tier.",
                    "Structured JSON mode validates every reply with Pydantic.",
                    "No API key is stored on the server when pasted in the sidebar.",
                ],
                follow_up_questions=[
                    "How do I add GROQ_API_KEY in Vercel?",
                    "How does streaming reduce perceived delay?",
                ],
                confidence="high",
            )
            content = s.model_dump_json(indent=2)
            p_tok, c_tok = estimate_tokens(last_user_msg) + 20, estimate_tokens(content)
            return {
                "content": content,
                "structured": s.model_dump(),
                "meta": {
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                    "total_tokens": p_tok + c_tok,
                    "cost_usd": 0.0,
                    "model_used": "demo",
                    "provider_used": provider.display_name,
                    "estimated": True,
                    "is_demo": True,
                    "notice": "No API key configured — showing Demo Mode." if is_auto_demo else "",
                },
            }

        demo_text = (
            f"**[Demo Mode]** I received: *\"{last_user_msg}\"*\n\n"
            "For **instant live replies**, get a free **Groq API key** at "
            "`console.groq.com/keys`, paste it in the sidebar, or set `GROQ_API_KEY` "
            "in Vercel → Project Settings → Environment Variables."
        )
        p_tok, c_tok = estimate_tokens(last_user_msg) + 20, estimate_tokens(demo_text)
        meta = {
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "total_tokens": p_tok + c_tok,
            "cost_usd": 0.0,
            "model_used": "demo",
            "provider_used": provider.display_name,
            "estimated": True,
            "is_demo": True,
            "notice": "No API key configured — showing Demo Mode." if is_auto_demo else "",
        }
        if req.stream:
            def demo_stream() -> Generator[str, None, None]:
                for word in demo_text.split(" "):
                    yield sse({"delta": word + " "})
                yield sse({"done": True, "meta": meta})
            return StreamingResponse(demo_stream(), media_type="text/event-stream")
        return {"content": demo_text, "structured": None, "meta": meta}

    # Live LLM call
    messages = build_messages(
        req.system_instruction,
        req.messages,
        req.max_history_messages,
        req.structured_mode,
    )
    client = make_client(provider_key, api_key)

    # Structured JSON Mode (non-streaming so Pydantic can validate full JSON)
    if req.structured_mode:
        kwargs: dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "temperature": req.temperature,
            "max_tokens": req.max_tokens,
            "response_format": {"type": "json_object"},
        }
        try:
            completion, model_used = create_with_fallback(
                client, provider_key, api_key, kwargs, structured_mode=True
            )
        except Exception as exc:
            return JSONResponse({"error": format_error(provider, model_name, exc)}, status_code=502)

        raw = (completion.choices[0].message.content or "").strip() if completion.choices else ""
        if not raw:
            return JSONResponse({"error": "Model returned empty text. Try raising max_tokens."}, status_code=502)

        usage = getattr(completion, "usage", None)
        if usage and getattr(usage, "total_tokens", None):
            p_tok, c_tok, t_tok, est = int(usage.prompt_tokens or 0), int(usage.completion_tokens or 0), int(usage.total_tokens), False
        else:
            p_tok = estimate_tokens(" ".join(m["content"] for m in messages))
            c_tok = estimate_tokens(raw)
            t_tok, est = p_tok + c_tok, True

        parsed = parse_structured(raw)
        return {
            "content": parsed.model_dump_json(indent=2) if parsed else raw,
            "structured": parsed.model_dump() if parsed else None,
            "meta": {
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "total_tokens": t_tok,
                "cost_usd": estimate_cost_usd(provider_key, model_used, p_tok, c_tok),
                "model_used": model_used,
                "provider_used": provider.display_name,
                "estimated": est,
                "is_demo": False,
            },
        }

    # Instant Streaming Mode (SSE)
    kwargs = {
        "model": model_name,
        "messages": messages,
        "temperature": req.temperature,
        "max_tokens": req.max_tokens,
        "stream": True,
    }
    if provider.supports_stream_usage:
        kwargs["stream_options"] = {"include_usage": True}

    try:
        stream_resp, model_used = create_with_fallback(
            client, provider_key, api_key, kwargs, structured_mode=False
        )
    except Exception as exc:
        return JSONResponse({"error": format_error(provider, model_name, exc)}, status_code=502)

    def event_gen() -> Generator[str, None, None]:
        chunks: list[str] = []
        usage_obj = None
        try:
            for event in stream_resp:
                if getattr(event, "usage", None) is not None:
                    usage_obj = event.usage
                choices = getattr(event, "choices", None)
                if not choices:
                    continue
                delta = getattr(choices[0], "delta", None)
                piece = getattr(delta, "content", None) if delta else None
                if piece:
                    chunks.append(piece)
                    yield sse({"delta": piece})
        except Exception as exc:
            yield sse({"error": format_error(provider, model_used, exc)})
            return

        full = "".join(chunks).strip()
        if usage_obj and getattr(usage_obj, "total_tokens", None):
            p_tok, c_tok, t_tok, est = int(usage_obj.prompt_tokens or 0), int(usage_obj.completion_tokens or 0), int(usage_obj.total_tokens), False
        else:
            p_tok = estimate_tokens(" ".join(m["content"] for m in messages))
            c_tok = estimate_tokens(full)
            t_tok, est = p_tok + c_tok, True

        yield sse(
            {
                "done": True,
                "meta": {
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                    "total_tokens": t_tok,
                    "cost_usd": estimate_cost_usd(provider_key, model_used, p_tok, c_tok),
                    "model_used": model_used,
                    "provider_used": provider.display_name,
                    "estimated": est,
                    "is_demo": False,
                },
            }
        )

    return StreamingResponse(event_gen(), media_type="text/event-stream")
