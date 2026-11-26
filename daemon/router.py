"""Async HTTP client router for Ollama and OpenAI-compatible online LLM APIs."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Optional

import httpx

from daemon.config import PushOSConfig


class LLMBackendError(Exception):
    """Raised when the configured LLM backend fails or is misconfigured."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass
class NormalizedToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ChatTurnResult:
    content: str
    tool_calls: list[NormalizedToolCall] = field(default_factory=list)
    backend: str = "ollama"
    model: str = ""
    raw_message: dict[str, Any] = field(default_factory=dict)


@dataclass
class StreamChunk:
    kind: str  # "delta" | "turn_end"
    text: str = ""
    turn_result: Optional[ChatTurnResult] = None


def _parse_tool_arguments(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        text = raw_args.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
            return parsed if isinstance(parsed, dict) else {"value": parsed}
        except json.JSONDecodeError:
            return {}
    return {}


def _build_online_url(base_url: str, suffix: str) -> str:
    clean = base_url.rstrip("/")
    if clean.endswith(suffix):
        return clean
    return f"{clean}{suffix}"


def _build_online_headers(config: PushOSConfig) -> dict[str, str]:
    if not config.online_api_key:
        raise LLMBackendError(
            "Online backend is selected, but no API key is configured.",
            status_code=400,
        )
    return {
        "Authorization": f"Bearer {config.online_api_key}",
        "Content-Type": "application/json",
    }


def _supports_tools_retry(status_code: int, body_text: str) -> bool:
    lowered = body_text.lower()
    return status_code in (400, 422) and ("tool" in lowered or "function" in lowered)


class LLMRouter:
    """Routes health checks, model listings, and chat turns to Ollama or Online APIs."""

    def __init__(self, client: Optional[httpx.AsyncClient] = None) -> None:
        self._external_client = client
        self._owned_client: Optional[httpx.AsyncClient] = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._external_client is not None:
            return self._external_client
        if self._owned_client is None or self._owned_client.is_closed:
            self._owned_client = httpx.AsyncClient()
        return self._owned_client

    async def close(self) -> None:
        if self._owned_client is not None and not self._owned_client.is_closed:
            await self._owned_client.aclose()
            self._owned_client = None

    async def check_ollama_health(self, config: PushOSConfig) -> dict[str, Any]:
        """Check whether the local Ollama systemd service is reachable."""
        client = await self._get_client()
        url = f"{config.ollama_base_url}/api/tags"
        try:
            resp = await client.get(url, timeout=2.5)
            resp.raise_for_status()
            data = resp.json()
            models = data.get("models", [])
            return {
                "reachable": True,
                "url": config.ollama_base_url,
                "model_count": len(models),
            }
        except (httpx.HTTPError, ValueError) as exc:
            return {
                "reachable": False,
                "url": config.ollama_base_url,
                "error": str(exc),
            }

    async def list_models(self, config: PushOSConfig) -> dict[str, Any]:
        """List locally pulled Ollama models and configured/discovered online models."""
        client = await self._get_client()

        ollama_models: list[dict[str, Any]] = []
        ollama_reachable = False
        ollama_error: Optional[str] = None

        try:
            resp = await client.get(f"{config.ollama_base_url}/api/tags", timeout=4.0)
            resp.raise_for_status()
            ollama_reachable = True
            for item in resp.json().get("models", []):
                details = item.get("details") or {}
                ollama_models.append(
                    {
                        "name": item.get("name"),
                        "size_bytes": item.get("size"),
                        "modified_at": item.get("modified_at"),
                        "parameter_size": details.get("parameter_size"),
                        "quantization_level": details.get("quantization_level"),
                        "family": details.get("family"),
                    }
                )
        except (httpx.HTTPError, ValueError) as exc:
            ollama_error = str(exc)

        online_names: list[str] = []
        seen: set[str] = set()
        for candidate in config.online_models:
            if candidate and candidate not in seen:
                seen.add(candidate)
                online_names.append(candidate)

        if config.backend == "online" and config.active_model not in seen:
            seen.add(config.active_model)
            online_names.append(config.active_model)

        # Best-effort discovery from OpenAI-compatible /models when an API key exists.
        if config.online_api_key:
            try:
                models_url = _build_online_url(config.online_api_base_url, "/models")
                resp = await client.get(
                    models_url,
                    headers=_build_online_headers(config),
                    timeout=4.0,
                )
                if resp.status_code == 200:
                    payload = resp.json()
                    for item in payload.get("data", []):
                        model_id = item.get("id")
                        if isinstance(model_id, str) and model_id not in seen:
                            seen.add(model_id)
                            online_names.append(model_id)
            except (httpx.HTTPError, ValueError, LLMBackendError):
                pass

        return {
            "active_backend": config.backend,
            "active_model": config.active_model,
            "ollama_reachable": ollama_reachable,
            "ollama_error": ollama_error,
            "ollama_models": ollama_models,
            "online_models": [{"name": name} for name in online_names],
        }

    async def chat_turn(
        self,
        config: PushOSConfig,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]] = None,
    ) -> ChatTurnResult:
        """Execute a single non-streaming chat completion turn."""
        if config.backend == "ollama":
            return await self._ollama_chat_turn(config, messages, tools)
        return await self._online_chat_turn(config, messages, tools)

    async def stream_chat_turn(
        self,
        config: PushOSConfig,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]] = None,
    ) -> AsyncIterator[StreamChunk]:
        """Stream a single chat completion turn, emitting delta chunks and final turn_end."""
        if config.backend == "ollama":
            async for chunk in self._ollama_stream_turn(config, messages, tools):
                yield chunk
        else:
            async for chunk in self._online_stream_turn(config, messages, tools):
                yield chunk

    # ------------------------------------------------------------------
    # Ollama implementation (/api/chat)
    # ------------------------------------------------------------------

    async def _ollama_chat_turn(
        self,
        config: PushOSConfig,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]],
    ) -> ChatTurnResult:
        client = await self._get_client()
        url = f"{config.ollama_base_url}/api/chat"
        payload: dict[str, Any] = {
            "model": config.active_model,
            "messages": messages,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools

        try:
            resp = await client.post(url, json=payload, timeout=config.request_timeout_seconds)
            if tools and _supports_tools_retry(resp.status_code, resp.text):
                payload.pop("tools", None)
                resp = await client.post(url, json=payload, timeout=config.request_timeout_seconds)
            resp.raise_for_status()
            data = resp.json()
        except httpx.ConnectError as exc:
            raise LLMBackendError(
                f"Cannot connect to Ollama at {config.ollama_base_url}. Is ollama.service running?",
                status_code=503,
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise LLMBackendError(
                f"Ollama error ({exc.response.status_code}): {exc.response.text}",
                status_code=502,
            ) from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise LLMBackendError(f"Ollama request failed: {exc}", status_code=502) from exc

        msg = data.get("message") or {}
        content = msg.get("content") or ""
        tool_calls = self._parse_ollama_tool_calls(msg.get("tool_calls") or [])
        return ChatTurnResult(
            content=content,
            tool_calls=tool_calls,
            backend="ollama",
            model=config.active_model,
            raw_message=msg,
        )

    async def _ollama_stream_turn(
        self,
        config: PushOSConfig,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]],
    ) -> AsyncIterator[StreamChunk]:
        client = await self._get_client()
        url = f"{config.ollama_base_url}/api/chat"
        payload: dict[str, Any] = {
            "model": config.active_model,
            "messages": messages,
            "stream": True,
        }
        if tools:
            payload["tools"] = tools

        for attempt in range(2):
            accumulated_content: list[str] = []
            raw_tool_calls: list[dict[str, Any]] = []
            try:
                async with client.stream(
                    "POST",
                    url,
                    json=payload,
                    timeout=config.request_timeout_seconds,
                ) as resp:
                    if resp.status_code >= 400:
                        body = (await resp.aread()).decode("utf-8", errors="replace")
                        if attempt == 0 and tools and _supports_tools_retry(resp.status_code, body):
                            payload.pop("tools", None)
                            continue
                        raise LLMBackendError(
                            f"Ollama error ({resp.status_code}): {body}",
                            status_code=502,
                        )

                    async for line in resp.aiter_lines():
                        if not line.strip():
                            continue
                        chunk = json.loads(line)
                        msg = chunk.get("message") or {}
                        delta = msg.get("content") or ""
                        if delta:
                            accumulated_content.append(delta)
                            yield StreamChunk(kind="delta", text=delta)
                        if msg.get("tool_calls"):
                            raw_tool_calls.extend(msg["tool_calls"])
                        if chunk.get("done"):
                            break

                full_text = "".join(accumulated_content)
                parsed_calls = self._parse_ollama_tool_calls(raw_tool_calls)
                raw_msg: dict[str, Any] = {"role": "assistant", "content": full_text}
                if raw_tool_calls:
                    raw_msg["tool_calls"] = raw_tool_calls
                yield StreamChunk(
                    kind="turn_end",
                    turn_result=ChatTurnResult(
                        content=full_text,
                        tool_calls=parsed_calls,
                        backend="ollama",
                        model=config.active_model,
                        raw_message=raw_msg,
                    ),
                )
                return
            except httpx.ConnectError as exc:
                raise LLMBackendError(
                    f"Cannot connect to Ollama at {config.ollama_base_url}. Is ollama.service running?",
                    status_code=503,
                ) from exc
            except LLMBackendError:
                raise
            except (httpx.HTTPError, ValueError) as exc:
                raise LLMBackendError(f"Ollama streaming failed: {exc}", status_code=502) from exc

    @staticmethod
    def _parse_ollama_tool_calls(raw_calls: list[dict[str, Any]]) -> list[NormalizedToolCall]:
        parsed: list[NormalizedToolCall] = []
        for idx, tc in enumerate(raw_calls):
            fn = tc.get("function") or {}
            name = fn.get("name")
            if not name:
                continue
            parsed.append(
                NormalizedToolCall(
                    id=tc.get("id") or f"call_{idx}",
                    name=name,
                    arguments=_parse_tool_arguments(fn.get("arguments")),
                )
            )
        return parsed

    # ------------------------------------------------------------------
    # Online OpenAI-compatible implementation (/chat/completions)
    # ------------------------------------------------------------------

    @staticmethod
    def _to_openai_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Ensure tool-result messages include tool_call_id for OpenAI-compatible APIs."""
        converted: list[dict[str, Any]] = []
        for msg in messages:
            copy = dict(msg)
            if copy.get("role") == "tool" and "tool_call_id" not in copy:
                copy["tool_call_id"] = copy.get("name", "call_0")
            converted.append(copy)
        return converted

    async def _online_chat_turn(
        self,
        config: PushOSConfig,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]],
    ) -> ChatTurnResult:
        client = await self._get_client()
        url = _build_online_url(config.online_api_base_url, "/chat/completions")
        headers = _build_online_headers(config)
        payload: dict[str, Any] = {
            "model": config.active_model,
            "messages": self._to_openai_messages(messages),
            "stream": False,
        }
        if tools:
            payload["tools"] = tools

        try:
            resp = await client.post(
                url,
                headers=headers,
                json=payload,
                timeout=config.request_timeout_seconds,
            )
            if tools and _supports_tools_retry(resp.status_code, resp.text):
                payload.pop("tools", None)
                resp = await client.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=config.request_timeout_seconds,
                )
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPStatusError as exc:
            raise LLMBackendError(
                f"Online API error ({exc.response.status_code}): {exc.response.text}",
                status_code=502,
            ) from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise LLMBackendError(f"Online API request failed: {exc}", status_code=502) from exc

        choices = data.get("choices") or []
        if not choices:
            raise LLMBackendError("Online API returned empty choices.", status_code=502)
        msg = choices[0].get("message") or {}
        content = msg.get("content") or ""
        tool_calls = self._parse_openai_tool_calls(msg.get("tool_calls") or [])
        return ChatTurnResult(
            content=content,
            tool_calls=tool_calls,
            backend="online",
            model=config.active_model,
            raw_message=msg,
        )

    async def _online_stream_turn(
        self,
        config: PushOSConfig,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]],
    ) -> AsyncIterator[StreamChunk]:
        client = await self._get_client()
        url = _build_online_url(config.online_api_base_url, "/chat/completions")
        headers = _build_online_headers(config)
        payload: dict[str, Any] = {
            "model": config.active_model,
            "messages": self._to_openai_messages(messages),
            "stream": True,
        }
        if tools:
            payload["tools"] = tools

        for attempt in range(2):
            accumulated_content: list[str] = []
            tool_accum: dict[int, dict[str, Any]] = {}
            try:
                async with client.stream(
                    "POST",
                    url,
                    headers=headers,
                    json=payload,
                    timeout=config.request_timeout_seconds,
                ) as resp:
                    if resp.status_code >= 400:
                        body = (await resp.aread()).decode("utf-8", errors="replace")
                        if attempt == 0 and tools and _supports_tools_retry(resp.status_code, body):
                            payload.pop("tools", None)
                            continue
                        raise LLMBackendError(
                            f"Online API error ({resp.status_code}): {body}",
                            status_code=502,
                        )

                    async for line in resp.aiter_lines():
                        stripped = line.strip()
                        if not stripped or not stripped.startswith("data:"):
                            continue
                        data_str = stripped[5:].strip()
                        if data_str == "[DONE]":
                            break
                        chunk = json.loads(data_str)
                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}
                        text_part = delta.get("content") or ""
                        if text_part:
                            accumulated_content.append(text_part)
                            yield StreamChunk(kind="delta", text=text_part)
                        for tc_delta in delta.get("tool_calls") or []:
                            idx = int(tc_delta.get("index", 0))
                            entry = tool_accum.setdefault(
                                idx,
                                {
                                    "id": tc_delta.get("id") or f"call_{idx}",
                                    "type": "function",
                                    "function": {"name": "", "arguments": ""},
                                },
                            )
                            if tc_delta.get("id"):
                                entry["id"] = tc_delta["id"]
                            fn_delta = tc_delta.get("function") or {}
                            if fn_delta.get("name"):
                                entry["function"]["name"] += fn_delta["name"]
                            if fn_delta.get("arguments"):
                                entry["function"]["arguments"] += fn_delta["arguments"]

                ordered_raw_calls = [tool_accum[k] for k in sorted(tool_accum)]
                parsed_calls = self._parse_openai_tool_calls(ordered_raw_calls)
                full_text = "".join(accumulated_content)
                raw_msg: dict[str, Any] = {"role": "assistant", "content": full_text}
                if ordered_raw_calls:
                    raw_msg["tool_calls"] = ordered_raw_calls
                yield StreamChunk(
                    kind="turn_end",
                    turn_result=ChatTurnResult(
                        content=full_text,
                        tool_calls=parsed_calls,
                        backend="online",
                        model=config.active_model,
                        raw_message=raw_msg,
                    ),
                )
                return
            except LLMBackendError:
                raise
            except (httpx.HTTPError, ValueError) as exc:
                raise LLMBackendError(f"Online API streaming failed: {exc}", status_code=502) from exc

    @staticmethod
    def _parse_openai_tool_calls(raw_calls: list[dict[str, Any]]) -> list[NormalizedToolCall]:
        parsed: list[NormalizedToolCall] = []
        for idx, tc in enumerate(raw_calls):
            fn = tc.get("function") or {}
            name = fn.get("name")
            if not name:
                continue
            parsed.append(
                NormalizedToolCall(
                    id=tc.get("id") or f"call_{idx}",
                    name=name,
                    arguments=_parse_tool_arguments(fn.get("arguments")),
                )
            )
        return parsed
