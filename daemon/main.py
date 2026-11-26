"""PushOS AI Daemon — FastAPI application and HTTP API."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from daemon import __version__
from daemon.config import ConfigManager, ConfigPublicView, ConfigUpdate
from daemon.router import LLMBackendError, LLMRouter
from daemon.tools import (
    TOOL_REGISTRY,
    ActionManager,
    PendingAction,
    execute_tool_call,
    get_openai_tools,
    tool_get_system_stats,
)

logger = logging.getLogger("pushos.ai")

MAX_TOOL_ROUNDS = 4
SESSION_TTL_SECONDS = 1800  # 30-minute idle TTL
MAX_SESSION_MESSAGES = 8
TOOL_OUTPUT_HISTORY_MAX_CHARS = 500


class TerminalContext(BaseModel):
    """Execution and shell context sent by CLI/UI clients."""

    model_config = ConfigDict(extra="allow")

    cwd: Optional[str] = None
    user: Optional[str] = None
    home: Optional[str] = None
    last_command: Optional[str] = None
    last_exit_code: Optional[int] = None
    display: Optional[str] = None
    wayland_display: Optional[str] = None
    xdg_runtime_dir: Optional[str] = None
    dbus_session_bus_address: Optional[str] = None


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    prompt: Optional[str] = None
    messages: Optional[list[ChatMessage]] = None
    stream: bool = False
    use_tools: bool = True
    session_id: Optional[str] = None
    terminal_context: Optional[TerminalContext] = None


class ChatResponse(BaseModel):
    response: str
    backend: str
    model: str
    session_id: Optional[str] = None
    tool_events: list[dict[str, Any]] = Field(default_factory=list)
    pending_action: Optional[PendingAction] = None


class ActionConfirmRequest(BaseModel):
    approved: bool


@dataclass
class _SessionRecord:
    messages: list[dict[str, Any]] = field(default_factory=list)
    last_active: float = field(default_factory=time.time)


def _truncate_tool_message(msg: dict[str, Any], max_chars: int = TOOL_OUTPUT_HISTORY_MAX_CHARS) -> dict[str, Any]:
    """Return a copy of a message with tool output content bounded for memory efficiency."""
    copy = dict(msg)
    if copy.get("role") == "tool":
        content = copy.get("content")
        if isinstance(content, str) and len(content) > max_chars:
            copy["content"] = content[: max_chars - 15] + "...[truncated]"
    return copy


class SessionManager:
    """In-memory per-terminal conversation memory with idle TTL and sliding window."""

    def __init__(
        self,
        ttl_seconds: int = SESSION_TTL_SECONDS,
        max_messages: int = MAX_SESSION_MESSAGES,
    ) -> None:
        self._ttl_seconds = ttl_seconds
        self._max_messages = max_messages
        self._sessions: dict[str, _SessionRecord] = {}
        self._lock = asyncio.Lock()

    def _prune_expired_locked(self, now: float) -> None:
        expired_ids = [
            sid
            for sid, rec in self._sessions.items()
            if (now - rec.last_active) > self._ttl_seconds
        ]
        for sid in expired_ids:
            del self._sessions[sid]

    def _trim_window(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        truncated = [_truncate_tool_message(m) for m in messages]
        window = truncated[-self._max_messages :]
        # Never start a sliding window with an orphaned tool-result message.
        while window and window[0].get("role") == "tool":
            window.pop(0)
        return window

    async def get_history(self, session_id: Optional[str]) -> list[dict[str, Any]]:
        if not session_id:
            return []
        async with self._lock:
            now = time.time()
            self._prune_expired_locked(now)
            rec = self._sessions.get(session_id)
            if rec is None:
                return []
            rec.last_active = now
            return [dict(m) for m in rec.messages]

    async def append_messages(self, session_id: Optional[str], new_messages: list[dict[str, Any]]) -> None:
        if not session_id or not new_messages:
            return
        async with self._lock:
            now = time.time()
            self._prune_expired_locked(now)
            rec = self._sessions.setdefault(session_id, _SessionRecord(last_active=now))
            rec.messages = self._trim_window(rec.messages + new_messages)
            rec.last_active = now

    async def clear(self, session_id: str) -> bool:
        async with self._lock:
            now = time.time()
            self._prune_expired_locked(now)
            return self._sessions.pop(session_id, None) is not None


def _build_system_prompt(
    base_prompt: str,
    terminal_context: Optional[dict[str, Any]],
) -> str:
    if not terminal_context:
        return base_prompt

    lines: list[str] = []
    if terminal_context.get("user"):
        lines.append(f"- User: {terminal_context['user']}")
    if terminal_context.get("home"):
        lines.append(f"- User Home ($HOME): {terminal_context['home']}")
    if terminal_context.get("cwd"):
        lines.append(f"- Current Working Directory (cwd): {terminal_context['cwd']}")
    if terminal_context.get("last_command"):
        exit_code = terminal_context.get("last_exit_code")
        code_str = f" (exit code: {exit_code})" if exit_code is not None else ""
        lines.append(f"- Previous Terminal Command: `{terminal_context['last_command']}`{code_str}")
    if terminal_context.get("last_hook_output"):
        lines.append(f"- Recent Shell Context: {terminal_context['last_hook_output']}")

    if not lines:
        return base_prompt

    return (
        f"{base_prompt}\n\n"
        "Active Terminal Context (always use the user's Home/cwd below instead of /root or ~ when resolving paths):\n"
        + "\n".join(lines)
    )


def _extract_incoming_messages(request: ChatRequest) -> list[dict[str, Any]]:
    if request.messages:
        return [{"role": item.role, "content": item.content} for item in request.messages]
    if request.prompt and request.prompt.strip():
        return [{"role": "user", "content": request.prompt.strip()}]
    raise HTTPException(
        status_code=422,
        detail="Either 'prompt' or non-empty 'messages' must be provided.",
    )


def _format_sse(event: dict[str, Any]) -> str:
    return f"data: {json.dumps(event)}\n\n"


def create_app(
    config_manager: Optional[ConfigManager] = None,
    llm_router: Optional[LLMRouter] = None,
    action_manager: Optional[ActionManager] = None,
    session_manager: Optional[SessionManager] = None,
) -> FastAPI:
    """Create and wire the FastAPI application (supports dependency injection for tests)."""
    cfg_mgr = config_manager or ConfigManager()
    router = llm_router or LLMRouter()
    actions = action_manager or ActionManager()
    sessions = session_manager or SessionManager()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield
        await router.close()

    app = FastAPI(
        title="PushOS AI Daemon",
        version=__version__,
        description="Native OS-level AI service layer for PushOS.",
        lifespan=lifespan,
    )
    app.state.config_manager = cfg_mgr
    app.state.llm_router = router
    app.state.action_manager = actions
    app.state.session_manager = sessions

    @app.get("/health")
    async def get_health() -> dict[str, Any]:
        config = cfg_mgr.load()
        ollama_status = await router.check_ollama_health(config)
        stats = tool_get_system_stats()
        return {
            "status": "ok",
            "version": __version__,
            "backend": config.backend,
            "active_model": config.active_model,
            "ollama": ollama_status,
            "system": {
                "cpu_percent": stats["cpu_percent"],
                "ram": stats["ram"],
                "uptime_seconds": stats["uptime_seconds"],
            },
        }

    @app.get("/config", response_model=ConfigPublicView)
    async def get_config() -> ConfigPublicView:
        config = cfg_mgr.load()
        return ConfigPublicView.from_config(config, cfg_mgr.path)

    @app.post("/config", response_model=ConfigPublicView)
    async def update_config(payload: ConfigUpdate) -> ConfigPublicView:
        raw_patch = payload.model_dump(exclude_unset=True, by_alias=False)
        updated = cfg_mgr.update(raw_patch)
        return ConfigPublicView.from_config(updated, cfg_mgr.path)

    @app.get("/models")
    async def get_models() -> dict[str, Any]:
        config = cfg_mgr.load()
        return await router.list_models(config)

    @app.get("/tools")
    async def list_tools() -> dict[str, Any]:
        return {
            "tools": [
                {
                    "name": spec.name,
                    "description": spec.description,
                    "risk": spec.risk.value,
                    "parameters": spec.parameters,
                }
                for spec in TOOL_REGISTRY.values()
            ]
        }

    @app.delete("/sessions/{session_id}")
    async def delete_session(session_id: str) -> dict[str, Any]:
        deleted = await sessions.clear(session_id)
        return {"deleted": deleted, "session_id": session_id}

    @app.get("/actions/pending")
    async def list_pending_actions() -> dict[str, Any]:
        pending = await actions.list_pending()
        return {"pending_actions": [item.model_dump() for item in pending]}

    @app.post("/actions/{action_id}/confirm")
    async def confirm_action(action_id: str, body: ActionConfirmRequest) -> dict[str, Any]:
        resolved = await actions.resolve(action_id, approved=body.approved)
        if resolved is None:
            raise HTTPException(status_code=404, detail=f"Action '{action_id}' not found.")

        if resolved.session_id:
            res_summary = ""
            if resolved.result:
                stdout = (resolved.result.get("stdout") or "").strip()
                stderr = (resolved.result.get("stderr") or "").strip()
                launched = resolved.result.get("launched")
                if launched:
                    res_summary = f" Launched `{launched}`."
                elif stdout:
                    res_summary = f" Output: {stdout[:300]}"
                elif stderr:
                    res_summary = f" Error output: {stderr[:300]}"
            await sessions.append_messages(
                resolved.session_id,
                [
                    {
                        "role": "user",
                        "content": f"[Confirmation response for `{resolved.command_preview}`: {'approved' if body.approved else 'rejected'}]",
                    },
                    {
                        "role": "assistant",
                        "content": f"Action `{resolved.command_preview}` status: {resolved.status}.{res_summary}",
                    },
                ],
            )
        return {"action": resolved.model_dump()}

    @app.post("/chat")
    async def chat(request: ChatRequest) -> Any:
        config = cfg_mgr.load()
        term_ctx = request.terminal_context.model_dump(exclude_none=True) if request.terminal_context else None
        effective_system = _build_system_prompt(config.system_prompt, term_ctx)
        history = await sessions.get_history(request.session_id)
        incoming = _extract_incoming_messages(request)

        conversation: list[dict[str, Any]] = []
        if effective_system:
            conversation.append({"role": "system", "content": effective_system})
        conversation.extend(history)
        turn_start_idx = len(conversation)
        conversation.extend(incoming)

        tools = get_openai_tools() if request.use_tools else None

        if request.stream:
            return StreamingResponse(
                _stream_chat_events(
                    config=config,
                    conversation=conversation,
                    turn_start_idx=turn_start_idx,
                    incoming=incoming,
                    tools=tools,
                    router=router,
                    actions=actions,
                    sessions=sessions,
                    session_id=request.session_id,
                    terminal_context=term_ctx,
                ),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                },
            )

        tool_events: list[dict[str, Any]] = []
        last_content = ""

        try:
            for _round in range(MAX_TOOL_ROUNDS):
                turn = await router.chat_turn(config, conversation, tools=tools)
                last_content = turn.content

                if not turn.tool_calls:
                    conversation.append({"role": "assistant", "content": turn.content})
                    await sessions.append_messages(request.session_id, conversation[turn_start_idx:])
                    return ChatResponse(
                        response=turn.content,
                        backend=turn.backend,
                        model=turn.model,
                        session_id=request.session_id,
                        tool_events=tool_events,
                    )

                conversation.append(turn.raw_message)

                for call in turn.tool_calls:
                    outcome = await execute_tool_call(
                        call.name,
                        call.arguments,
                        actions,
                        terminal_context=term_ctx,
                        session_id=request.session_id,
                    )

                    if outcome.status == "confirmation_required" and outcome.pending_action:
                        pending = outcome.pending_action
                        tool_events.append(
                            {
                                "tool": call.name,
                                "status": "confirmation_required",
                                "action_id": pending.action_id,
                            }
                        )
                        prompt_text = (
                            turn.content.strip()
                            or f"Confirmation required: {pending.summary} (`{pending.command_preview}`)"
                        )
                        # Persist clean user + assistant summary (no dangling unfulfilled tool_calls).
                        await sessions.append_messages(
                            request.session_id,
                            incoming
                            + [
                                {
                                    "role": "assistant",
                                    "content": f"Requested confirmation to {pending.summary}: `{pending.command_preview}`",
                                }
                            ],
                        )
                        return ChatResponse(
                            response=prompt_text,
                            backend=turn.backend,
                            model=turn.model,
                            session_id=request.session_id,
                            tool_events=tool_events,
                            pending_action=pending,
                        )

                    tool_payload = (
                        outcome.result
                        if outcome.status == "executed"
                        else {"error": outcome.error or "Tool execution failed."}
                    )
                    tool_events.append(
                        {
                            "tool": call.name,
                            "status": outcome.status,
                            "result": tool_payload,
                        }
                    )
                    conversation.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.id,
                            "name": call.name,
                            "content": json.dumps(tool_payload),
                        }
                    )

            # Final synthesis turn without tools if max tool rounds were reached.
            final_turn = await router.chat_turn(config, conversation, tools=None)
            final_text = final_turn.content or last_content
            conversation.append({"role": "assistant", "content": final_text})
            await sessions.append_messages(request.session_id, conversation[turn_start_idx:])
            return ChatResponse(
                response=final_text,
                backend=final_turn.backend,
                model=final_turn.model,
                session_id=request.session_id,
                tool_events=tool_events,
            )
        except LLMBackendError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    return app


async def _stream_chat_events(
    config: Any,
    conversation: list[dict[str, Any]],
    turn_start_idx: int,
    incoming: list[dict[str, Any]],
    tools: Optional[list[dict[str, Any]]],
    router: LLMRouter,
    actions: ActionManager,
    sessions: SessionManager,
    session_id: Optional[str],
    terminal_context: Optional[dict[str, Any]],
) -> AsyncIterator[str]:
    """Stream SSE events across read-only tool rounds and confirmation boundaries."""
    try:
        for round_idx in range(MAX_TOOL_ROUNDS):
            active_tools = tools if round_idx < MAX_TOOL_ROUNDS - 1 else None
            turn_result = None

            async for chunk in router.stream_chat_turn(config, conversation, tools=active_tools):
                if chunk.kind == "delta" and chunk.text:
                    yield _format_sse({"type": "delta", "content": chunk.text})
                elif chunk.kind == "turn_end":
                    turn_result = chunk.turn_result

            if turn_result is None or not turn_result.tool_calls:
                final_text = turn_result.content if turn_result else ""
                conversation.append({"role": "assistant", "content": final_text})
                await sessions.append_messages(session_id, conversation[turn_start_idx:])
                yield _format_sse(
                    {
                        "type": "done",
                        "backend": config.backend,
                        "model": config.active_model,
                        "session_id": session_id,
                    }
                )
                return

            conversation.append(turn_result.raw_message)

            for call in turn_result.tool_calls:
                outcome = await execute_tool_call(
                    call.name,
                    call.arguments,
                    actions,
                    terminal_context=terminal_context,
                    session_id=session_id,
                )

                if outcome.status == "confirmation_required" and outcome.pending_action:
                    pending = outcome.pending_action
                    await sessions.append_messages(
                        session_id,
                        incoming
                        + [
                            {
                                "role": "assistant",
                                "content": f"Requested confirmation to {pending.summary}: `{pending.command_preview}`",
                            }
                        ],
                    )
                    yield _format_sse(
                        {
                            "type": "confirmation_required",
                            "pending_action": pending.model_dump(),
                        }
                    )
                    yield _format_sse(
                        {
                            "type": "done",
                            "backend": config.backend,
                            "model": config.active_model,
                            "session_id": session_id,
                        }
                    )
                    return

                tool_payload = (
                    outcome.result
                    if outcome.status == "executed"
                    else {"error": outcome.error or "Tool execution failed."}
                )
                yield _format_sse(
                    {
                        "type": "tool_result",
                        "tool": call.name,
                        "status": outcome.status,
                        "result": tool_payload,
                    }
                )
                conversation.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "name": call.name,
                        "content": json.dumps(tool_payload),
                    }
                )

        await sessions.append_messages(session_id, conversation[turn_start_idx:])
        yield _format_sse(
            {
                "type": "done",
                "backend": config.backend,
                "model": config.active_model,
                "session_id": session_id,
            }
        )
    except LLMBackendError as exc:
        yield _format_sse({"type": "error", "detail": exc.message, "status_code": exc.status_code})


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("daemon.main:app", host="127.0.0.1", port=8765, reload=False)
