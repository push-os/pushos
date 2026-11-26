"""PushOS AI Daemon — FastAPI application and HTTP API."""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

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


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    prompt: Optional[str] = None
    messages: Optional[list[ChatMessage]] = None
    stream: bool = False
    use_tools: bool = True


class ChatResponse(BaseModel):
    response: str
    backend: str
    model: str
    tool_events: list[dict[str, Any]] = Field(default_factory=list)
    pending_action: Optional[PendingAction] = None


class ActionConfirmRequest(BaseModel):
    approved: bool


def _build_conversation(
    system_prompt: str,
    request: ChatRequest,
) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    if request.messages:
        for item in request.messages:
            messages.append({"role": item.role, "content": item.content})
    elif request.prompt and request.prompt.strip():
        messages.append({"role": "user", "content": request.prompt.strip()})
    else:
        raise HTTPException(
            status_code=422,
            detail="Either 'prompt' or non-empty 'messages' must be provided.",
        )
    return messages


def _format_sse(event: dict[str, Any]) -> str:
    return f"data: {json.dumps(event)}\n\n"


def create_app(
    config_manager: Optional[ConfigManager] = None,
    llm_router: Optional[LLMRouter] = None,
    action_manager: Optional[ActionManager] = None,
) -> FastAPI:
    """Create and wire the FastAPI application (supports dependency injection for tests)."""
    cfg_mgr = config_manager or ConfigManager()
    router = llm_router or LLMRouter()
    actions = action_manager or ActionManager()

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

    @app.get("/actions/pending")
    async def list_pending_actions() -> dict[str, Any]:
        pending = await actions.list_pending()
        return {"pending_actions": [item.model_dump() for item in pending]}

    @app.post("/actions/{action_id}/confirm")
    async def confirm_action(action_id: str, body: ActionConfirmRequest) -> dict[str, Any]:
        resolved = await actions.resolve(action_id, approved=body.approved)
        if resolved is None:
            raise HTTPException(status_code=404, detail=f"Action '{action_id}' not found.")
        return {"action": resolved.model_dump()}

    @app.post("/chat")
    async def chat(request: ChatRequest) -> Any:
        config = cfg_mgr.load()
        conversation = _build_conversation(config.system_prompt, request)
        tools = get_openai_tools() if request.use_tools else None

        if request.stream:
            return StreamingResponse(
                _stream_chat_events(config, conversation, tools, router, actions),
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
                    return ChatResponse(
                        response=turn.content,
                        backend=turn.backend,
                        model=turn.model,
                        tool_events=tool_events,
                    )

                conversation.append(turn.raw_message)

                for call in turn.tool_calls:
                    outcome = await execute_tool_call(call.name, call.arguments, actions)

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
                        return ChatResponse(
                            response=prompt_text,
                            backend=turn.backend,
                            model=turn.model,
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
            return ChatResponse(
                response=final_turn.content or last_content,
                backend=final_turn.backend,
                model=final_turn.model,
                tool_events=tool_events,
            )
        except LLMBackendError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    return app


async def _stream_chat_events(
    config: Any,
    conversation: list[dict[str, Any]],
    tools: Optional[list[dict[str, Any]]],
    router: LLMRouter,
    actions: ActionManager,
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
                yield _format_sse(
                    {
                        "type": "done",
                        "backend": config.backend,
                        "model": config.active_model,
                    }
                )
                return

            conversation.append(turn_result.raw_message)

            for call in turn_result.tool_calls:
                outcome = await execute_tool_call(call.name, call.arguments, actions)

                if outcome.status == "confirmation_required" and outcome.pending_action:
                    yield _format_sse(
                        {
                            "type": "confirmation_required",
                            "pending_action": outcome.pending_action.model_dump(),
                        }
                    )
                    yield _format_sse(
                        {
                            "type": "done",
                            "backend": config.backend,
                            "model": config.active_model,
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

        yield _format_sse({"type": "done", "backend": config.backend, "model": config.active_model})
    except LLMBackendError as exc:
        yield _format_sse({"type": "error", "detail": exc.message, "status_code": exc.status_code})


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("daemon.main:app", host="127.0.0.1", port=8765, reload=False)
