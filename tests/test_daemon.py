"""Unit and integration tests for the PushOS AI Daemon."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient

from daemon.config import ConfigManager
from daemon.main import create_app
from daemon.router import LLMRouter
from daemon.tools import ActionManager


def _make_mock_transport(handler):
    return httpx.MockTransport(handler)


def test_config_roundtrip_and_secret_masking(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    cfg_mgr = ConfigManager(path=cfg_path)
    app = create_app(config_manager=cfg_mgr)
    client = TestClient(app)

    # Defaults before config.json exists
    resp = client.get("/config")
    assert resp.status_code == 200
    data = resp.json()
    assert data["backend"] == "ollama"
    assert data["api_key_set"] is False
    assert data["online_api_key_masked"] is None

    # Update via POST /config including API key and model alias
    resp = client.post(
        "/config",
        json={
            "backend": "online",
            "model": "meta-llama/Llama-3.1-8B-Instruct",
            "online_api_base_url": "https://router.huggingface.co/v1/",
            "online_api_key": "hf_supersecret1234",
        },
    )
    assert resp.status_code == 200
    updated = resp.json()
    assert updated["backend"] == "online"
    assert updated["active_model"] == "meta-llama/Llama-3.1-8B-Instruct"
    assert updated["online_api_base_url"] == "https://router.huggingface.co/v1"
    assert updated["api_key_set"] is True
    assert updated["online_api_key_masked"] == "hf_s...1234"
    assert "hf_supersecret1234" not in resp.text

    # Partial update preserves existing API key
    resp2 = client.post("/config", json={"backend": "ollama"})
    assert resp2.status_code == 200
    assert resp2.json()["api_key_set"] is True
    assert cfg_mgr.load().online_api_key == "hf_supersecret1234"


def test_health_and_models_with_mock_ollama(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": "qwen2.5:3b",
                            "size": 192837465,
                            "modified_at": "2026-11-26T00:00:00Z",
                            "details": {"parameter_size": "3B", "family": "qwen2"},
                        }
                    ]
                },
            )
        return httpx.Response(404)

    mock_http = httpx.AsyncClient(transport=_make_mock_transport(handler))
    cfg_mgr = ConfigManager(path=tmp_path / "config.json")
    app = create_app(config_manager=cfg_mgr, llm_router=LLMRouter(client=mock_http))
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    h = health.json()
    assert h["status"] == "ok"
    assert h["ollama"]["reachable"] is True
    assert h["ollama"]["model_count"] == 1
    assert "ram" in h["system"]

    models = client.get("/models")
    assert models.status_code == 200
    m = models.json()
    assert m["ollama_reachable"] is True
    assert m["ollama_models"][0]["name"] == "qwen2.5:3b"


def test_read_only_tool_auto_executes_and_shell_requires_confirmation(tmp_path: Path) -> None:
    turn_counter = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/chat":
            body = json.loads(request.content.decode("utf-8"))
            turn_counter["count"] += 1
            last_msg = body["messages"][-1]

            # Case 1: first turn requests read-only get_system_stats
            if last_msg["role"] == "user" and "ram" in last_msg["content"].lower():
                return httpx.Response(
                    200,
                    json={
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {"id": "c1", "function": {"name": "get_system_stats", "arguments": {}}}
                            ],
                        }
                    },
                )
            # Follow-up turn after tool result
            if last_msg["role"] == "tool":
                stats = json.loads(last_msg["content"])
                return httpx.Response(
                    200,
                    json={
                        "message": {
                            "role": "assistant",
                            "content": f"RAM usage is {stats['ram']['percent']}%.",
                        }
                    },
                )
            # Case 2: shell command request must trigger confirmation gate
            if last_msg["role"] == "user" and "run" in last_msg["content"].lower():
                return httpx.Response(
                    200,
                    json={
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "c2",
                                    "function": {
                                        "name": "run_shell_command",
                                        "arguments": {
                                            "command": "echo pushos-ok",
                                            "use_sudo": False,
                                            "reason": "Test echo",
                                        },
                                    },
                                }
                            ],
                        }
                    },
                )
        return httpx.Response(404)

    mock_http = httpx.AsyncClient(transport=_make_mock_transport(handler))
    cfg_mgr = ConfigManager(path=tmp_path / "config.json")
    actions = ActionManager()
    app = create_app(
        config_manager=cfg_mgr,
        llm_router=LLMRouter(client=mock_http),
        action_manager=actions,
    )
    client = TestClient(app)

    # Read-only tool runs automatically
    ram_resp = client.post("/chat", json={"prompt": "Check my RAM"})
    assert ram_resp.status_code == 200
    ram_data = ram_resp.json()
    assert ram_data["pending_action"] is None
    assert ram_data["tool_events"][0]["tool"] == "get_system_stats"
    assert ram_data["tool_events"][0]["status"] == "executed"
    assert "RAM usage is" in ram_data["response"]

    # State-changing shell tool returns pending_action without executing
    shell_resp = client.post("/chat", json={"prompt": "Run echo"})
    assert shell_resp.status_code == 200
    shell_data = shell_resp.json()
    pending = shell_data["pending_action"]
    assert pending is not None
    assert pending["tool_name"] == "run_shell_command"
    assert pending["status"] == "pending"

    # Confirm execution
    confirm_resp = client.post(
        f"/actions/{pending['action_id']}/confirm",
        json={"approved": True},
    )
    assert confirm_resp.status_code == 200
    action_result = confirm_resp.json()["action"]
    assert action_result["status"] == "executed"
    assert "pushos-ok" in action_result["result"]["stdout"]
