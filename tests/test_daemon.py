"""Unit and integration tests for the PushOS AI Daemon (v0.2.0)."""

from __future__ import annotations

import asyncio
import importlib.machinery
import importlib.util
import io
import json
import sys
from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient

from daemon.config import DEFAULT_SYSTEM_PROMPT, ConfigManager
from daemon.main import SessionManager, create_app
from daemon.router import LLMRouter
from daemon.tools import ActionManager, tool_list_files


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
    assert "IMMEDIATELY call the appropriate tool" in data["system_prompt"]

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


def test_config_rejects_invalid_urls(tmp_path: Path) -> None:
    cfg_mgr = ConfigManager(path=tmp_path / "config.json")
    app = create_app(config_manager=cfg_mgr)
    client = TestClient(app)

    for bad_url in ("api.groq.com", "ftp://example.com", "https://", "   "):
        resp = client.post("/config", json={"online_api_base_url": bad_url})
        assert resp.status_code == 422

    bad_ollama = client.post("/config", json={"ollama_base_url": "127.0.0.1:11434"})
    assert bad_ollama.status_code == 422

    good = client.post(
        "/config",
        json={"online_api_base_url": "  https://api.groq.com/openai/v1/  "},
    )
    assert good.status_code == 200
    assert good.json()["online_api_base_url"] == "https://api.groq.com/openai/v1"


def test_legacy_v01_prompt_migrates_automatically(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "backend": "online",
                "active_model": "llama-3.3-70b-versatile",
                "system_prompt": (
                    "You are PushOS AI, the native assistant for PushOS (Ubuntu 26.04 with KDE Plasma 6). "
                    "Be concise, accurate, and helpful. You have access to read-only system inspection tools "
                    "(system stats, disk usage, file listing, OS/hardware info) and state-changing tools "
                    "(open apps, run shell commands) that always require explicit user confirmation before running. "
                    "Use read-only tools when the user asks about their system state instead of guessing."
                ),
            }
        ),
        encoding="utf-8",
    )
    loaded = ConfigManager(path=cfg_path).load()
    assert loaded.system_prompt == DEFAULT_SYSTEM_PROMPT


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
    assert h["version"] == "0.2.0"
    assert h["ollama"]["reachable"] is True
    assert h["ollama"]["model_count"] == 1
    assert "ram" in h["system"]

    models = client.get("/models")
    assert models.status_code == 200
    m = models.json()
    assert m["ollama_reachable"] is True
    assert m["ollama_models"][0]["name"] == "qwen2.5:3b"


def test_read_only_tool_auto_executes_and_shell_requires_confirmation(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/chat":
            body = json.loads(request.content.decode("utf-8"))
            last_msg = body["messages"][-1]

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

    ram_resp = client.post("/chat", json={"prompt": "Check my RAM"})
    assert ram_resp.status_code == 200
    ram_data = ram_resp.json()
    assert ram_data["pending_action"] is None
    assert ram_data["tool_events"][0]["tool"] == "get_system_stats"
    assert ram_data["tool_events"][0]["status"] == "executed"
    assert "RAM usage is" in ram_data["response"]

    shell_resp = client.post("/chat", json={"prompt": "Run echo"})
    assert shell_resp.status_code == 200
    shell_data = shell_resp.json()
    pending = shell_data["pending_action"]
    assert pending is not None
    assert pending["tool_name"] == "run_shell_command"
    assert pending["status"] == "pending"

    confirm_resp = client.post(
        f"/actions/{pending['action_id']}/confirm",
        json={"approved": True},
    )
    assert confirm_resp.status_code == 200
    action_result = confirm_resp.json()["action"]
    assert action_result["status"] == "executed"
    assert "pushos-ok" in action_result["result"]["stdout"]


def test_terminal_context_cwd_and_home_resolution(tmp_path: Path) -> None:
    user_home = tmp_path / "home" / "nikhil"
    user_cwd = user_home / "Desktop"
    user_cwd.mkdir(parents=True)
    (user_home / "hello.txt").write_text("hi", encoding="utf-8")

    listed = tool_list_files(terminal_context={"home": str(user_home), "cwd": str(user_cwd)})
    assert listed["directory"] == str(user_home.resolve())
    assert any(entry["name"] == "hello.txt" for entry in listed["entries"])

    captured_system_prompts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/chat":
            body = json.loads(request.content.decode("utf-8"))
            captured_system_prompts.append(body["messages"][0]["content"])
            return httpx.Response(
                200,
                json={
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "c_touch",
                                "function": {
                                    "name": "run_shell_command",
                                    "arguments": {
                                        "command": "echo ok > created.txt",
                                        "use_sudo": False,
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
    app = create_app(config_manager=cfg_mgr, llm_router=LLMRouter(client=mock_http))
    client = TestClient(app)

    resp = client.post(
        "/chat",
        json={
            "prompt": "Create created.txt here",
            "terminal_context": {
                "cwd": str(user_cwd),
                "home": str(user_home),
                "user": "nikhil",
                "last_command": "ls /missing",
                "last_exit_code": 2,
            },
        },
    )
    assert resp.status_code == 200
    assert str(user_home) in captured_system_prompts[0]
    assert str(user_cwd) in captured_system_prompts[0]
    assert "ls /missing" in captured_system_prompts[0]

    pending = resp.json()["pending_action"]
    confirm = client.post(f"/actions/{pending['action_id']}/confirm", json={"approved": True})
    assert confirm.status_code == 200
    assert confirm.json()["action"]["status"] == "executed"
    assert (user_cwd / "created.txt").is_file()


def test_session_memory_sliding_window_ttl_and_clear(tmp_path: Path) -> None:
    seen_histories: list[list[dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/chat":
            body = json.loads(request.content.decode("utf-8"))
            seen_histories.append(body["messages"])
            user_text = body["messages"][-1]["content"]
            return httpx.Response(
                200,
                json={"message": {"role": "assistant", "content": f"Ack: {user_text}"}},
            )
        return httpx.Response(404)

    mock_http = httpx.AsyncClient(transport=_make_mock_transport(handler))
    cfg_mgr = ConfigManager(path=tmp_path / "config.json")
    app = create_app(config_manager=cfg_mgr, llm_router=LLMRouter(client=mock_http))
    client = TestClient(app)

    r1 = client.post("/chat", json={"prompt": "Create xyz.txt", "session_id": "tty-99"})
    assert r1.status_code == 200

    r2 = client.post("/chat", json={"prompt": "What file did we create?", "session_id": "tty-99"})
    assert r2.status_code == 200
    # Second request includes system + prior user + prior assistant + current user
    roles_turn2 = [m["role"] for m in seen_histories[1]]
    assert roles_turn2 == ["system", "user", "assistant", "user"]
    assert seen_histories[1][1]["content"] == "Create xyz.txt"

    # Clear session and verify history is wiped
    cleared = client.delete("/sessions/tty-99")
    assert cleared.status_code == 200
    assert cleared.json()["deleted"] is True

    r3 = client.post("/chat", json={"prompt": "Fresh start", "session_id": "tty-99"})
    assert r3.status_code == 200
    assert [m["role"] for m in seen_histories[2]] == ["system", "user"]

    # Unit check on SessionManager sliding window, tool truncation, and TTL
    async def _check_session_manager() -> None:
        mgr = SessionManager(ttl_seconds=1, max_messages=8)
        long_output = "x" * 1200
        msgs = [
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "t1"}]},
            {"role": "tool", "tool_call_id": "t1", "name": "list_files", "content": long_output},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "u2"},
            {"role": "assistant", "content": "a2"},
            {"role": "user", "content": "u3"},
            {"role": "assistant", "content": "a3"},
            {"role": "user", "content": "u4"},
            {"role": "assistant", "content": "a4"},
        ]
        await mgr.append_messages("s1", msgs)
        window = await mgr.get_history("s1")
        assert len(window) <= 8
        assert window[0]["role"] != "tool"
        tool_msgs = [m for m in window if m["role"] == "tool"]
        assert all(len(m["content"]) <= 500 for m in tool_msgs)

    asyncio.run(_check_session_manager())


def test_cli_piped_stdin_and_hook_reader(tmp_path: Path, monkeypatch) -> None:
    cli_path = Path(__file__).resolve().parent.parent / "cli" / "push"
    loader = importlib.machinery.SourceFileLoader("push_cli_mod", str(cli_path))
    spec = importlib.util.spec_from_loader("push_cli_mod", loader)
    assert spec is not None
    push_cli = importlib.util.module_from_spec(spec)
    loader.exec_module(push_cli)

    # Test piped stdin truncation at 8 KB
    class FakeStdin(io.StringIO):
        def isatty(self) -> bool:
            return False

    monkeypatch.setattr(sys, "stdin", FakeStdin("E" * 9000))
    piped = push_cli.read_piped_stdin()
    assert piped is not None
    assert "truncated at 8 KB" in piped
    assert len(piped) < 8300

    # Test /tmp/pushos-ctx-{ppid} JSON parsing
    hook_file = tmp_path / "hook.json"
    hook_file.write_text(json.dumps({"last_command": "ls /nope", "last_exit_code": 2}), encoding="utf-8")
    monkeypatch.setattr(push_cli, "Path", lambda p: hook_file if "pushos-ctx-" in str(p) else Path(p))
    parsed = push_cli._read_last_command_hook(12345)
    assert parsed["last_command"] == "ls /nope"
    assert parsed["last_exit_code"] == 2
