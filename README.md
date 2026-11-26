# PushOS AI Daemon (`pushos-ai.service`)

Native OS-level AI service layer for **PushOS** (Ubuntu 26.04 Resolute, KDE Plasma 6, Ollama / Online OpenAI-compatible APIs).

## Directory Layout

```text
/opt/pushos-ai/
├── config.json          # Created dynamically by POST /config or first-boot wizard
├── pushos-ai.service    # Systemd unit file (copy to /etc/systemd/system/)
├── cli/
│   └── push             # CLI wrapper (install/symlink to /usr/local/bin/push)
├── daemon/
│   ├── __init__.py
│   ├── config.py        # Pydantic config loader/saver & URL validation
│   ├── main.py          # FastAPI app, endpoints & per-terminal session memory
│   ├── router.py        # Ollama & OpenAI-compatible/Hugging Face/Groq httpx client
│   └── tools.py         # Read-only + confirmation-gated OS tools (user-scoped)
└── tests/
    └── test_daemon.py
```

## Cubic Chroot Installation

Inside your Cubic chroot (assuming `/opt/pushos-ai/venv` already has `fastapi`, `uvicorn`, `httpx`, `pydantic`, `psutil`):

```bash
git clone https://github.com/push-os/pushos.git /tmp/pushos-src
cp -r /tmp/pushos-src/daemon /tmp/pushos-src/cli /tmp/pushos-src/tests /tmp/pushos-src/pushos-ai.service /tmp/pushos-src/README.md /opt/pushos-ai/
rm -rf /tmp/pushos-src

chmod +x /opt/pushos-ai/cli/push
ln -sf /opt/pushos-ai/cli/push /usr/local/bin/push
cp /opt/pushos-ai/pushos-ai.service /etc/systemd/system/pushos-ai.service
systemctl enable pushos-ai.service
```

## Endpoints (`http://127.0.0.1:8765`)

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Daemon status, Ollama reachability, active model, CPU/RAM stats |
| `GET` | `/config` | Active backend/model/API config (API key is masked) |
| `POST` | `/config` | Update backend (`ollama` / `online`), model, API URL (`http(s)://`), or API key |
| `GET` | `/models` | List local Ollama models and configured/discovered online models |
| `GET` | `/tools` | List available OS tools and their risk classification |
| `POST` | `/chat` | Chat (`stream: true/false`, `session_id`, `terminal_context`) |
| `DELETE` | `/sessions/{session_id}` | Clear conversation memory for a terminal session |
| `GET` | `/actions/pending` | List actions awaiting user confirmation |
| `POST` | `/actions/{action_id}/confirm` | Approve (`{"approved": true}`) or reject (`{"approved": false}`) an action |

## CLI Usage (`push`)

```bash
push --health
push --models
push --config
push "check my RAM usage"
push "create a text file on Desktop named xyz.txt"
push "what file did we just create?"   # Remembers recent turns in the same tab
push --clear                           # Clears memory for the current terminal tab
ls /nonexistent 2>&1 | push "explain this error"
push --backend online --api-url https://api.groq.com/openai/v1 --api-key gsk_xxx --model llama-3.3-70b-versatile
```
