# PushOS AI Daemon (`pushos-ai.service`)

Native OS-level AI service layer for **PushOS** (Ubuntu 26.04 Resolute, KDE Plasma 6, Ollama).

## Directory Layout

```text
/opt/pushos-ai/
├── config.json          # Created dynamically by POST /config or first-boot wizard
├── pushos-ai.service    # Systemd unit file (copy to /etc/systemd/system/)
├── cli/
│   └── push             # CLI wrapper (install/symlink to /usr/local/bin/push)
├── daemon/
│   ├── __init__.py
│   ├── config.py        # Pydantic config loader/saver
│   ├── main.py          # FastAPI app & endpoints
│   ├── router.py        # Ollama & OpenAI-compatible/Hugging Face httpx client
│   └── tools.py         # Read-only + confirmation-gated OS tools
└── tests/
    └── test_daemon.py
```

## Cubic Chroot Installation

Inside your Cubic chroot (assuming `/opt/pushos-ai/venv` already has `fastapi`, `uvicorn`, `httpx`, `pydantic`, `psutil`):

```bash
# Copy project files into /opt/pushos-ai/
chmod +x /opt/pushos-ai/cli/push
ln -sf /opt/pushos-ai/cli/push /usr/local/bin/push

# Install and enable the systemd service
cp /opt/pushos-ai/pushos-ai.service /etc/systemd/system/pushos-ai.service
systemctl enable pushos-ai.service
```

## Endpoints (`http://127.0.0.1:8765`)

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Daemon status, Ollama reachability, active model, CPU/RAM stats |
| `GET` | `/config` | Active backend/model/API config (API key is masked) |
| `POST` | `/config` | Update backend (`ollama` / `online`), model, API URL, or API key |
| `GET` | `/models` | List local Ollama models and configured/discovered online models |
| `GET` | `/tools` | List available OS tools and their risk classification |
| `POST` | `/chat` | Chat with streaming (`stream: true`) or JSON (`stream: false`) |
| `GET` | `/actions/pending` | List actions awaiting user confirmation |
| `POST` | `/actions/{action_id}/confirm` | Approve (`{"approved": true}`) or reject (`{"approved": false}`) an action |

## CLI Usage (`push`)

```bash
push --health
push --models
push --config
push "check my RAM usage"
push --backend online --api-url https://router.huggingface.co/v1 --api-key hf_xxx --model meta-llama/Llama-3.1-8B-Instruct
```
