# PushOS AI Daemon v0.2.0 – Summary

## What was done

- **Bug A** – Updated `daemon/config.py` default system prompt to instruct the model to *immediately* call state‑changing tools instead of asking for confirmation in prose.
- **Bug B** – Added helper `_resolve_user_path` and context‑aware subprocess builder in `daemon/tools.py` so `~` and relative paths resolve to the logged‑in user’s `$HOME`/`$PWD` rather than `/root`.
- **Bug C** – Implemented strict URL validation in `daemon/config.py` via `_validate_http_url` and Pydantic `field_validator` for `online_api_base_url` and `ollama_base_url`.
- **Feature 1** – Per‑terminal session memory:
  - `cli/push` now generates `session_id = "tty-" + os.getppid()` and sends it with each `/chat` request.
  - `daemon/main.py` stores a sliding window of the last **8** messages per session with a **30‑minute TTL**.
  - Added `DELETE /sessions/{session_id}` endpoint (`--clear` flag) to reset memory.
- **Feature 2** – Terminal context support:
  - `cli/push` captures current working directory, user name, home directory and optional piped `stdin` (capped at 8 KB).
  - Reads last‑command info from `/tmp/pushos-ctx-<ppid>` (placeholder for shell hook).
- Updated README with usage examples for the new flags.
- Normalised line endings to LF across the repository.
- Created a commit `v0.2.0: fix tool prompt, user context, URL validation, add session memory & piped stdin`.

## Repository layout (after changes)

```
/opt/pushos-ai/
├── config.json          # generated via POST /config
├── pushos-ai.service    # systemd unit (copy to /etc/systemd/system/)
├── cli/
│   └── push            # CLI wrapper (installed to /usr/local/bin)
├── daemon/
│   ├── __init__.py
│   ├── config.py       # config model + URL validation + prompt
│   ├── main.py         # FastAPI app, session memory, endpoints
│   ├── router.py       # Ollama / online API routing
│   └── tools.py        # OS tools, user‑scoped path resolution
├── tests/
│   └── test_daemon.py  # updated for new session handling
├── README.md           # installation & usage guide
└── SUMMARY.md          # <‑‑ this file
```

## How to install in a Cubic chroot / bundle with the ISO

1. **Prepare the chroot** (inside Cubic, assuming you have a working chroot at `/opt/pushos-ai`):
   ```bash
   # Clone the repo inside the chroot workspace
   git clone https://github.com/push-os/pushos.git /tmp/pushos-src

   # Copy only the necessary parts to the final location
   cp -r /tmp/pushos-src/daemon \
         /tmp/pushos-src/cli \
         /tmp/pushos-src/tests \
         /tmp/pushos-src/pushos-ai.service \
         /tmp/pushos-src/README.md \
         /opt/pushos-ai/
   rm -rf /tmp/pushos-src
   ```
2. **Create a Python virtual‑env** (the chroot already has Python 3.12):
   ```bash
   python3 -m venv /opt/pushos-ai/venv
   source /opt/pushos-ai/venv/bin/activate
   pip install -U pip
   pip install fastapi uvicorn httpx pydantic psutil
   ```
3. **Make the CLI executable and symlink it**:
   ```bash
   chmod +x /opt/pushos-ai/cli/push
   ln -sf /opt/pushos-ai/cli/push /usr/local/bin/push
   ```
4. **Install the systemd unit**:
   ```bash
   cp /opt/pushos-ai/pushos-ai.service /etc/systemd/system/
   systemctl daemon-reload
   systemctl enable --now pushos-ai.service
   ```
5. **Verify the daemon**:
   ```bash
   curl http://127.0.0.1:8765/health
   push --health          # should report the daemon status
   ```
6. **Bundle the ISO** – after the above steps, continue with Cubic’s normal workflow to generate the final ISO image. The daemon will start automatically on the target system and the `push` command will be available.

---

*The repository now contains all required changes and is pushed to the organization repo (`https://github.com/push-os/pushos.git`).*