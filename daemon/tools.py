"""Safe OS-automation and tool-execution layer for PushOS AI Daemon.

Security boundary:
- READ_ONLY tools execute automatically and return structured system state.
- REQUIRES_CONFIRMATION tools NEVER execute directly during chat; instead they create
  a PendingAction requiring explicit user confirmation via POST /actions/{id}/confirm.
"""

from __future__ import annotations

import asyncio
import json
import os
import platform
import shlex
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Literal, Optional

import psutil
from pydantic import BaseModel, Field

ACTION_TTL_SECONDS = 600


class ToolRisk(str, Enum):
    READ_ONLY = "read_only"
    REQUIRES_CONFIRMATION = "requires_confirmation"


class PendingAction(BaseModel):
    """Structured action request waiting for explicit user confirmation."""

    action_id: str
    tool_name: str
    arguments: dict[str, Any]
    risk: Literal["requires_confirmation"] = "requires_confirmation"
    is_privileged: bool = False
    summary: str
    command_preview: str
    reason: Optional[str] = None
    created_at: float
    expires_at: float
    session_id: Optional[str] = None
    terminal_context: Optional[dict[str, Any]] = None
    status: Literal[
        "pending",
        "approved",
        "rejected",
        "executed",
        "failed",
        "expired",
    ] = "pending"
    result: Optional[dict[str, Any]] = None


class ToolExecutionOutcome(BaseModel):
    """Result returned to the chat/tool loop for a tool invocation."""

    tool_name: str
    status: Literal["executed", "confirmation_required", "error"]
    result: Optional[dict[str, Any]] = None
    pending_action: Optional[PendingAction] = None
    error: Optional[str] = None


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    risk: ToolRisk
    parameters: dict[str, Any]
    handler: Callable[..., dict[str, Any]]

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


# ---------------------------------------------------------------------------
# Read-only tool implementations (safe to auto-execute)
# ---------------------------------------------------------------------------


def _bytes_to_gb(num_bytes: int) -> float:
    return round(num_bytes / (1024**3), 2)


def _resolve_user_path(
    raw_path: Optional[str],
    terminal_context: Optional[dict[str, Any]] = None,
) -> Path:
    """Resolve a user-supplied path against terminal_context home/cwd instead of /root."""
    ctx = terminal_context or {}
    user_home = ctx.get("home")
    user_cwd = ctx.get("cwd")

    if not raw_path:
        return Path(user_home) if user_home else Path.home()

    cleaned = raw_path.strip()
    if cleaned == "~":
        return Path(user_home) if user_home else Path.home()
    if cleaned.startswith("~/") or cleaned.startswith("~\\"):
        base = Path(user_home) if user_home else Path.home()
        return base / cleaned[2:]

    candidate = Path(cleaned).expanduser()
    if not candidate.is_absolute() and user_cwd:
        return Path(user_cwd) / candidate
    return candidate


def _build_subprocess_context(
    terminal_context: Optional[dict[str, Any]],
    drop_privileges: bool,
) -> dict[str, Any]:
    """Prepare cwd, env, and optional uid/gid drop for user-scoped execution."""
    ctx = terminal_context or {}
    user_name = ctx.get("user")
    user_home = ctx.get("home")
    raw_cwd = ctx.get("cwd")

    env = os.environ.copy()
    if user_home:
        env["HOME"] = str(user_home)
    if user_name:
        env["USER"] = str(user_name)
        env["LOGNAME"] = str(user_name)

    for ctx_key, env_key in (
        ("display", "DISPLAY"),
        ("wayland_display", "WAYLAND_DISPLAY"),
        ("xdg_runtime_dir", "XDG_RUNTIME_DIR"),
        ("dbus_session_bus_address", "DBUS_SESSION_BUS_ADDRESS"),
    ):
        val = ctx.get(ctx_key)
        if val:
            env[env_key] = str(val)

    valid_cwd: Optional[str] = None
    for candidate in (raw_cwd, user_home):
        if candidate and Path(str(candidate)).is_dir():
            valid_cwd = str(candidate)
            break

    user_kwargs: dict[str, Any] = {}
    if (
        drop_privileges
        and os.name == "posix"
        and hasattr(os, "geteuid")
        and os.geteuid() == 0
        and user_name
        and str(user_name) != "root"
    ):
        try:
            import pwd

            pw = pwd.getpwnam(str(user_name))
            user_kwargs["user"] = pw.pw_uid
            user_kwargs["group"] = pw.pw_gid
            try:
                user_kwargs["extra_groups"] = os.getgrouplist(str(user_name), pw.pw_gid)
            except OSError:
                pass
            if not user_home:
                env["HOME"] = pw.pw_dir
        except KeyError:
            pass

    return {"cwd": valid_cwd, "env": env, "user_kwargs": user_kwargs}


def tool_get_system_stats() -> dict[str, Any]:
    """Return CPU, memory, swap, and uptime statistics."""
    vm = psutil.virtual_memory()
    swap = psutil.swap_memory()
    cpu_percent = psutil.cpu_percent(interval=0.1)
    boot_time = psutil.boot_time()
    uptime_seconds = max(0, int(time.time() - boot_time))

    return {
        "cpu_percent": cpu_percent,
        "cpu_cores_logical": psutil.cpu_count(logical=True),
        "cpu_cores_physical": psutil.cpu_count(logical=False),
        "ram": {
            "total_gb": _bytes_to_gb(vm.total),
            "used_gb": _bytes_to_gb(vm.used),
            "available_gb": _bytes_to_gb(vm.available),
            "percent": vm.percent,
        },
        "swap": {
            "total_gb": _bytes_to_gb(swap.total),
            "used_gb": _bytes_to_gb(swap.used),
            "percent": swap.percent,
        },
        "uptime_seconds": uptime_seconds,
    }


def tool_check_disk_usage(
    path: Optional[str] = None,
    terminal_context: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Return disk usage for a specific path or all mounted physical partitions."""
    if path:
        resolved = str(_resolve_user_path(path, terminal_context).resolve())
        usage = psutil.disk_usage(resolved)
        return {
            "path": resolved,
            "total_gb": _bytes_to_gb(usage.total),
            "used_gb": _bytes_to_gb(usage.used),
            "free_gb": _bytes_to_gb(usage.free),
            "percent": usage.percent,
        }

    partitions: list[dict[str, Any]] = []
    seen_mounts: set[str] = set()
    for part in psutil.disk_partitions(all=False):
        if part.mountpoint in seen_mounts:
            continue
        # Skip noisy virtual/snap mounts on Ubuntu.
        if part.fstype in {"squashfs", "tmpfs", "devtmpfs", "overlay"}:
            continue
        try:
            usage = psutil.disk_usage(part.mountpoint)
        except OSError:
            continue
        seen_mounts.add(part.mountpoint)
        partitions.append(
            {
                "device": part.device,
                "mountpoint": part.mountpoint,
                "fstype": part.fstype,
                "total_gb": _bytes_to_gb(usage.total),
                "used_gb": _bytes_to_gb(usage.used),
                "free_gb": _bytes_to_gb(usage.free),
                "percent": usage.percent,
            }
        )
    return {"partitions": partitions}


def tool_list_files(
    path: Optional[str] = None,
    include_hidden: bool = False,
    terminal_context: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """List directory entries safely (read-only, capped at 200 items)."""
    target = _resolve_user_path(path, terminal_context)
    try:
        resolved = target.resolve()
    except OSError as exc:
        return {"error": f"Unable to resolve path: {exc}"}

    if not resolved.exists():
        return {"error": f"Path does not exist: {resolved}"}
    if not resolved.is_dir():
        return {"error": f"Path is not a directory: {resolved}"}

    entries: list[dict[str, Any]] = []
    truncated = False
    max_entries = 200

    try:
        children = sorted(resolved.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
    except PermissionError:
        return {"error": f"Permission denied listing {resolved}"}

    for item in children:
        if not include_hidden and item.name.startswith("."):
            continue
        if len(entries) >= max_entries:
            truncated = True
            break
        try:
            stat = item.stat()
            entry_type = "dir" if item.is_dir() else "file"
            size_bytes = 0 if item.is_dir() else stat.st_size
        except OSError:
            entry_type = "other"
            size_bytes = 0
        entries.append(
            {
                "name": item.name,
                "type": entry_type,
                "size_bytes": size_bytes,
            }
        )

    return {
        "directory": str(resolved),
        "count": len(entries),
        "truncated": truncated,
        "entries": entries,
    }


def _detect_gpu_info() -> list[dict[str, Any]]:
    """Best-effort GPU/VRAM detection for PushOS hardware awareness."""
    gpus: list[dict[str, Any]] = []
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            proc = subprocess.run(
                [
                    nvidia_smi,
                    "--query-gpu=name,memory.total,memory.free",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                for line in proc.stdout.strip().splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 3:
                        gpus.append(
                            {
                                "vendor": "NVIDIA",
                                "name": parts[0],
                                "vram_total_mb": int(float(parts[1])),
                                "vram_free_mb": int(float(parts[2])),
                            }
                        )
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return gpus


def tool_get_system_info() -> dict[str, Any]:
    """Return OS distribution, kernel, architecture, and detected GPUs."""
    os_release: dict[str, str] = {}
    release_file = Path("/etc/os-release")
    if release_file.exists():
        for line in release_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                os_release[k.strip()] = v.strip().strip('"')

    return {
        "hostname": platform.node(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "pretty_name": os_release.get("PRETTY_NAME", f"{platform.system()} {platform.release()}"),
        "desktop": os.environ.get("XDG_CURRENT_DESKTOP", "unknown"),
        "gpus": _detect_gpu_info(),
    }


# ---------------------------------------------------------------------------
# Confirmation-gated tool implementations (only called AFTER user approval)
# ---------------------------------------------------------------------------


def _execute_open_app(
    target: str,
    terminal_context: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Launch a desktop application, file, or URL detached from the daemon."""
    cleaned = target.strip()
    if not cleaned:
        return {"ok": False, "error": "Target application or path cannot be empty."}

    if cleaned == "~" or cleaned.startswith("~/") or cleaned.startswith("~\\"):
        cleaned = str(_resolve_user_path(cleaned, terminal_context))

    # Prefer desktop launcher if target looks like a .desktop id, else binary or xdg-open.
    cmd: list[str]
    if cleaned.endswith(".desktop") and shutil.which("gtk-launch"):
        cmd = ["gtk-launch", cleaned]
    elif shutil.which(cleaned):
        cmd = [cleaned]
    elif shutil.which("kioclient"):
        cmd = ["kioclient", "exec", cleaned]
    elif shutil.which("xdg-open"):
        cmd = ["xdg-open", cleaned]
    else:
        return {"ok": False, "error": f"No launcher found for '{cleaned}'."}

    sub_ctx = _build_subprocess_context(terminal_context, drop_privileges=True)
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=sub_ctx["cwd"],
            env=sub_ctx["env"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            **sub_ctx["user_kwargs"],
        )
        return {
            "ok": True,
            "launched": cleaned,
            "command": " ".join(cmd),
            "pid": proc.pid,
        }
    except OSError as exc:
        return {"ok": False, "error": str(exc)}


def _execute_shell_command(
    command: str,
    use_sudo: bool = False,
    terminal_context: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Execute an approved shell command with bounded output and timeout."""
    cleaned = command.strip()
    if not cleaned:
        return {"ok": False, "error": "Command cannot be empty."}

    is_sudo = use_sudo or cleaned.lstrip().startswith("sudo ")
    if use_sudo and not cleaned.lstrip().startswith("sudo "):
        full_cmd = f"sudo -n {cleaned}"
    else:
        full_cmd = cleaned

    sub_ctx = _build_subprocess_context(terminal_context, drop_privileges=not is_sudo)
    try:
        proc = subprocess.run(
            full_cmd,
            shell=True,
            cwd=sub_ctx["cwd"],
            env=sub_ctx["env"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
            **sub_ctx["user_kwargs"],
        )
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "command": full_cmd,
            "cwd": sub_ctx["cwd"],
            "stdout": proc.stdout[:8000],
            "stderr": proc.stderr[:4000],
        }
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "Command timed out after 30 seconds.", "command": full_cmd}
    except OSError as exc:
        return {"ok": False, "error": str(exc), "command": full_cmd}


# ---------------------------------------------------------------------------
# Tool Registry & Pending Action Confirmation Manager
# ---------------------------------------------------------------------------


TOOL_REGISTRY: dict[str, ToolSpec] = {
    "get_system_stats": ToolSpec(
        name="get_system_stats",
        description="Check current CPU usage, RAM usage, swap usage, and system uptime.",
        risk=ToolRisk.READ_ONLY,
        parameters={
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        handler=tool_get_system_stats,
    ),
    "check_disk_usage": ToolSpec(
        name="check_disk_usage",
        description="Check disk space usage for mounted filesystems or a specific directory path.",
        risk=ToolRisk.READ_ONLY,
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Optional path to check disk usage for. Omit to list mounted partitions.",
                }
            },
            "additionalProperties": False,
        },
        handler=tool_check_disk_usage,
    ),
    "list_files": ToolSpec(
        name="list_files",
        description="List files and folders inside a directory path (read-only).",
        risk=ToolRisk.READ_ONLY,
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Directory path to list. Defaults to the current user's home directory.",
                },
                "include_hidden": {
                    "type": "boolean",
                    "description": "Whether to include dotfiles. Defaults to false.",
                },
            },
            "additionalProperties": False,
        },
        handler=tool_list_files,
    ),
    "get_system_info": ToolSpec(
        name="get_system_info",
        description="Get OS version, hostname, kernel, CPU architecture, desktop environment, and GPU info.",
        risk=ToolRisk.READ_ONLY,
        parameters={
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        handler=tool_get_system_info,
    ),
    "open_app": ToolSpec(
        name="open_app",
        description=(
            "Open a desktop application, file, or URL in KDE Plasma (e.g., 'konsole', 'dolphin', 'kate'). "
            "Call this tool directly when asked to open an app; the PushOS daemon handles user confirmation automatically."
        ),
        risk=ToolRisk.REQUIRES_CONFIRMATION,
        parameters={
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Application command name, .desktop ID, file path, or URL to open.",
                },
                "reason": {
                    "type": "string",
                    "description": "Brief explanation of why this app/target should be opened.",
                },
            },
            "required": ["target"],
            "additionalProperties": False,
        },
        handler=_execute_open_app,
    ),
    "run_shell_command": ToolSpec(
        name="run_shell_command",
        description=(
            "Run a Linux shell command (optionally with sudo). "
            "Call this tool directly whenever a shell command is needed; the PushOS daemon handles user confirmation automatically."
        ),
        risk=ToolRisk.REQUIRES_CONFIRMATION,
        parameters={
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The shell command to propose for execution.",
                },
                "use_sudo": {
                    "type": "boolean",
                    "description": "Set true if the command requires elevated sudo privileges.",
                },
                "reason": {
                    "type": "string",
                    "description": "Brief explanation of what this command does.",
                },
            },
            "required": ["command"],
            "additionalProperties": False,
        },
        handler=_execute_shell_command,
    ),
}


def get_openai_tools() -> list[dict[str, Any]]:
    """Return all registered tools in OpenAI/Ollama tool-calling JSON schema format."""
    return [spec.to_openai_schema() for spec in TOOL_REGISTRY.values()]


def _build_action_preview(tool_name: str, arguments: dict[str, Any]) -> tuple[str, str, bool]:
    if tool_name == "open_app":
        target = str(arguments.get("target", "")).strip()
        return (
            f"Open application or target: {target}",
            f"launch {shlex.quote(target)}",
            False,
        )
    if tool_name == "run_shell_command":
        cmd = str(arguments.get("command", "")).strip()
        use_sudo = bool(arguments.get("use_sudo", False)) or cmd.lstrip().startswith("sudo ")
        preview = f"sudo {cmd}" if (use_sudo and not cmd.lstrip().startswith("sudo ")) else cmd
        return (
            f"Execute {'privileged ' if use_sudo else ''}shell command",
            preview,
            use_sudo,
        )
    return (
        f"Execute tool {tool_name}",
        json.dumps(arguments),
        False,
    )


class ActionManager:
    """In-memory store and executor for confirmation-gated OS actions."""

    def __init__(self, ttl_seconds: int = ACTION_TTL_SECONDS) -> None:
        self._ttl_seconds = ttl_seconds
        self._actions: dict[str, PendingAction] = {}
        self._lock = asyncio.Lock()

    def _prune_expired_locked(self) -> None:
        now = time.time()
        for action in self._actions.values():
            if action.status == "pending" and now > action.expires_at:
                action.status = "expired"

    async def create_pending(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        terminal_context: Optional[dict[str, Any]] = None,
        session_id: Optional[str] = None,
    ) -> PendingAction:
        async with self._lock:
            self._prune_expired_locked()
            now = time.time()
            summary, preview, is_privileged = _build_action_preview(tool_name, arguments)
            action = PendingAction(
                action_id=uuid.uuid4().hex[:12],
                tool_name=tool_name,
                arguments=arguments,
                is_privileged=is_privileged,
                summary=summary,
                command_preview=preview,
                reason=arguments.get("reason"),
                created_at=now,
                expires_at=now + self._ttl_seconds,
                session_id=session_id,
                terminal_context=terminal_context,
            )
            self._actions[action.action_id] = action
            return action

    async def list_pending(self) -> list[PendingAction]:
        async with self._lock:
            self._prune_expired_locked()
            return [a for a in self._actions.values() if a.status == "pending"]

    async def get(self, action_id: str) -> Optional[PendingAction]:
        async with self._lock:
            self._prune_expired_locked()
            return self._actions.get(action_id)

    async def resolve(self, action_id: str, approved: bool) -> Optional[PendingAction]:
        async with self._lock:
            self._prune_expired_locked()
            action = self._actions.get(action_id)
            if action is None:
                return None
            if action.status != "pending":
                return action
            if not approved:
                action.status = "rejected"
                action.result = {"ok": False, "rejected": True}
                return action
            action.status = "approved"

        # Execute outside the lock so concurrent reads aren't blocked.
        spec = TOOL_REGISTRY.get(action.tool_name)
        if spec is None:
            async with self._lock:
                action.status = "failed"
                action.result = {"ok": False, "error": f"Unknown tool: {action.tool_name}"}
                return action

        exec_args = {
            k: v
            for k, v in action.arguments.items()
            if k not in {"reason", "terminal_context"}
        }
        if action.tool_name in {"open_app", "run_shell_command"} and action.terminal_context:
            exec_args["terminal_context"] = action.terminal_context
        try:
            result = await asyncio.to_thread(spec.handler, **exec_args)
            status: Literal["executed", "failed"] = "executed" if result.get("ok", True) else "failed"
        except TypeError as exc:
            result = {"ok": False, "error": f"Invalid tool arguments: {exc}"}
            status = "failed"
        except Exception as exc:
            result = {"ok": False, "error": str(exc)}
            status = "failed"

        async with self._lock:
            action.status = status
            action.result = result
            return action


async def execute_tool_call(
    tool_name: str,
    arguments: dict[str, Any],
    action_manager: ActionManager,
    terminal_context: Optional[dict[str, Any]] = None,
    session_id: Optional[str] = None,
) -> ToolExecutionOutcome:
    """Enforce the read-only vs confirmation-required security boundary."""
    spec = TOOL_REGISTRY.get(tool_name)
    if spec is None:
        return ToolExecutionOutcome(
            tool_name=tool_name,
            status="error",
            error=f"Unknown tool '{tool_name}'.",
        )

    if spec.risk == ToolRisk.REQUIRES_CONFIRMATION:
        pending = await action_manager.create_pending(
            tool_name,
            arguments,
            terminal_context=terminal_context,
            session_id=session_id,
        )
        return ToolExecutionOutcome(
            tool_name=tool_name,
            status="confirmation_required",
            pending_action=pending,
        )

    safe_args = {k: v for k, v in arguments.items() if k != "terminal_context"}
    if tool_name in {"check_disk_usage", "list_files"} and terminal_context:
        safe_args["terminal_context"] = terminal_context

    try:
        result = await asyncio.to_thread(spec.handler, **safe_args)
        return ToolExecutionOutcome(
            tool_name=tool_name,
            status="executed",
            result=result,
        )
    except TypeError as exc:
        return ToolExecutionOutcome(
            tool_name=tool_name,
            status="error",
            error=f"Invalid arguments for '{tool_name}': {exc}",
        )
    except Exception as exc:
        return ToolExecutionOutcome(
            tool_name=tool_name,
            status="error",
            error=str(exc),
        )
