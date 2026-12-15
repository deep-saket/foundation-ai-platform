"""Native mlx-serve command construction and diagnostics."""

from __future__ import annotations

import subprocess

from .config import AppConfig


def build_command(config: AppConfig) -> list[str]:
    command = [
        str(config.engine.binary),
        "--model",
        str(config.model.path),
        "--serve",
        "--host",
        config.server.host,
        "--port",
        str(config.server.port),
        "--ctx-size",
        str(config.model.context_size),
        "--max-tokens",
        str(config.model.max_tokens),
        "--temp",
        str(config.engine.temperature),
        "--timeout",
        str(config.engine.stall_timeout_seconds),
        "--os-reserve-gib",
        str(config.engine.os_reserve_gib),
        "--no-pld",
    ]
    if not config.model.vision:
        command.append("--no-vision")
    return command


def runtime_version(config: AppConfig) -> str:
    if not config.engine.binary.is_file():
        return "missing"
    try:
        result = subprocess.run(
            [str(config.engine.binary), "--version"],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return "unavailable"
    for line in (result.stdout + result.stderr).splitlines():
        if line.startswith("mlx-serve "):
            return line.removeprefix("mlx-serve ").strip()
    return "unknown"

