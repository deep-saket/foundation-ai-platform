"""Typed configuration loaded from TOML."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8090
    startup_timeout_seconds: float = 900.0


@dataclass(frozen=True, slots=True)
class ModelConfig:
    path: Path
    source: str
    alias: str
    context_size: int = 32768
    max_tokens: int = 512
    vision: bool = True


@dataclass(frozen=True, slots=True)
class EngineConfig:
    binary: Path
    runtime_version: str = "26.10.1"
    temperature: float = 0.0
    stall_timeout_seconds: int = 600
    os_reserve_gib: int = 8


@dataclass(frozen=True, slots=True)
class FootprintConfig:
    estimated_weight_gib: float = 15.43
    workspace_gib: float = 6.0
    layers: int = 30
    kv_heads: int = 8
    head_dim: int = 256
    kv_element_bytes: float = 2.0


@dataclass(frozen=True, slots=True)
class AppConfig:
    server: ServerConfig
    model: ModelConfig
    engine: EngineConfig
    footprint: FootprintConfig
    source: Path

    @property
    def base_url(self) -> str:
        return f"http://{self.server.host}:{self.server.port}"


def _section(data: dict[str, Any], name: str) -> dict[str, Any]:
    value = data.get(name, {})
    if not isinstance(value, dict):
        raise ValueError(f"[{name}] must be a TOML table")
    return value


def _relative_path(source: Path, value: object) -> Path:
    path = Path(str(value)).expanduser()
    return path.resolve() if path.is_absolute() else (source.parent / path).resolve()


def load_config(path: str | Path) -> AppConfig:
    source = Path(path).expanduser().resolve()
    with source.open("rb") as handle:
        data = tomllib.load(handle)

    server = ServerConfig(**_section(data, "server"))
    model_values = _section(data, "model")
    engine_values = _section(data, "engine")
    footprint = FootprintConfig(**_section(data, "footprint"))
    if "path" not in model_values or "source" not in model_values:
        raise ValueError("[model].path and [model].source are required")
    if "binary" not in engine_values:
        raise ValueError("[engine].binary is required")

    model = ModelConfig(
        path=_relative_path(source, model_values.pop("path")),
        **model_values,
    )
    engine = EngineConfig(
        binary=_relative_path(source, engine_values.pop("binary")),
        **engine_values,
    )

    if server.host not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("DiffusionGemma is intentionally restricted to loopback")
    if not 1 <= server.port <= 65535:
        raise ValueError("server.port must be between 1 and 65535")
    if model.context_size < model.max_tokens or model.max_tokens < 1:
        raise ValueError("model token limits are inconsistent")
    if engine.os_reserve_gib < 2:
        raise ValueError("engine.os_reserve_gib must leave at least 2 GiB")

    return AppConfig(server, model, engine, footprint, source)


def default_config_path() -> Path:
    override = os.getenv("DIFFUSION_SERVING_CONFIG")
    if override:
        return Path(override).expanduser().resolve()
    return Path(__file__).resolve().parents[2] / "config" / "diffusion-serving.toml"

