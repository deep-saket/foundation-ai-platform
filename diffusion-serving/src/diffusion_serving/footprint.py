"""Conservative unified-memory plan for DiffusionGemma on Apple Silicon."""

from __future__ import annotations

import platform
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import AppConfig

GIB = 1024**3


def _sysctl(name: str) -> str:
    try:
        return subprocess.run(
            ["sysctl", "-n", name],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
    except (FileNotFoundError, subprocess.SubprocessError):
        return ""


def _model_bytes(path: Path) -> int:
    if not path.is_dir():
        return 0
    return sum(item.stat().st_size for item in path.glob("*.safetensors"))


@dataclass(frozen=True, slots=True)
class Footprint:
    host: str
    chip: str
    unified_memory_gib: float
    weights_gib: float
    kv_cache_gib: float
    workspace_gib: float
    runtime_gib: float
    serving_total_gib: float
    os_reserve_gib: float
    projected_total_gib: float
    headroom_gib: float
    fits_safely: bool
    context_tokens: int

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def estimate(config: AppConfig, memory_bytes: int | None = None) -> Footprint:
    spec = config.footprint
    detected = int(_sysctl("hw.memsize") or 0)
    memory_gib = (memory_bytes if memory_bytes is not None else detected) / GIB
    actual_bytes = _model_bytes(config.model.path)
    weights = actual_bytes / GIB if actual_bytes else spec.estimated_weight_gib
    kv_per_token = 2 * spec.layers * spec.kv_heads * spec.head_dim * spec.kv_element_bytes
    kv_cache = kv_per_token * config.model.context_size / GIB
    runtime = 0.5
    serving_total = weights + kv_cache + spec.workspace_gib + runtime
    projected = serving_total + config.engine.os_reserve_gib
    headroom = memory_gib - projected
    return Footprint(
        host=f"{platform.system()} {platform.machine()}",
        chip=_sysctl("machdep.cpu.brand_string") or platform.processor() or "unknown",
        unified_memory_gib=round(memory_gib, 2),
        weights_gib=round(weights, 2),
        kv_cache_gib=round(kv_cache, 2),
        workspace_gib=spec.workspace_gib,
        runtime_gib=runtime,
        serving_total_gib=round(serving_total, 2),
        os_reserve_gib=float(config.engine.os_reserve_gib),
        projected_total_gib=round(projected, 2),
        headroom_gib=round(headroom, 2),
        fits_safely=headroom >= 0,
        context_tokens=config.model.context_size,
    )

