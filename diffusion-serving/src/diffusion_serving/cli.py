"""Operator CLI for planning, serving, diagnosis, and benchmarking."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from .config import default_config_path, load_config
from .footprint import estimate
from .runtime import build_command, runtime_version


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="diffusion-serve")
    parser.add_argument("--config", type=Path, default=default_config_path())
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("plan", help="show the unified-memory plan")
    commands.add_parser("doctor", help="validate host, runtime, model, and sizing")
    commands.add_parser("command", help="print the native server command")
    commands.add_parser("serve", help="exec the native OpenAI-compatible server")
    benchmark = commands.add_parser("benchmark", help="benchmark chat completions")
    benchmark.add_argument("--requests", type=int, default=3)
    benchmark.add_argument("--max-tokens", type=int, default=128)
    benchmark.add_argument(
        "--prompt",
        default="Explain unified memory on Apple Silicon in one concise paragraph.",
    )
    return parser


def _request(url: str, payload: dict[str, object], timeout: int = 900) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def _benchmark(args: argparse.Namespace, config_path: Path) -> int:
    config = load_config(config_path)
    latencies: list[float] = []
    token_counts: list[int] = []
    samples: list[str] = []
    url = f"{config.base_url}/v1/chat/completions"
    payload = {
        "model": config.model.alias,
        "messages": [{"role": "user", "content": args.prompt}],
        "max_tokens": args.max_tokens,
        "temperature": 0,
        "stream": False,
    }
    for _ in range(args.requests):
        started = time.perf_counter()
        body = _request(url, payload)
        latencies.append(time.perf_counter() - started)
        usage = body.get("usage", {})
        token_counts.append(int(usage.get("completion_tokens", 0)))
        choices = body.get("choices", [])
        if choices:
            samples.append(str(choices[0].get("message", {}).get("content", "")))
    total_seconds = sum(latencies)
    total_tokens = sum(token_counts)
    print(json.dumps({
        "model": config.model.alias,
        "requests": args.requests,
        "max_tokens": args.max_tokens,
        "completion_tokens": total_tokens,
        "mean_tokens_per_second": round(total_tokens / total_seconds, 3),
        "latency_mean_seconds": round(statistics.mean(latencies), 3),
        "latency_p50_seconds": round(statistics.median(latencies), 3),
        "latency_min_seconds": round(min(latencies), 3),
        "latency_max_seconds": round(max(latencies), 3),
        "sample": samples[-1] if samples else "",
    }, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    config = load_config(args.config)
    if args.command == "plan":
        plan = estimate(config)
        print(json.dumps(plan.as_dict(), indent=2))
        return 0 if plan.fits_safely else 2
    if args.command == "doctor":
        version = runtime_version(config)
        plan = estimate(config)
        checks = {
            "apple_silicon": plan.host == "Darwin arm64",
            "loopback_only": config.server.host in {"127.0.0.1", "localhost", "::1"},
            "runtime": version,
            "runtime_matches_pin": version == config.engine.runtime_version,
            "model": "present" if config.model.path.is_dir() else "missing",
            "model_config": (config.model.path / "config.json").is_file(),
            "model_weights": any(config.model.path.glob("*.safetensors")),
            "safe_memory_footprint": plan.fits_safely,
        }
        print(json.dumps(checks, indent=2))
        failed = {False, "missing", "unavailable"}
        return 0 if all(value not in failed for value in checks.values()) else 2
    if args.command == "command":
        print(" ".join(build_command(config)))
        return 0
    if args.command == "serve":
        command = build_command(config)
        os.execv(command[0], command)
    if args.command == "benchmark":
        try:
            return _benchmark(args, args.config)
        except (urllib.error.URLError, TimeoutError) as exc:
            print(f"benchmark failed: {exc}", file=sys.stderr)
            return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
