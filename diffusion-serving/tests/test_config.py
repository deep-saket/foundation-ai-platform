from pathlib import Path

import pytest

from diffusion_serving.config import load_config


def _write_config(path: Path, host: str = "127.0.0.1") -> None:
    path.write_text(
        f"""
[server]
host = "{host}"
port = 8090

[model]
path = "../model"
source = "org/model"
alias = "model"
context_size = 4096
max_tokens = 256

[engine]
binary = "../bin/server"
os_reserve_gib = 8

[footprint]
"""
    )


def test_paths_are_resolved_relative_to_config(tmp_path: Path) -> None:
    config_path = tmp_path / "config" / "server.toml"
    config_path.parent.mkdir()
    _write_config(config_path)
    config = load_config(config_path)
    assert config.model.path == (tmp_path / "model").resolve()
    assert config.engine.binary == (tmp_path / "bin" / "server").resolve()


def test_non_loopback_bind_is_rejected(tmp_path: Path) -> None:
    config_path = tmp_path / "server.toml"
    _write_config(config_path, host="0.0.0.0")
    with pytest.raises(ValueError, match="loopback"):
        load_config(config_path)

