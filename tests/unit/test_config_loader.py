from __future__ import annotations

import os

import pytest

from llm_platform.schemas.config import DatabaseConfig, GatewayConfig, PlatformConfig
from llm_platform.utils.config_loader import ConfigLoader


def test_config_loader_applies_environment_override(monkeypatch, tmp_path):
    config_file = tmp_path / "platform.yaml"
    config_file.write_text("gateway:\n  port: 8000\n", encoding="utf-8")
    monkeypatch.setenv("LLM_PLATFORM__GATEWAY__PORT", "9100")

    config = ConfigLoader().load(config_file, PlatformConfig)

    assert config.gateway.port == 9100
    assert os.environ["LLM_PLATFORM__GATEWAY__PORT"] == "9100"


def test_database_config_builds_sqlite_and_postgres_urls():
    sqlite = DatabaseConfig(engine="sqlite", path="./data/platform.db")
    postgres = DatabaseConfig(
        engine="postgres",
        host="localhost",
        port=5432,
        database="llm_platform",
        username="user",
        password="secret",
    )

    assert sqlite.sqlalchemy_url.endswith("/data/platform.db")
    assert postgres.sqlalchemy_url == "postgresql+psycopg://user:secret@localhost:5432/llm_platform"


def test_database_config_escapes_credentials():
    postgres = DatabaseConfig(
        engine="postgres",
        host="localhost",
        database="model registry",
        username="user@example.com",
        password="p@ss/word",
    )

    assert postgres.sqlalchemy_url == (
        "postgresql+psycopg://user%40example.com:p%40ss%2Fword@localhost:5432/model+registry"
    )


def test_non_loopback_gateway_requires_api_key(monkeypatch):
    monkeypatch.delenv("LLM_PLATFORM_API_KEY", raising=False)

    with pytest.raises(ValueError, match="LLM_PLATFORM_API_KEY"):
        GatewayConfig(host="0.0.0.0")
