from pathlib import Path

from diffusion_serving.config import load_config
from diffusion_serving.runtime import build_command


def test_command_is_local_and_disables_inapplicable_pld() -> None:
    config_path = Path(__file__).parents[1] / "config" / "diffusion-serving.toml"
    config = load_config(config_path)
    command = build_command(config)
    assert command[command.index("--host") + 1] == "127.0.0.1"
    assert command[command.index("--port") + 1] == "8090"
    assert "--no-pld" in command
    assert "--no-vision" not in command

