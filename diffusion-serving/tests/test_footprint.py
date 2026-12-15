from pathlib import Path

from diffusion_serving.config import load_config
from diffusion_serving.footprint import GIB, estimate


def test_profile_fits_64_gib_mac() -> None:
    config_path = Path(__file__).parents[1] / "config" / "diffusion-serving.toml"
    plan = estimate(load_config(config_path), memory_bytes=64 * GIB)
    assert plan.fits_safely
    assert plan.context_tokens == 32768
    assert plan.headroom_gib > 20

