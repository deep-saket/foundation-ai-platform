"""Verify the example sends raw, bounded PCM instead of a WAV container."""

import wave
from pathlib import Path

import pytest

from scripts.example_turn_detection import read_pcm


@pytest.mark.parametrize(("rate", "samples", "valid"), [(16000, 4000, True), (8000, 4000, False), (16000, 3999, False)])
def test_read_pcm(tmp_path: Path, rate: int, samples: int, valid: bool) -> None:
    pcm = b"\xff\x00" * samples
    path = tmp_path / "turn.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes(pcm)
    if valid:
        assert read_pcm(path) == pcm
    else:
        with pytest.raises(ValueError, match="WAV"):
            read_pcm(path)
