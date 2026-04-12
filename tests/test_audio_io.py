"""Tests for AudioIO — load, inspect, save."""

import numpy as np
import pytest
from pathlib import Path

from audiocleaner.processing.audio_io import AudioIO


RESOURCES = Path(__file__).parent.parent / "resources"


@pytest.mark.parametrize("fname", list(RESOURCES.glob("*.mp3")))
def test_inspect_sample_files(fname):
    meta = AudioIO.inspect(fname)
    assert meta["duration_s"] > 1.0
    assert meta["sample_rate"] > 0
    assert meta["channels"] in (1, 2)
    assert 0.0 <= meta["clipping_pct"] <= 100.0


@pytest.mark.parametrize(
    "fname",
    # Only load files < 20 MB to keep tests fast; large files are covered by inspect test
    [f for f in RESOURCES.glob("*.mp3") if f.stat().st_size < 20 * 1024 * 1024],
)
def test_load_returns_stereo_float32(fname):
    audio, sr = AudioIO.load(fname)
    assert audio.ndim == 2
    assert audio.shape[0] == 2  # stereo
    assert audio.dtype == np.float32
    assert sr > 0


def test_save_and_reload(tmp_path):
    # Generate a short sine wave
    sr = 44100
    duration = 2.0
    t = np.linspace(0, duration, int(sr * duration), endpoint=False).astype(np.float32)
    audio = np.stack([np.sin(2 * np.pi * 440 * t), np.sin(2 * np.pi * 440 * t)])

    # Save as WAV
    out = tmp_path / "test.wav"
    AudioIO.save(audio, out, sr)
    assert out.exists()

    # Reload and compare
    audio2, sr2 = AudioIO.load(out)
    assert sr2 == sr
    assert audio2.shape == audio.shape
    np.testing.assert_allclose(audio, audio2, atol=1e-5)
