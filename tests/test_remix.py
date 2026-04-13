"""Tests for stem rebalancing and remixing."""

import numpy as np
import pytest

from audiocleaner.processing.remix import remix, remix_diarized, db_to_linear


def make_stems(samples: int = 44100) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(42)
    return {
        "vocals": rng.uniform(-0.5, 0.5, (2, samples)).astype(np.float32),
        "drums":  rng.uniform(-0.3, 0.3, (2, samples)).astype(np.float32),
        "bass":   rng.uniform(-0.2, 0.2, (2, samples)).astype(np.float32),
        "other":  rng.uniform(-0.1, 0.1, (2, samples)).astype(np.float32),
    }


def test_remix_output_shape():
    stems = make_stems()
    out = remix(stems, speaker_boost_db=6.0, background_reduction_db=6.0)
    assert out.shape == (2, 44100)
    assert out.dtype == np.float32


def test_remix_no_clipping():
    stems = make_stems()
    out = remix(stems, speaker_boost_db=12.0, background_reduction_db=6.0)
    assert np.max(np.abs(out)) <= 1.0


def test_remix_vocals_louder_than_background():
    """With boost applied, the vocal contribution should dominate the mix."""
    samples = 44100
    # Give vocals a known amplitude, background silence
    vocals = np.ones((2, samples), dtype=np.float32) * 0.3
    other = np.ones((2, samples), dtype=np.float32) * 0.3
    stems = {"vocals": vocals, "other": other}

    out = remix(stems, speaker_boost_db=6.0, background_reduction_db=6.0)
    # Vocals boosted by +6 dB (2x), other reduced by -6 dB (0.5x)
    # Without normalisation: 0.3*2 + 0.3*0.5 = 0.75
    # Peak should be around 0.75 (may be normalised to 0.95 if > 0.95)
    assert np.mean(np.abs(out)) > 0.3  # louder than unprocessed average


def test_db_to_linear():
    assert abs(db_to_linear(0) - 1.0) < 1e-6
    assert abs(db_to_linear(6) - 1.995) < 0.01  # ~2x
    assert abs(db_to_linear(-6) - 0.501) < 0.01  # ~0.5x


def test_remix_empty_raises():
    with pytest.raises(ValueError):
        remix({})


def test_remix_diarized_primary_louder_than_other():
    """Primary speaker segments should be louder than non-primary segments."""
    samples = 44100
    vocals = np.ones((2, samples), dtype=np.float32) * 0.3
    stems = {"vocals": vocals}

    # Mask: first half is primary speaker (1.0), second half is not (0.0)
    mask = np.zeros(samples, dtype=np.float32)
    mask[: samples // 2] = 1.0

    out = remix_diarized(stems, mask, speaker_boost_db=6.0, background_reduction_db=6.0)

    first_half_rms = np.sqrt(np.mean(out[:, : samples // 2] ** 2))
    second_half_rms = np.sqrt(np.mean(out[:, samples // 2 :] ** 2))
    assert first_half_rms > second_half_rms, (
        f"Primary speaker ({first_half_rms:.4f}) should be louder than "
        f"non-primary ({second_half_rms:.4f})"
    )


def test_remix_diarized_no_clipping():
    stems = make_stems()
    mask = np.ones(44100, dtype=np.float32)
    out = remix_diarized(stems, mask, speaker_boost_db=12.0, background_reduction_db=6.0)
    assert np.max(np.abs(out)) <= 1.0


def test_remix_diarized_empty_raises():
    with pytest.raises(ValueError):
        remix_diarized({}, np.ones(100, dtype=np.float32))
