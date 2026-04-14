"""Stem rebalancing and remixing — boost vocals, attenuate background, mix back."""

from __future__ import annotations

import numpy as np


def db_to_linear(db: float) -> float:
    return 10 ** (db / 20.0)


def remix(
    stems: dict[str, np.ndarray],
    speaker_boost_db: float = 6.0,
    background_reduction_db: float = 6.0,
) -> np.ndarray:
    """
    Rebalance stems and mix into a single output track.

    Vocals are boosted, all other stems are reduced.
    The result is re-normalised to avoid clipping.

    Args:
        stems: dict of stem_name → float32 (2, samples) arrays
        speaker_boost_db: how much to boost the vocals stem (positive = louder)
        background_reduction_db: how much to reduce non-vocals stems (positive = quieter)

    Returns:
        Mixed audio, float32 (2, samples), peak-normalised to 0.95
    """
    vocal_gain = db_to_linear(speaker_boost_db)
    bg_gain = db_to_linear(-background_reduction_db)  # attenuation

    # Build the mix
    mixed: np.ndarray | None = None
    for name, audio in stems.items():
        gain = vocal_gain if name == "vocals" else bg_gain
        weighted = audio * gain
        mixed = weighted if mixed is None else mixed + weighted

    if mixed is None:
        raise ValueError("No stems provided to remix()")

    # Peak-normalise to 0.95 to avoid hard clipping
    peak = np.max(np.abs(mixed))
    if peak > 0.95:
        mixed *= 0.95 / peak

    return mixed


def remix_diarized(
    stems: dict[str, np.ndarray],
    speaker_mask: np.ndarray,
    speaker_boost_db: float = 6.0,
    background_reduction_db: float = 6.0,
) -> np.ndarray:
    """Remix with per-sample speaker-aware gain on the vocals stem.

    Where speaker_mask=1.0 (primary speaker active):
        vocals gain = db_to_linear(speaker_boost_db)   (same as remix())
    Where speaker_mask=0.0 (other speaker or silence):
        vocals gain = 1.0 (unity — audible but not boosted)

    Background (non-vocals) stems are always attenuated by background_reduction_db.
    The mask's fade values provide smooth interpolation between states.

    Args:
        stems: dict of stem_name → float32 (2, samples) arrays
        speaker_mask: float32 (samples,) array, values in [0, 1]
        speaker_boost_db: max boost applied to primary speaker vocals
        background_reduction_db: attenuation applied to non-vocals stems

    Returns:
        Mixed audio, float32 (2, samples), peak-normalised to 0.95
    """
    vocal_peak_gain = db_to_linear(speaker_boost_db)
    bg_gain = db_to_linear(-background_reduction_db)

    # Trim or pad mask to match actual stem length (Demucs overlap-add can
    # return a slightly different sample count than the time-based estimate)
    n_samples = next(iter(stems.values())).shape[-1]
    if speaker_mask.shape[0] > n_samples:
        speaker_mask = speaker_mask[:n_samples]
    elif speaker_mask.shape[0] < n_samples:
        speaker_mask = np.pad(speaker_mask, (0, n_samples - speaker_mask.shape[0]))

    # Broadcast mask to stereo: (1, samples) for vocals multiplication
    mask_2d = speaker_mask[np.newaxis, :]  # (1, samples)

    # Vocal gain interpolates from 1.0 (unity) to vocal_peak_gain via the mask
    vocal_gain_envelope = 1.0 + (vocal_peak_gain - 1.0) * mask_2d  # (1, samples)

    mixed: np.ndarray | None = None
    for name, audio in stems.items():
        if name == "vocals":
            weighted = audio * vocal_gain_envelope
        else:
            weighted = audio * bg_gain
        mixed = weighted if mixed is None else mixed + weighted

    if mixed is None:
        raise ValueError("No stems provided to remix_diarized()")

    # Peak-normalise to 0.95
    peak = np.max(np.abs(mixed))
    if peak > 0.95:
        mixed *= 0.95 / peak

    return mixed
