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
