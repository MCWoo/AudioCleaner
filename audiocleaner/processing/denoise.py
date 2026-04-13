"""Speech enhancement — reduces noise and reverb on the vocals stem via noisereduce."""

from __future__ import annotations

import numpy as np


class Denoiser:
    """Wraps noisereduce for noise and reverb reduction.

    Uses spectral gating to estimate and subtract stationary noise.
    Applied to the vocals stem after Demucs separation.

    Note: DeepFilterNet (deepfilternet) would give better reverb reduction
    but requires Rust to build and doesn't yet support Python 3.14 on Windows.
    Swap this implementation once that's resolved.
    """

    def preload(self) -> None:
        """Verify noisereduce is importable (no model weights to download)."""
        try:
            import noisereduce  # noqa: F401
        except ImportError:
            raise RuntimeError(
                "noisereduce is not installed. "
                "Run: pip install 'audiocleaner[denoise]'  "
                "or: pip install noisereduce"
            )

    def enhance(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Reduce noise and reverb from a speech signal.

        Args:
            audio: float32 array shape (2, samples) — stereo
            sr: sample rate of the input

        Returns:
            Enhanced audio, same shape (2, samples) and sample rate as input
        """
        import noisereduce as nr

        # stationary=True suits recordings with consistent background noise (HVAC,
        # room tone) and avoids a divide-by-zero in the non-stationary path that
        # produces NaN values in silent frequency bins.
        left = nr.reduce_noise(y=audio[0], sr=sr, stationary=True, prop_decrease=0.75)
        right = nr.reduce_noise(y=audio[1], sr=sr, stationary=True, prop_decrease=0.75)
        result = np.stack([left, right]).astype(np.float32)
        return np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
