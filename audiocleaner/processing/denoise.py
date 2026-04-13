"""DeepFilterNet speech enhancement — reduces noise and reverb on the vocals stem."""

from __future__ import annotations

import numpy as np
import torch


class Denoiser:
    """Wraps DeepFilterNet2 for speech enhancement (noise + reverb reduction).

    Applied to the vocals stem after Demucs separation. Resamples to the
    model's native 48 kHz, enhances, then resamples back.
    """

    def __init__(self) -> None:
        self._model = None
        self._df_state = None

    def preload(self) -> None:
        """Load model weights now (lazy by default)."""
        self._load_model()

    def _load_model(self) -> None:
        if self._model is not None:
            return
        try:
            from df.enhance import init_df
        except ImportError:
            raise RuntimeError(
                "deepfilternet is not installed. "
                "Run: pip install 'audiocleaner[denoise]'  "
                "or: pip install deepfilternet"
            )
        self._model, self._df_state, _ = init_df()
        self._model.eval()

    @property
    def samplerate(self) -> int:
        """Native sample rate of the model (48000 Hz for DeepFilterNet2)."""
        self._load_model()
        return self._df_state.sr()

    def enhance(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Remove noise and reverb from a speech signal.

        Args:
            audio: float32 array shape (2, samples) — stereo
            sr: sample rate of the input

        Returns:
            Enhanced audio, same shape (2, samples) and sample rate as input
        """
        from df.enhance import enhance

        self._load_model()
        target_sr = self._df_state.sr()

        # Resample to model's native rate if needed
        work = _resample(audio, sr, target_sr) if sr != target_sr else audio

        tensor = torch.from_numpy(work.copy())  # (2, samples)
        with torch.no_grad():
            enhanced = enhance(self._model, self._df_state, tensor)

        result = enhanced.numpy()

        # Resample back to original rate
        if sr != target_sr:
            result = _resample(result, target_sr, sr)

        return result.astype(np.float32)


def _resample(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    import torchaudio.functional as F
    tensor = torch.from_numpy(audio)
    return F.resample(tensor, orig_sr, target_sr).numpy()
