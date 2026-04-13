"""Demucs source separation — extract vocals and other stems."""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch


MODEL_NAME = "htdemucs"


class VoiceIsolator:
    """Wraps Demucs htdemucs for source separation.

    Designed for segments up to ~2 minutes. The pipeline handles outer
    chunking and calls separate() once per chunk.
    """

    def __init__(self) -> None:
        self._model: torch.nn.Module | None = None

    def preload(self) -> None:
        """Load model weights now (lazy by default; call to warm up before processing)."""
        self._load_model()

    @property
    def samplerate(self) -> int:
        """Native sample rate of the model (44100 Hz for htdemucs)."""
        self._load_model()
        return self._model.samplerate  # type: ignore[union-attr]

    def _load_model(self) -> None:
        if self._model is not None:
            return
        from demucs.pretrained import get_model
        self._model = get_model(MODEL_NAME)
        self._model.eval()

    @staticmethod
    def download_models() -> None:
        """Pre-download Demucs model weights (called by `audiocleaner setup`)."""
        from demucs.pretrained import get_model
        get_model(MODEL_NAME)

    def separate(
        self,
        audio: np.ndarray,
        sr: int,
        progress_callback: Callable[[float], None] | None = None,
    ) -> dict[str, np.ndarray]:
        """
        Separate audio into stems.

        Args:
            audio: float32 array, shape (2, samples) — stereo
            sr: sample rate; resampled to 44100 internally if needed
            progress_callback: called with 1.0 on completion

        Returns:
            dict with keys "drums", "bass", "other", "vocals"
            each value is float32 array shape (2, samples) at model samplerate
        """
        from demucs.apply import apply_model

        self._load_model()

        if sr != self._model.samplerate:
            audio = _resample(audio, sr, self._model.samplerate)

        with torch.no_grad():
            tensor = torch.from_numpy(audio.copy()).unsqueeze(0)  # (1, 2, samples)
            stems = apply_model(
                self._model, tensor,
                shifts=1, split=True, overlap=0.25, progress=False,
            )  # (1, S, 2, samples)
            # .copy() detaches from the torch buffer so the tensors can be freed
            stems_np = stems.squeeze(0).cpu().numpy().copy()  # (S, 2, samples)
            del tensor, stems

        if progress_callback:
            progress_callback(1.0)

        return {name: stems_np[i] for i, name in enumerate(self._model.sources)}


def _resample(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    import torchaudio.functional as F
    tensor = torch.from_numpy(audio)
    return F.resample(tensor, orig_sr, target_sr).numpy()
