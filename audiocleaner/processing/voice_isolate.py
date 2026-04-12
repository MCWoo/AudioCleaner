"""Chunked Demucs source separation — extract vocals and other stems."""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch


# Outer chunk size for RAM management and progress reporting.
# Demucs handles its own inner chunking (~7.8s segments) via split=True.
CHUNK_DURATION_S = 120.0   # 2-minute outer chunks
CHUNK_OVERLAP_S = 5.0
MODEL_NAME = "htdemucs"


class VoiceIsolator:
    """Wraps Demucs htdemucs for chunked CPU source separation."""

    def __init__(self) -> None:
        self._model: torch.nn.Module | None = None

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
        Separate audio into stems using chunked Demucs inference.

        Outer chunks (2 min) manage RAM and drive the progress callback.
        Within each chunk, apply_model(split=True) handles Demucs's internal
        ~7.8-second segment limit automatically.

        Args:
            audio: float32 array, shape (2, samples) — stereo
            sr: sample rate (Demucs expects 44100)
            progress_callback: called with 0.0–1.0 as each chunk completes

        Returns:
            dict with keys like "vocals", "drums", "bass", "other"
            each value is float32 array shape (2, samples)
        """
        from demucs.apply import apply_model

        self._load_model()

        # Resample to Demucs native rate if needed
        target_sr = self._model.samplerate
        if sr != target_sr:
            audio = _resample(audio, sr, target_sr)
            sr = target_sr

        chunk_samples = int(CHUNK_DURATION_S * sr)
        overlap_samples = int(CHUNK_OVERLAP_S * sr)
        step_samples = chunk_samples - overlap_samples
        total_samples = audio.shape[1]

        # Build chunk start positions
        starts = list(range(0, total_samples, step_samples))
        n_chunks = len(starts)

        stem_names = self._model.sources  # e.g. ["drums", "bass", "other", "vocals"]
        # Accumulate output with overlap-add
        output = np.zeros((len(stem_names), 2, total_samples), dtype=np.float32)
        weight = np.zeros(total_samples, dtype=np.float32)

        for i, start in enumerate(starts):
            end = min(start + chunk_samples, total_samples)
            chunk = audio[:, start:end]

            # Pad last chunk if shorter than chunk_samples
            pad_len = chunk_samples - chunk.shape[1]
            if pad_len > 0:
                chunk = np.pad(chunk, ((0, 0), (0, pad_len)))

            # apply_model with split=True — Demucs handles its ~7.8s internal segments
            with torch.no_grad():
                tensor = torch.from_numpy(chunk.copy()).unsqueeze(0)  # (1, 2, samples)
                stems = apply_model(
                    self._model, tensor,
                    shifts=1, split=True, overlap=0.25, progress=False,
                )  # (1, S, 2, samples)
                stems_np = stems.squeeze(0).cpu().numpy()  # (S, 2, samples)

            # Linear crossfade window for overlap-add stitching between outer chunks
            actual_len = end - start
            window = np.ones(actual_len, dtype=np.float32)
            if i > 0:
                fade_in = min(overlap_samples, actual_len)
                window[:fade_in] = np.linspace(0, 1, fade_in)
            if end < total_samples:
                fade_out = min(overlap_samples, actual_len)
                window[-fade_out:] = np.linspace(1, 0, fade_out)

            output[:, :, start:end] += stems_np[:, :, :actual_len] * window[np.newaxis, np.newaxis, :]
            weight[start:end] += window

            if progress_callback:
                progress_callback((i + 1) / n_chunks)

        # Normalize by accumulated weights
        weight = np.maximum(weight, 1e-8)
        output /= weight[np.newaxis, np.newaxis, :]

        return {name: output[i] for i, name in enumerate(stem_names)}


def _resample(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Simple resampling using torchaudio."""
    import torchaudio.functional as F
    tensor = torch.from_numpy(audio)
    resampled = F.resample(tensor, orig_sr, target_sr)
    return resampled.numpy()
