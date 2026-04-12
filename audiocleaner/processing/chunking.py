"""Chunking utilities — split audio into overlapping chunks and stitch results."""

from __future__ import annotations

import numpy as np


def split_chunks(
    audio: np.ndarray,
    chunk_duration_s: float,
    overlap_s: float,
    sr: int,
) -> list[tuple[int, int, np.ndarray]]:
    """
    Split audio into overlapping chunks.

    Returns list of (start_sample, end_sample, chunk_audio).
    """
    chunk_samples = int(chunk_duration_s * sr)
    overlap_samples = int(overlap_s * sr)
    step_samples = chunk_samples - overlap_samples
    total_samples = audio.shape[-1]

    chunks = []
    for start in range(0, total_samples, step_samples):
        end = min(start + chunk_samples, total_samples)
        chunk = audio[:, start:end] if audio.ndim == 2 else audio[start:end]
        chunks.append((start, end, chunk))

    return chunks


def stitch_chunks(
    chunk_results: list[tuple[int, int, np.ndarray]],
    total_samples: int,
    overlap_s: float,
    sr: int,
) -> np.ndarray:
    """
    Stitch processed chunks back together with overlap-add and linear crossfade.
    """
    overlap_samples = int(overlap_s * sr)
    channels = chunk_results[0][2].shape[0] if chunk_results[0][2].ndim == 2 else 1

    output = np.zeros((channels, total_samples) if channels > 1 else total_samples, dtype=np.float32)
    weight = np.zeros(total_samples, dtype=np.float32)

    for idx, (start, end, chunk) in enumerate(chunk_results):
        actual_len = end - start
        window = np.ones(actual_len, dtype=np.float32)

        if idx > 0:
            fade_in = min(overlap_samples, actual_len)
            window[:fade_in] = np.linspace(0, 1, fade_in)
        if idx < len(chunk_results) - 1:
            fade_out = min(overlap_samples, actual_len)
            window[-fade_out:] = np.linspace(1, 0, fade_out)

        if channels > 1:
            output[:, start:end] += chunk[:, :actual_len] * window[np.newaxis, :]
        else:
            output[start:end] += chunk[:actual_len] * window

        weight[start:end] += window

    weight = np.maximum(weight, 1e-8)
    if channels > 1:
        output /= weight[np.newaxis, :]
    else:
        output /= weight

    return output
