"""Speaker diarization — identify who speaks when using pyannote.audio."""

from __future__ import annotations

import os
import subprocess
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Suppress expected warnings from pyannote.audio / torchcodec on this platform.
# torchcodec is not required — we pass pre-decoded waveforms. Filter by source
# module because the message starts with a newline, breaking re.match patterns.
warnings.filterwarnings("ignore", category=UserWarning, module=r"pyannote\.audio\.core\.io")
# Harmless pooling warning on short audio segments inside pyannote models.
warnings.filterwarnings("ignore", category=UserWarning, module=r"pyannote\.audio\.models\.blocks\.pooling")


@dataclass
class SpeakerSegment:
    """A single speaker turn."""
    speaker: str
    start_s: float
    end_s: float

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


@dataclass
class SpeakerTimeline:
    """Full diarization result for an audio file."""
    segments: list[SpeakerSegment]
    primary_speaker: str
    speaker_durations: dict[str, float]  # speaker_id -> total seconds spoken

    def to_dict(self) -> dict:
        return {
            "primary_speaker": self.primary_speaker,
            "speaker_durations": self.speaker_durations,
            "segments": [
                {"speaker": s.speaker, "start_s": s.start_s, "end_s": s.end_s}
                for s in self.segments
            ],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "SpeakerTimeline":
        segments = [
            SpeakerSegment(speaker=s["speaker"], start_s=s["start_s"], end_s=s["end_s"])
            for s in data["segments"]
        ]
        return cls(
            segments=segments,
            primary_speaker=data["primary_speaker"],
            speaker_durations=data["speaker_durations"],
        )

    def get_speaker_mask(
        self,
        start_s: float,
        duration_s: float,
        sr: int,
        speaker: str | None = None,
    ) -> np.ndarray:
        """Return a float32 gain envelope for a chunk window.

        Values are 1.0 where the target speaker is active, 0.0 elsewhere.
        A 5ms linear fade is applied at each segment boundary to prevent clicks.

        Args:
            start_s: chunk start time in the original file (seconds)
            duration_s: chunk duration (seconds)
            sr: sample rate of the chunk
            speaker: speaker ID to mask for; defaults to primary_speaker

        Returns:
            float32 array of shape (samples,)
        """
        target = speaker if speaker is not None else self.primary_speaker
        n_samples = int(duration_s * sr)
        mask = np.zeros(n_samples, dtype=np.float32)
        end_s = start_s + duration_s
        fade_samples = max(1, int(0.005 * sr))  # 5ms fade

        for seg in self.segments:
            if seg.speaker != target:
                continue
            # Clip segment to this chunk's window
            seg_start = max(seg.start_s, start_s)
            seg_end = min(seg.end_s, end_s)
            if seg_start >= seg_end:
                continue

            i_start = int((seg_start - start_s) * sr)
            i_end = int((seg_end - start_s) * sr)
            i_start = max(0, i_start)
            i_end = min(n_samples, i_end)

            mask[i_start:i_end] = 1.0

            # Fade in at segment start
            fade_end = min(i_start + fade_samples, i_end)
            n_fade = fade_end - i_start
            if n_fade > 0:
                mask[i_start:fade_end] = np.linspace(0.0, 1.0, n_fade)

            # Fade out at segment end
            fade_start = max(i_end - fade_samples, i_start)
            n_fade = i_end - fade_start
            if n_fade > 0:
                mask[fade_start:i_end] = np.linspace(1.0, 0.0, n_fade)

        return mask


class SpeakerDiarizer:
    """Wraps pyannote.audio speaker-diarization-3.1 for full-file diarization.

    Decodes the audio to 16kHz mono before running, so RAM scales with
    duration at ~3.5 MB/min regardless of original format or sample rate.
    """

    MODEL_ID = "pyannote/speaker-diarization-3.1"

    def __init__(self, hf_token: str | None = None) -> None:
        # Token resolution: explicit arg → env var → huggingface-cli cache
        self._hf_token = (
            hf_token
            or os.environ.get("HF_TOKEN")
            or self._read_cached_token()
        )
        self._pipeline = None

    @staticmethod
    def _read_cached_token() -> str | None:
        token_path = Path.home() / ".cache" / "huggingface" / "token"
        if token_path.exists():
            return token_path.read_text().strip() or None
        return None

    def preload(self) -> None:
        """Load the pyannote pipeline. Raises RuntimeError with clear instructions
        if pyannote.audio is not installed or the HF token is missing/invalid."""
        self._load_pipeline()

    def _load_pipeline(self) -> None:
        if self._pipeline is not None:
            return

        try:
            from pyannote.audio import Pipeline
        except ImportError:
            raise RuntimeError(
                "pyannote.audio is not installed.\n\n"
                "Run: pip install 'audiocleaner[diarize]'\n"
                "  or: pip install pyannote.audio"
            )

        if not self._hf_token:
            raise RuntimeError(
                "Speaker diarization requires a HuggingFace access token.\n\n"
                "1. Accept ALL model licenses (each requires a separate click):\n"
                "   https://huggingface.co/pyannote/speaker-diarization-3.1\n"
                "   https://huggingface.co/pyannote/segmentation-3.0\n"
                "   https://huggingface.co/pyannote/speaker-diarization-community-1\n\n"
                "2. Create an access token:\n"
                "   https://huggingface.co/settings/tokens\n\n"
                "3. Provide it via one of:\n"
                "   --hf-token YOUR_TOKEN\n"
                "   $env:HF_TOKEN = 'YOUR_TOKEN'  (PowerShell)\n"
                "   huggingface-cli login"
            )

        try:
            self._pipeline = Pipeline.from_pretrained(
                self.MODEL_ID, token=self._hf_token
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to load pyannote speaker diarization model: {e}\n\n"
                "Check that your HuggingFace token is valid and you have accepted\n"
                "ALL model licenses:\n"
                "  https://huggingface.co/pyannote/speaker-diarization-3.1\n"
                "  https://huggingface.co/pyannote/segmentation-3.0\n"
                "  https://huggingface.co/pyannote/speaker-diarization-community-1"
            ) from e

    def diarize(
        self,
        audio_path: Path,
        progress_callback=None,
    ) -> SpeakerTimeline:
        """Run speaker diarization on the full audio file.

        Decodes to 16kHz mono via ffmpeg (RAM-efficient even for 2-hour files),
        then runs pyannote.audio to produce a global speaker timeline.

        Args:
            audio_path: path to any audio file (MP3, WAV, FLAC, etc.)
            progress_callback: optional callable(float) called with 1.0 on completion

        Returns:
            SpeakerTimeline with primary speaker auto-detected by talk time
        """
        self._load_pipeline()

        # Decode to 16kHz mono float32 via ffmpeg
        from audiocleaner.processing.audio_io import _ffmpeg_exe
        ffmpeg = _ffmpeg_exe()
        proc = subprocess.run(
            [ffmpeg, "-v", "error",
             "-i", str(audio_path),
             "-ac", "1", "-ar", "16000",
             "-f", "f32le", "-acodec", "pcm_f32le", "-"],
            capture_output=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg decode failed: {proc.stderr.decode()}")

        raw = np.frombuffer(proc.stdout, dtype=np.float32).copy()
        import torch
        waveform = torch.from_numpy(raw).unsqueeze(0)  # (1, samples)

        result = self._pipeline({"waveform": waveform, "sample_rate": 16000})
        # pyannote.audio 3.3+ wraps the Annotation in a DiarizeOutput object
        annotation = result.speaker_diarization if hasattr(result, "speaker_diarization") else result

        # Build segment list
        segments: list[SpeakerSegment] = []
        for turn, _, speaker in annotation.itertracks(yield_label=True):
            segments.append(SpeakerSegment(
                speaker=speaker,
                start_s=turn.start,
                end_s=turn.end,
            ))

        # Compute per-speaker totals and pick primary speaker
        speaker_durations: dict[str, float] = {}
        for seg in segments:
            speaker_durations[seg.speaker] = (
                speaker_durations.get(seg.speaker, 0.0) + seg.duration_s
            )

        if not speaker_durations:
            # No speech detected — return empty timeline with a placeholder
            primary = "SPEAKER_00"
            speaker_durations[primary] = 0.0
        else:
            primary = max(speaker_durations, key=lambda s: speaker_durations[s])

        if progress_callback:
            progress_callback(1.0)

        return SpeakerTimeline(
            segments=segments,
            primary_speaker=primary,
            speaker_durations=speaker_durations,
        )
