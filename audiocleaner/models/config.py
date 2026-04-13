"""Pydantic config models for processing jobs."""

from enum import Enum

from pydantic import BaseModel


class OutputFormat(str, Enum):
    mp3 = "mp3"
    wav = "wav"
    flac = "flac"


class ProcessingMode(str, Enum):
    enhance_speaker = "enhance_speaker"


class ProcessingConfig(BaseModel):
    mode: ProcessingMode = ProcessingMode.enhance_speaker
    speaker_boost_db: float = 6.0
    background_reduction_db: float = 6.0
    output_format: OutputFormat = OutputFormat.mp3
    output_bitrate: int = 192
    chunk_duration_s: float = 30.0
    chunk_overlap_s: float = 5.0
    # Diarization settings (all optional — defaults keep existing behavior)
    diarize: bool = False
    hf_token: str | None = None
    speaker_id: str | None = None  # None = auto-detect primary by talk time


class ProgressUpdate(BaseModel):
    stage: str
    stage_index: int
    stage_total: int
    stage_pct: float  # 0.0–1.0 within the current stage
    overall_pct: float  # 0.0–1.0 across all stages
    elapsed_s: float
    eta_s: float | None = None
