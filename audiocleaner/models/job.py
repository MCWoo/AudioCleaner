"""Job state models."""

from enum import Enum

from pydantic import BaseModel


class JobStatus(str, Enum):
    queued = "queued"
    processing = "processing"
    completed = "completed"
    failed = "failed"
    cancelled = "cancelled"


class Job(BaseModel):
    id: str
    status: JobStatus = JobStatus.queued
    input_path: str
    output_path: str | None = None
    config_json: str = "{}"
    current_stage: str | None = None
    progress: int = 0  # 0–100
    error_message: str | None = None
    created_at: str = ""
    completed_at: str | None = None
