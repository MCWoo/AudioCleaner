"""SQLite job persistence with WAL mode."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from audiocleaner.models.job import Job

DB_PATH = Path.home() / ".audiocleaner" / "jobs.db"


class JobDB:
    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS jobs (
                    id              TEXT PRIMARY KEY,
                    status          TEXT NOT NULL DEFAULT 'queued',
                    input_path      TEXT NOT NULL,
                    output_path     TEXT,
                    config_json     TEXT NOT NULL DEFAULT '{}',
                    current_stage   TEXT,
                    progress        INTEGER DEFAULT 0,
                    error_message   TEXT,
                    created_at      TEXT NOT NULL,
                    completed_at    TEXT
                )
            """)

    def create(self, job: Job) -> Job:
        job.created_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO jobs
                   (id, status, input_path, output_path, config_json,
                    current_stage, progress, error_message, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    job.id, job.status, job.input_path, job.output_path,
                    job.config_json, job.current_stage, job.progress,
                    job.error_message, job.created_at,
                ),
            )
        return job

    def update(self, job: Job) -> None:
        with self._connect() as conn:
            conn.execute(
                """UPDATE jobs SET
                   status=?, current_stage=?, progress=?,
                   error_message=?, output_path=?, completed_at=?
                   WHERE id=?""",
                (
                    job.status, job.current_stage, job.progress,
                    job.error_message, job.output_path, job.completed_at,
                    job.id,
                ),
            )

    def get(self, job_id: str) -> Job | None:
        with self._connect() as conn:
            # Exact match first, then prefix match (so short IDs from `status` work)
            row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is None:
                rows = conn.execute(
                    "SELECT * FROM jobs WHERE id LIKE ?", (f"{job_id}%",)
                ).fetchall()
                if len(rows) == 1:
                    row = rows[0]
                elif len(rows) > 1:
                    raise ValueError(
                        f"Ambiguous job ID prefix '{job_id}' matches {len(rows)} jobs. "
                        "Use more characters."
                    )
        if row is None:
            return None
        return Job(**dict(row))

    def list_jobs(self, job_id: str | None = None, limit: int = 20) -> list[Job]:
        with self._connect() as conn:
            if job_id:
                rows = conn.execute(
                    "SELECT * FROM jobs WHERE id LIKE ? ORDER BY created_at DESC LIMIT ?",
                    (f"{job_id}%", limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)
                ).fetchall()
        return [Job(**dict(r)) for r in rows]
