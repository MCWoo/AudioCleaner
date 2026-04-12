"""PipelineService — orchestrates the full audio enhancement pipeline."""

from __future__ import annotations

import signal
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from audiocleaner.db.sqlite import JobDB
from audiocleaner.models.config import ProcessingConfig
from audiocleaner.models.job import Job, JobStatus
from audiocleaner.processing.audio_io import AudioIO
from audiocleaner.processing.remix import remix
from audiocleaner.processing.voice_isolate import VoiceIsolator

console = Console()

# Work directory for intermediate artifacts
WORK_DIR = Path.home() / ".audiocleaner" / "work"


class PipelineService:
    def __init__(self, quiet: bool = False, json_output: bool = False) -> None:
        self.quiet = quiet
        self.json_output = json_output
        self.db = JobDB()
        self._cancelled = False

    def run(
        self,
        input_path: Path,
        output_path: Path,
        config: ProcessingConfig,
        preview: bool = True,
    ) -> None:
        """Run the full enhancement pipeline with optional A/B preview."""
        input_path = Path(input_path)
        output_path = Path(output_path)

        # Validate input
        self._validate_input(input_path)

        # Show file info
        if not self.quiet:
            meta = AudioIO.inspect(input_path)
            duration_min = meta["duration_s"] / 60
            estimated_min = meta["duration_s"] / 60 * 0.75  # rough: 0.75x real-time on CPU
            console.print(f"\n  [bold]File:[/bold]     {input_path.name}")
            console.print(f"  [bold]Duration:[/bold] {meta['duration_s']:.0f}s ({duration_min:.1f} min)")
            console.print(f"  [bold]Mode:[/bold]     Enhance primary speaker (+{config.speaker_boost_db:.0f} dB)")
            console.print(f"  [bold]Output:[/bold]   {output_path.name}")
            console.print(f"  [bold]Est. time:[/bold] ~{estimated_min:.0f} minutes on CPU\n")
            if meta["clipping_pct"] > 5:
                console.print(f"  [yellow]⚠ Clipping detected ({meta['clipping_pct']:.1f}% of samples)[/yellow]\n")

        # A/B preview
        if preview and not self.quiet:
            approved = self._run_preview(input_path, output_path, config)
            if not approved:
                return

        # Create job
        job_id = str(uuid.uuid4())
        job = Job(
            id=job_id,
            status=JobStatus.queued,
            input_path=str(input_path),
            output_path=str(output_path),
            config_json=config.model_dump_json(),
        )
        self.db.create(job)

        # Set up Ctrl+C handler
        original_handler = signal.getsignal(signal.SIGINT)
        def _cancel(sig, frame):
            self._cancelled = True
            console.print("\n[yellow]Cancelling... saving progress.[/yellow]")
        signal.signal(signal.SIGINT, _cancel)

        try:
            self._process(job, input_path, output_path, config)
        finally:
            signal.signal(signal.SIGINT, original_handler)

    def resume(self, job_id: str) -> None:
        """Resume an interrupted job."""
        job = self.db.get(job_id)
        if job is None:
            console.print(f"[red]Job not found:[/red] {job_id}")
            return
        if job.status == JobStatus.completed:
            console.print(f"[green]Job already completed.[/green] Output: {job.output_path}")
            return

        config = ProcessingConfig.model_validate_json(job.config_json)
        self._process(job, Path(job.input_path), Path(job.output_path), config)

    def _validate_input(self, path: Path) -> None:
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if path.suffix.lower() not in AudioIO.SUPPORTED_FORMATS:
            raise ValueError(f"Unsupported format: {path.suffix}. Use: {AudioIO.SUPPORTED_FORMATS}")

        # Check disk space (rough: need ~3x input size for temp files)
        import shutil
        free = shutil.disk_usage(path.parent).free
        needed = path.stat().st_size * 3
        if free < needed:
            raise RuntimeError(
                f"Low disk space. Need ~{needed//1_000_000} MB free, "
                f"have {free//1_000_000} MB."
            )

    def _run_preview(
        self,
        input_path: Path,
        output_path: Path,
        config: ProcessingConfig,
    ) -> bool:
        """Process a 30-second preview segment. Returns True to proceed."""
        console.print("[bold]Generating 30-second preview...[/bold]")
        console.print("(Press Enter to skip preview, or wait for it to complete)\n")

        meta = AudioIO.inspect(input_path)
        duration = meta["duration_s"]

        # Pick a representative segment from 30% into the file
        preview_start_s = max(0, duration * 0.3)
        preview_duration_s = min(30.0, duration - preview_start_s)

        preview_out = output_path.with_stem(output_path.stem + "_preview")

        try:
            audio, sr = AudioIO.load(input_path)
            start_sample = int(preview_start_s * sr)
            end_sample = int((preview_start_s + preview_duration_s) * sr)
            preview_audio = audio[:, start_sample:end_sample]

            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TaskProgressColumn(),
                TimeElapsedColumn(),
                console=console,
                transient=True,
            ) as progress:
                task = progress.add_task("Processing preview...", total=100)
                isolator = VoiceIsolator()

                def update(pct: float) -> None:
                    progress.update(task, completed=int(pct * 100))

                stems = isolator.separate(preview_audio, sr, progress_callback=update)

            mixed = remix(stems, config.speaker_boost_db, config.background_reduction_db)
            AudioIO.save(mixed, preview_out, sr, config.output_bitrate)

            preview_ts = f"{int(preview_start_s) // 60}:{int(preview_start_s) % 60:02d}"
            console.print(f"\n  [green]✓[/green] Preview ready: [bold]{preview_out.name}[/bold]")
            console.print("\n  Listen and compare:")
            console.print(f"    Original (30s):  seek to {preview_ts} in [dim]{input_path.name}[/dim]")
            console.print(f"    Enhanced (30s):  [dim]{preview_out}[/dim]\n")

        except Exception as e:
            console.print(f"[yellow]Preview failed ({e}). Proceeding without preview.[/yellow]\n")
            return True

        import typer
        proceed = typer.confirm(
            f"Proceed with full file? (~{duration * 0.75 / 60:.0f} min processing)",
            default=True,
        )
        if not proceed:
            console.print(f"\nPreview kept at: {preview_out}")
            console.print("Run again when ready.")
        return proceed

    def _process(
        self,
        job: Job,
        input_path: Path,
        output_path: Path,
        config: ProcessingConfig,
    ) -> None:
        """Execute the processing pipeline, updating job state throughout."""
        job.status = JobStatus.processing
        self.db.update(job)

        start_time = time.time()
        work_dir = WORK_DIR / job.id
        work_dir.mkdir(parents=True, exist_ok=True)

        stages = ["Loading audio", "Separating stems", "Rebalancing", "Saving output"]

        try:
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TaskProgressColumn(),
                TimeElapsedColumn(),
                TimeRemainingColumn(),
                console=console,
                disable=self.quiet,
            ) as progress:

                overall = progress.add_task("[bold]Enhancing audio...", total=len(stages))

                # Stage 1: Load
                job.current_stage = "loading"
                self.db.update(job)
                stage_task = progress.add_task(f"[Stage 1/{len(stages)}] Loading audio...", total=1)
                audio, sr = AudioIO.load(input_path)
                progress.update(stage_task, completed=1)
                progress.advance(overall)

                if self._cancelled:
                    self._mark_cancelled(job)
                    return

                # Stage 2: Separate
                job.current_stage = "separating"
                job.progress = 25
                self.db.update(job)
                stage_task2 = progress.add_task(
                    f"[Stage 2/{len(stages)}] Separating stems...", total=100
                )

                def separation_progress(pct: float) -> None:
                    if self._cancelled:
                        return
                    progress.update(stage_task2, completed=int(pct * 100))
                    job.progress = 25 + int(pct * 50)
                    self.db.update(job)

                isolator = VoiceIsolator()
                stems = isolator.separate(audio, sr, progress_callback=separation_progress)

                progress.advance(overall)

                if self._cancelled:
                    self._mark_cancelled(job)
                    return

                # Stage 3: Rebalance and remix
                job.current_stage = "remixing"
                job.progress = 80
                self.db.update(job)
                stage_task3 = progress.add_task(f"[Stage 3/{len(stages)}] Rebalancing...", total=1)
                mixed = remix(stems, config.speaker_boost_db, config.background_reduction_db)
                progress.update(stage_task3, completed=1)
                progress.advance(overall)

                # Stage 4: Save
                job.current_stage = "saving"
                job.progress = 90
                self.db.update(job)
                stage_task4 = progress.add_task(f"[Stage 4/{len(stages)}] Saving output...", total=1)
                AudioIO.save(mixed, output_path, sr, config.output_bitrate)
                progress.update(stage_task4, completed=1)
                progress.advance(overall)

            # Done
            elapsed = time.time() - start_time
            job.status = JobStatus.completed
            job.progress = 100
            job.output_path = str(output_path)
            job.completed_at = datetime.now(timezone.utc).isoformat()
            self.db.update(job)

            if not self.quiet:
                console.print(f"\n  [green]✓ Done![/green] Processed in {elapsed/60:.1f} minutes.\n")
                console.print(f"  Output: [bold]{output_path}[/bold]")
                console.print(f"  Job ID: [dim]{job.id}[/dim]\n")

            if self.json_output:
                import json
                print(json.dumps({
                    "status": "completed",
                    "job_id": job.id,
                    "output": str(output_path),
                    "elapsed_s": elapsed,
                }))

        except Exception as e:
            job.status = JobStatus.failed
            job.error_message = str(e)
            self.db.update(job)
            console.print(f"\n[red]Processing failed:[/red] {e}")
            console.print(f"Job ID [dim]{job.id}[/dim] saved — run [bold]audiocleaner resume {job.id}[/bold] to retry.")
            raise

    def _mark_cancelled(self, job: Job) -> None:
        job.status = JobStatus.cancelled
        self.db.update(job)
        console.print(f"\n[yellow]Cancelled.[/yellow] Job [dim]{job.id}[/dim] saved.")
        console.print(f"Resume with: [bold]audiocleaner resume {job.id}[/bold]")
