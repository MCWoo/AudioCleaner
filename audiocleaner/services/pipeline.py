"""PipelineService — orchestrates the full audio enhancement pipeline."""

from __future__ import annotations

import gc
import json

import numpy as np
import shutil
import signal
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from audiocleaner.db.sqlite import JobDB
from audiocleaner.models.config import ProcessingConfig
from audiocleaner.models.job import Job, JobStatus
from audiocleaner.processing.audio_io import AudioIO, _ffmpeg_exe
from audiocleaner.processing.denoise import Denoiser
from audiocleaner.processing.remix import remix, remix_diarized
from audiocleaner.processing.speaker_diarize import SpeakerDiarizer, SpeakerTimeline
from audiocleaner.processing.voice_isolate import VoiceIsolator

console = Console()

WORK_DIR = Path.home() / ".audiocleaner" / "work"

# Outer chunk size for streaming processing.
# Each chunk is loaded from disk, separated, and saved to a temp WAV.
# Peak RAM per chunk: ~42 MB input + ~168 MB stems = ~210 MB regardless of file length.
STREAM_CHUNK_S = 60.0    # seconds of output per chunk
STREAM_OVERLAP_S = 5.0   # extra context loaded on each side for clean boundaries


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
        save_stems: bool = False,
        denoise: bool = False,
        diarize: bool = False,
        hf_token: str | None = None,
        speaker_id: str | None = None,
    ) -> None:
        """Run the full enhancement pipeline with optional A/B preview."""
        input_path = Path(input_path)
        output_path = Path(output_path)

        self._validate_input(input_path)

        if not self.quiet:
            meta = AudioIO.inspect(input_path)
            duration_min = meta["duration_s"] / 60
            estimated_min = meta["duration_s"] / 60 * 0.75
            console.print(f"\n  [bold]File:[/bold]     {input_path.name}")
            console.print(f"  [bold]Duration:[/bold] {meta['duration_s']:.0f}s ({duration_min:.1f} min)")
            console.print(f"  [bold]Mode:[/bold]     Enhance primary speaker (+{config.speaker_boost_db:.0f} dB)")
            console.print(f"  [bold]Output:[/bold]   {output_path.name}")
            if save_stems:
                console.print(f"  [bold]Stems:[/bold]    output/{output_path.stem}/<stem>.wav")
            if denoise:
                console.print("  [bold]Denoise:[/bold]  vocals stem (noisereduce)")
            if diarize:
                sel = speaker_id or "auto-detect"
                console.print(f"  [bold]Diarize:[/bold]  speaker boost = {sel}")
            console.print(f"  [bold]Est. time:[/bold] ~{estimated_min:.0f} minutes on CPU\n")
            if meta["clipping_pct"] > 5:
                console.print(
                    f"  [yellow]⚠ Clipping detected ({meta['clipping_pct']:.1f}% of samples)[/yellow]\n"
                )

        if preview and not self.quiet:
            approved = self._run_preview(input_path, output_path, config)
            if not approved:
                return

        job_id = str(uuid.uuid4())
        job = Job(
            id=job_id,
            status=JobStatus.queued,
            input_path=str(input_path),
            output_path=str(output_path),
            config_json=config.model_dump_json(),
        )
        self.db.create(job)

        original_handler = signal.getsignal(signal.SIGINT)

        def _cancel(sig, frame):
            self._cancelled = True
            console.print("\n[yellow]Cancelling... saving progress.[/yellow]")

        signal.signal(signal.SIGINT, _cancel)

        try:
            self._process(
                job, input_path, output_path, config,
                save_stems=save_stems, denoise=denoise,
                diarize=diarize, hf_token=hf_token, speaker_id=speaker_id,
            )
        finally:
            signal.signal(signal.SIGINT, original_handler)

    def resume(self, job_id: str) -> None:
        """Resume an interrupted job. Already-completed chunks are skipped."""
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
            raise ValueError(
                f"Unsupported format: {path.suffix}. Use: {AudioIO.SUPPORTED_FORMATS}"
            )
        free = shutil.disk_usage(path.parent).free
        needed = path.stat().st_size * 3
        if free < needed:
            raise RuntimeError(
                f"Low disk space. Need ~{needed // 1_000_000} MB free, "
                f"have {free // 1_000_000} MB."
            )

    def _run_preview(
        self,
        input_path: Path,
        output_path: Path,
        config: ProcessingConfig,
    ) -> bool:
        """Process a 30-second preview segment. Returns True to proceed."""
        console.print("[bold]Generating 30-second preview...[/bold]\n")

        meta = AudioIO.inspect(input_path)
        duration = meta["duration_s"]
        preview_start_s = max(0.0, duration * 0.3)
        preview_duration_s = min(30.0, duration - preview_start_s)
        preview_out = Path("output") / output_path.stem / f"preview{output_path.suffix}"

        try:
            # Load only the preview slice — no need to read the full file
            preview_audio, sr = AudioIO.load_chunk(input_path, preview_start_s, preview_duration_s)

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
            output_sr = isolator.samplerate
            AudioIO.save(mixed, preview_out, output_sr, config.output_bitrate)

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
        save_stems: bool = False,
        denoise: bool = False,
        diarize: bool = False,
        hf_token: str | None = None,
        speaker_id: str | None = None,
    ) -> None:
        """Stream-process the file one chunk at a time, then concatenate."""
        job.status = JobStatus.processing
        self.db.update(job)
        start_time = time.time()

        work_dir = WORK_DIR / job.id
        work_dir.mkdir(parents=True, exist_ok=True)

        try:
            meta = AudioIO.inspect(input_path)
            duration_s = meta["duration_s"]

            # Compute chunk positions
            chunk_starts: list[float] = []
            t = 0.0
            while t < duration_s:
                chunk_starts.append(t)
                t += STREAM_CHUNK_S
            n_chunks = len(chunk_starts)

            def _ts() -> str:
                """Return local time + elapsed, e.g. [2:34:15 PM | +0:18]"""
                now = datetime.now()
                clock = now.strftime("%I:%M:%S %p").lstrip("0")
                elapsed = int(time.time() - start_time)
                m, s = divmod(elapsed, 60)
                h, m = divmod(m, 60)
                delta = f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"
                return f"[dim][{clock} | +{delta}][/dim]"

            # Pre-load models once before the progress bar starts
            if not self.quiet:
                console.print(f"  {_ts()} Loading AI model...")
            isolator = VoiceIsolator()
            isolator.preload()
            output_sr = isolator.samplerate  # always 44100 for htdemucs
            if not self.quiet:
                console.print(f"  {_ts()} AI model ready")

            denoiser: Denoiser | None = None
            if denoise:
                if not self.quiet:
                    console.print(f"  {_ts()} Loading noisereduce...")
                denoiser = Denoiser()
                denoiser.preload()
                if not self.quiet:
                    console.print(f"  {_ts()} noisereduce ready")

            # Run full-file diarization before the chunk loop so speaker IDs
            # are consistent across all chunks.
            timeline: SpeakerTimeline | None = None
            if diarize:
                # Cache key: hash of path + size + mtime — fast, auto-invalidates if file changes
                import hashlib
                stat = input_path.stat()
                cache_key = hashlib.sha1(
                    f"{input_path.resolve()}|{stat.st_size}|{stat.st_mtime}".encode()
                ).hexdigest()[:16]
                diarization_cache_dir = Path.home() / ".audiocleaner" / "diarization"
                diarization_cache_dir.mkdir(parents=True, exist_ok=True)
                diarization_cache = diarization_cache_dir / f"{cache_key}.json"

                if diarization_cache.exists():
                    if not self.quiet:
                        console.print(f"  {_ts()} Loading cached speaker diarization...")
                    timeline = SpeakerTimeline.from_dict(
                        json.loads(diarization_cache.read_text())
                    )
                    if not self.quiet:
                        console.print(f"  {_ts()} Diarization loaded from cache")
                else:
                    if not self.quiet:
                        console.print(f"  {_ts()} Running speaker diarization (this may take a few minutes)...")
                    diarizer = SpeakerDiarizer(hf_token=hf_token)
                    diarizer.preload()
                    timeline = diarizer.diarize(input_path)
                    diarization_cache.write_text(json.dumps(timeline.to_dict()))
                    if not self.quiet:
                        console.print(f"  {_ts()} Diarization complete")

                if not self.quiet:
                    n_speakers = len(timeline.speaker_durations)
                    if n_speakers <= 1:
                        console.print(
                            "  [yellow]Only one speaker detected — diarization has no effect, "
                            "boosting all vocals.[/yellow]"
                        )
                        timeline = None  # fall back to standard remix
                    else:
                        console.print(f"\n  [bold]Speaker diarization — {n_speakers} speakers:[/bold]")
                        # Override primary if caller specified a speaker
                        if speaker_id:
                            if speaker_id in timeline.speaker_durations:
                                timeline = SpeakerTimeline(
                                    segments=timeline.segments,
                                    primary_speaker=speaker_id,
                                    speaker_durations=timeline.speaker_durations,
                                )
                                console.print(f"  [dim](manual override: {speaker_id})[/dim]")
                            else:
                                console.print(
                                    f"  [yellow]Speaker '{speaker_id}' not found. "
                                    f"Using auto-detected primary.[/yellow]"
                                )
                        for spk, dur in sorted(
                            timeline.speaker_durations.items(),
                            key=lambda x: x[1], reverse=True
                        ):
                            marker = " [green]<< boosting[/green]" if spk == timeline.primary_speaker else ""
                            m, s = divmod(int(dur), 60)
                            console.print(f"    {spk}: {m}:{s:02d}{marker}")
                        console.print()

            chunk_paths: list[Path] = []
            stem_names: list[str] = []

            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                MofNCompleteColumn(),
                TimeElapsedColumn(),
                TimeRemainingColumn(),
                console=console,
                disable=self.quiet,
            ) as progress:
                overall = progress.add_task(
                    "[bold]Enhancing audio...[/bold]",
                    total=n_chunks + 1,  # +1 for final concat
                )

                for i, core_start_s in enumerate(chunk_starts):
                    if self._cancelled:
                        self._mark_cancelled(job)
                        return

                    core_end_s = min(core_start_s + STREAM_CHUNK_S, duration_s)
                    load_start_s = max(0.0, core_start_s - STREAM_OVERLAP_S)
                    load_end_s = min(duration_s, core_end_s + STREAM_OVERLAP_S)

                    chunk_path = work_dir / f"chunk_{i:04d}.wav"
                    chunk_paths.append(chunk_path)

                    # Resume: skip chunks already processed in a previous run
                    if chunk_path.exists():
                        progress.advance(overall)
                        continue

                    job.current_stage = f"separating_chunk_{i + 1}_of_{n_chunks}"
                    job.progress = int((i / n_chunks) * 90)
                    self.db.update(job)


                    # Load only this slice from disk
                    audio, orig_sr = AudioIO.load_chunk(
                        input_path, load_start_s, load_end_s - load_start_s
                    )

                    # Separate stems (resamples to 44100 internally if needed)
                    stems = isolator.separate(audio, orig_sr)

                    # Trim overlap to keep only the core output section
                    trim_start = int((core_start_s - load_start_s) * output_sr)
                    n_core = min(
                        int((core_end_s - core_start_s) * output_sr),
                        next(iter(stems.values())).shape[1] - trim_start,
                    )
                    stems_core = {
                        k: v[:, trim_start: trim_start + n_core] for k, v in stems.items()
                    }

                    # Capture stem names from the first chunk
                    if not stem_names:
                        stem_names = list(stems_core.keys())

                    # Denoise the vocals stem if requested
                    if denoiser is not None and "vocals" in stems_core:
                        stems_core["vocals"] = denoiser.enhance(stems_core["vocals"], output_sr)

                    # Save individual stem chunks if requested
                    if save_stems:
                        for stem_name, stem_audio in stems_core.items():
                            AudioIO.save(
                                stem_audio,
                                work_dir / f"chunk_{i:04d}_{stem_name}.wav",
                                output_sr,
                            )

                    # Remix and save mixed chunk
                    if timeline is not None:
                        speaker_mask = timeline.get_speaker_mask(
                            core_start_s,
                            (core_end_s - core_start_s),
                            output_sr,
                        )
                        mixed = remix_diarized(
                            stems_core, speaker_mask,
                            config.speaker_boost_db, config.background_reduction_db,
                        )
                    else:
                        mixed = remix(stems_core, config.speaker_boost_db, config.background_reduction_db)
                    # Sanitize before saving — NaN/inf in a WAV chunk causes ffmpeg/LAME
                    # to fail at the concat step with a cryptic assertion error
                    mixed = np.nan_to_num(mixed, nan=0.0, posinf=0.0, neginf=0.0)
                    AudioIO.save(mixed, chunk_path, output_sr)

                    # Explicitly free large arrays so RAM doesn't accumulate across chunks
                    del audio, stems, stems_core, mixed
                    gc.collect()

                    progress.advance(overall)


                # Concatenate all chunks into final output
                job.current_stage = "concatenating"
                job.progress = 95
                self.db.update(job)

                progress.update(overall, description=f"[bold]{_ts()} Assembling final output...[/bold]", advance=1)
                self._concat_chunks(chunk_paths, output_path, config.output_bitrate)

                if save_stems and stem_names:
                    for j, stem_name in enumerate(stem_names, 1):
                        progress.update(
                            overall,
                            description=f"[bold]Saving stems ({j}/{len(stem_names)})...[/bold]",
                        )
                        stem_chunk_paths = [
                            work_dir / f"chunk_{i:04d}_{stem_name}.wav"
                            for i in range(n_chunks)
                        ]
                        stem_out = Path("output") / output_path.stem / f"{stem_name}.wav"
                        self._concat_chunks(stem_chunk_paths, stem_out, config.output_bitrate)

            # Clean up chunk files on success
            shutil.rmtree(work_dir, ignore_errors=True)

            elapsed = time.time() - start_time
            job.status = JobStatus.completed
            job.progress = 100
            job.output_path = str(output_path)
            job.completed_at = datetime.now(timezone.utc).isoformat()
            self.db.update(job)

            if not self.quiet:
                console.print(f"\n  [green]✓ Done![/green] Processed in {elapsed / 60:.1f} minutes.\n")
                console.print(f"  Output: [bold]{output_path}[/bold]")
                if save_stems and stem_names:
                    for stem_name in stem_names:
                        stem_out = Path("output") / output_path.stem / f"{stem_name}.wav"
                        console.print(f"  Stem:   [bold]{stem_out}[/bold]")
                console.print(f"  Job ID: [dim]{job.id}[/dim]\n")

            if self.json_output:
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
            console.print(
                f"Job ID [dim]{job.id}[/dim] saved — "
                f"run [bold]audiocleaner resume {job.id}[/bold] to retry."
            )
            raise

    def _concat_chunks(
        self, chunk_paths: list[Path], output_path: Path, bitrate: int
    ) -> None:
        """Concatenate temp WAV chunks into the final output via ffmpeg concat."""
        ffmpeg = _ffmpeg_exe()
        concat_txt = chunk_paths[0].parent / "concat.txt"

        with open(concat_txt, "w", encoding="utf-8") as f:
            for p in chunk_paths:
                # Forward slashes work on all platforms for ffmpeg
                safe = str(p.resolve()).replace("\\", "/")
                f.write(f"file '{safe}'\n")

        suffix = output_path.suffix.lower()
        if suffix == ".wav":
            codec_args = ["-c:a", "pcm_f32le"]
        elif suffix == ".flac":
            codec_args = ["-c:a", "flac"]
        else:
            codec_args = ["-c:a", "libmp3lame", "-b:a", f"{bitrate}k"]

        proc = subprocess.run(
            [ffmpeg, "-y", "-v", "error",
             "-f", "concat", "-safe", "0", "-i", str(concat_txt)]
            + codec_args + [str(output_path)],
            capture_output=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg concat failed: {proc.stderr.decode()}")

    def _mark_cancelled(self, job: Job) -> None:
        job.status = JobStatus.cancelled
        self.db.update(job)
        console.print(f"\n[yellow]Cancelled.[/yellow] Job [dim]{job.id}[/dim] saved.")
        console.print(f"Resume with: [bold]audiocleaner resume {job.id}[/bold]")
