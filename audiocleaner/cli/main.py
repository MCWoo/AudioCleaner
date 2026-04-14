"""AudioCleaner CLI — enhance speaker audio in recordings."""

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

app = typer.Typer(
    name="audiocleaner",
    help="Enhance speaker audio in recordings using AI source separation.",
    add_completion=False,
    context_settings={"help_option_names": ["-h", "--help"]},
)
console = Console()


@app.command("process")
def process(
    file: Path = typer.Argument(..., help="Audio file to process (MP3, WAV, FLAC)"),
    enhance_speaker: bool = typer.Option(
        False, "--enhance-speaker", help="Boost primary speaker, reduce background"
    ),
    speaker_boost: float = typer.Option(
        6.0, "--speaker-boost", help="Speaker boost in dB (default: 6)"
    ),
    background_reduction: float = typer.Option(
        6.0, "--background-reduction", help="Background stem reduction in dB (default: 6)"
    ),
    output: Optional[Path] = typer.Option(
        None, "--output", "-o", help="Output filename (always saved to output/ folder, default: <name>_enhanced.<ext>)"
    ),
    no_preview: bool = typer.Option(
        False, "--no-preview", help="Skip A/B preview and process full file immediately"
    ),
    save_stems: bool = typer.Option(
        False, "--stems", help="Save each stem (vocals/drums/bass/other) as separate WAV files"
    ),
    denoise: bool = typer.Option(
        False, "--denoise", help="Reduce noise and reverb on vocals stem (requires: pip install noisereduce)"
    ),
    diarize: bool = typer.Option(
        False, "--diarize",
        help="Boost only the primary speaker via pyannote.audio diarization "
             "(requires: pip install 'audiocleaner[diarize]' and a HuggingFace token)",
    ),
    speaker: Optional[str] = typer.Option(
        None, "--speaker",
        help="Speaker ID to boost, e.g. SPEAKER_01 (default: auto-detect by talk time)",
    ),
    hf_token: Optional[str] = typer.Option(
        None, "--hf-token", envvar="HF_TOKEN",
        help="HuggingFace access token for pyannote.audio (or set HF_TOKEN env var)",
    ),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="Suppress progress output"),
    json_output: bool = typer.Option(False, "--json", help="Output result as JSON"),
) -> None:
    """Process an audio file to enhance the primary speaker's voice."""
    if not enhance_speaker:
        console.print(
            "\n[bold yellow]Please choose a processing mode:[/bold yellow]\n\n"
            "  [cyan]--enhance-speaker[/cyan]    Boost primary speaker, preserve background ambiance\n\n"
            f"Example: audiocleaner process {file.name} --enhance-speaker\n"
        )
        raise typer.Exit(code=2)

    if not file.exists():
        console.print(f"[red]Error:[/red] File not found: {file}")
        raise typer.Exit(code=1)

    # Import here to keep startup fast
    from audiocleaner.services.pipeline import PipelineService
    from audiocleaner.models.config import ProcessingConfig, ProcessingMode, OutputFormat

    # All output always lands in output/ — use only the filename from any user-provided path
    if output is None:
        output = Path("output") / (file.stem + "_enhanced" + file.suffix)
    else:
        if not output.suffix:
            output = output.with_suffix(".mp3")
        output = Path("output") / output.name

    config = ProcessingConfig(
        mode=ProcessingMode.enhance_speaker,
        speaker_boost_db=speaker_boost,
        background_reduction_db=background_reduction,
        output_format=OutputFormat(output.suffix.lstrip(".") or "mp3"),
    )

    service = PipelineService(quiet=quiet, json_output=json_output)
    service.run(
        input_path=file,
        output_path=output,
        config=config,
        preview=not no_preview,
        save_stems=save_stems,
        denoise=denoise,
        diarize=diarize,
        hf_token=hf_token,
        speaker_id=speaker,
    )


@app.command("info")
def info(
    file: Path = typer.Argument(..., help="Audio file to inspect"),
) -> None:
    """Show file metadata and clipping analysis."""
    if not file.exists():
        console.print(f"[red]Error:[/red] File not found: {file}")
        raise typer.Exit(code=1)

    from audiocleaner.processing.audio_io import AudioIO

    meta = AudioIO.inspect(file)
    console.print(f"\n[bold]File:[/bold] {file.name}")
    console.print(f"  Duration:    {meta['duration_s']:.1f}s ({meta['duration_s']/60:.1f} min)")
    console.print(f"  Sample rate: {meta['sample_rate']} Hz")
    console.print(f"  Channels:    {meta['channels']}")
    console.print(f"  Format:      {meta['format']}")
    console.print(f"  Clipping:    {meta['clipping_pct']:.1f}% of samples clipped")
    if meta['clipping_pct'] > 5:
        console.print("  [yellow]⚠ Significant clipping detected[/yellow]")
    console.print()


@app.command("setup")
def setup() -> None:
    """Download and verify AI models (run once on first use)."""
    console.print("[bold]AudioCleaner Setup[/bold]\n")
    console.print("Downloading Demucs model (htdemucs)...")

    from audiocleaner.processing.voice_isolate import VoiceIsolator
    VoiceIsolator.download_models()

    console.print("[green]✓ Setup complete.[/green] Models ready at ~/.cache/audiocleaner/")


@app.command("resume")
def resume(
    job_id: str = typer.Argument(..., help="Job ID to resume"),
) -> None:
    """Resume an interrupted processing job."""
    from audiocleaner.services.pipeline import PipelineService
    service = PipelineService()
    service.resume(job_id)


@app.command("status")
def status(
    job_id: Optional[str] = typer.Argument(None, help="Specific job ID (shows all if omitted)"),
) -> None:
    """Show status of recent processing jobs."""
    from audiocleaner.db.sqlite import JobDB
    db = JobDB()
    jobs = db.list_jobs(job_id=job_id)

    if not jobs:
        console.print("No jobs found.")
        return

    from rich.table import Table
    table = Table(title="Recent Jobs")
    table.add_column("ID", style="dim")
    table.add_column("Status")
    table.add_column("File")
    table.add_column("Progress")
    table.add_column("Created")

    for job in jobs:
        status_val = job.status.value if hasattr(job.status, "value") else str(job.status)
        status_color = {
            "completed": "green",
            "processing": "yellow",
            "failed": "red",
            "cancelled": "dim",
            "queued": "blue",
        }.get(status_val, "white")
        table.add_row(
            job.id[:8],
            f"[{status_color}]{status_val}[/{status_color}]",
            Path(job.input_path).name,
            f"{job.progress}%",
            job.created_at[:16] if job.created_at else "",
        )

    console.print(table)


if __name__ == "__main__":
    app()
