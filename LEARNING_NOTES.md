# AudioCleaner — Learning Notes

Concepts and technologies explored while building this project.

---

## Demucs — AI Source Separation

**What it is:** Meta's open-source neural network for splitting audio into stems (vocals, drums, bass, other). The `htdemucs` model is a hybrid transformer/convolutional architecture trained on music.

**How it works:** Processes audio in the frequency domain using a U-Net style encoder-decoder. For a recording of a Bible study, it learns to pull apart the "vocals" (speech) from any background noise, music, or room ambience based on spectral patterns it learned during training.

**Key constraint:** The htdemucs model has a hard maximum input length of ~7.8 seconds (`valid_length = 343,980 samples @ 44100 Hz`). You cannot call it directly on longer audio. The `apply_model(split=True)` function from `demucs.apply` handles this internally by segmenting and overlap-adding.

**How we call it:**
```python
from demucs.apply import apply_model
stems = apply_model(model, tensor, shifts=1, split=True, overlap=0.25, progress=False)
# tensor: (batch=1, channels=2, samples)
# stems:  (batch=1, num_sources=4, channels=2, samples)
```

**Why not call the model directly?** `model(tensor)` raises `NotImplementedError("Call apply_model on this.")` — the model wrapper is designed to be used through the `apply_model` function only.

**Enhancement vs isolation:** Rather than extracting vocals and discarding the rest, we use a *rebalancing* approach: boost the vocals stem +6 dB, attenuate background stems -6 dB, then mix all stems back together. This preserves room ambiance (sounds natural) while making the speaker more prominent.

---

## Source Separation — Key Terms

- **Stems:** The separated audio tracks output by Demucs. htdemucs produces 4: vocals, drums, bass, other.
- **Overlap-add:** A technique for processing long audio in chunks. Each chunk is processed independently, then the results are faded in/out at the boundaries and summed together. Prevents hard cuts between chunks.
- **Spectral separation:** Demucs operates on the frequency spectrum of the audio. It doesn't assume speech and noise are in separate time segments — it separates them based on their frequency signatures simultaneously. This is why it works even when a speaker and background music overlap in time.

---

## ffmpeg — Audio Decoding

Python's `soundfile` library reads WAV, FLAC, and OGG natively but cannot decode MP3. We use `ffmpeg` as a subprocess for MP3 (and M4A/AAC) decoding:

```bash
ffmpeg -i input.mp3 -f f32le -acodec pcm_f32le - > raw_pcm_bytes
```

This outputs raw 32-bit float interleaved PCM which we reshape into a numpy array.

**Bundled ffmpeg:** Rather than requiring a system-wide ffmpeg install, we use `imageio-ffmpeg` which ships a pre-built ffmpeg binary as a Python package. This makes setup simpler for end users.

**WAV subtype matters:** `soundfile` defaults to writing PCM_16 (16-bit integer) WAV files. For our processing pipeline (float32 throughout), we write `subtype="FLOAT"` to preserve precision during intermediate processing steps.

---

## SQLite — Job Persistence

We use SQLite with WAL (Write-Ahead Logging) mode for job state persistence:

```python
conn.execute("PRAGMA journal_mode=WAL")
```

**WAL mode benefits:** Readers don't block writers and vice versa. Better for our use case where the processing pipeline writes progress updates frequently while the CLI might be reading job status.

**Why SQLite for this:** No server to run, no dependencies, the database is a single file at `~/.audiocleaner/jobs.db`. Perfect for a single-user CLI tool.

---

## Rich — Terminal UI

`rich` is a Python library for beautiful terminal output. We use:
- `Progress` with `SpinnerColumn`, `BarColumn`, `TimeElapsedColumn`, `TimeRemainingColumn` for the processing progress display
- `Table` for the `audiocleaner status` job list
- `Console` for colored output (`[green]`, `[red]`, `[bold]`, etc.)

---

## Typer vs argparse — CLI Frameworks

Both build CLIs, but with different approaches.

**argparse** is the standard library option — no install needed. You define arguments imperatively:

```python
import argparse
parser = argparse.ArgumentParser()
parser.add_argument("file")
parser.add_argument("--output", "-o")
parser.add_argument("--verbose", "-v", action="store_true")
args = parser.parse_args()
```

**Typer** uses Python type hints — the function signature *is* the argument definition:

```python
@app.command("process")
def process(
    file: Path = typer.Argument(...),          # required positional
    output: Optional[Path] = typer.Option(None, "--output", "-o"),  # optional flag
    quiet: bool = typer.Option(False, "--quiet", "-q"),  # boolean flag
) -> None: ...
```

| | argparse | Typer |
|---|---|---|
| Ships with Python | Yes | No (`pip install typer`) |
| Style | Imperative | Declarative (type hints) |
| Subcommands | Verbose setup | `@app.command()` decorator |
| Type coercion | Manual | Automatic from type hints |
| Help text | Manual | Auto from docstrings |
| Rich output | No | Built-in |

**Why this project uses Typer:** Multiple subcommands (`process`, `info`, `setup`, `status`, `resume`) would require verbose subparser setup in argparse. With Typer each is just a decorated function. Type hints also mean `file: Path` auto-validates the argument as a path, `speaker_boost: float` rejects non-numeric input, etc.

**Note on `-h`:** Typer doesn't enable `-h` by default — only `--help`. Enable it with:
```python
app = typer.Typer(context_settings={"help_option_names": ["-h", "--help"]})
```

---

## Python Memory Management — Garbage Collection and `del`

**How Python frees memory (two mechanisms):**

1. **Reference counting (primary):** Every object tracks how many references point to it. When the count hits zero, memory is freed immediately. This handles most cases.

2. **Cyclic garbage collector (secondary):** Reference counting can't handle cycles — two objects referencing each other will never reach zero. Python's `gc` module runs periodically to detect and break these cycles. `gc.collect()` triggers it manually.

**Why `del` is sometimes necessary:**

Variables in a loop body don't go out of scope between iterations — they stay alive until the function returns. If you process large objects in a loop without `del`, they accumulate across all iterations rather than being freed each time:

```python
for i in range(1000):
    big_array = load_data(i)   # without del: all 1000 arrays stay in memory
    process(big_array)
    del big_array              # with del: freed at end of each iteration
```

**The torch/numpy memory sharing problem (from this project):**

When you call `.numpy()` on a PyTorch tensor, they share the same memory buffer — numpy holds a reference to the tensor's data, so the tensor's refcount never reaches zero. Fix: call `.copy()` to detach, then `del` the tensor:

```python
stems_np = stems.cpu().numpy().copy()  # .copy() breaks the shared buffer
del tensor, stems                       # refcount now 0 → freed immediately
gc.collect()                            # clean up any cycles
```

**Common practical uses of `del`:**

- `del big_object` in a loop to free memory each iteration
- `del d["key"]` to remove a dict entry (idiomatic, more common than `.pop()` when you don't need the value)
- `del temp` after an intermediate computation to free RAM before the next expensive step

In everyday Python code outside of memory-sensitive loops, `del` is rarely needed — regular variables are freed automatically when their function returns.

---

## pyannote.audio — Speaker Diarization

**What it is:** A Python library for speaker diarization — answering "who spoke when?" in an audio recording. Uses neural networks trained on voice characteristics to segment audio into speaker turns.

**Speaker diarization vs source separation:** Demucs separates audio by sound type (vocals vs instruments). pyannote.audio separates audio by speaker identity (person A vs person B). They solve different problems and complement each other.

**Model used:** `pyannote/speaker-diarization-3.1` — a pipeline combining:
1. Voice Activity Detection (VAD) — where is there speech vs silence?
2. Speaker segmentation — where do speaker changes occur?
3. Speaker embedding — what does each speaker sound like?
4. Clustering — which segments belong to the same speaker?

**HuggingFace gated models:** pyannote.audio models are hosted on HuggingFace Hub and require accepting a license agreement. You need:
1. A free HuggingFace account
2. Accept the model license at the model page
3. Create an access token at huggingface.co/settings/tokens

**Full-file vs per-chunk diarization:** We diarize the entire recording once (not per-chunk) because pyannote.audio assigns arbitrary speaker IDs per run — chunk-by-chunk would give inconsistent labels (SPEAKER_00 in chunk 1 might be a different person than SPEAKER_00 in chunk 2). Running once gives a global timeline that all chunks index into.

**Memory for full-file decode:** To keep RAM manageable, we decode the full file to 16kHz mono (vs 44100 Hz stereo for Demucs). At 16kHz mono float32, a 2-hour file is ~460 MB — acceptable for the one-time diarization pre-pass.

**Gain envelope approach:** Rather than hard-switching gains at speaker boundaries, we build a float32 mask array per chunk with 5ms linear fades at segment transitions. This prevents audible clicks when the gain changes.

---

## Audio Processing — Practical Notes

**Clipping:** When audio amplitude exceeds ±1.0 (the digital maximum), samples are "clipped" — the waveform is cut flat at the ceiling. This creates harsh distortion. In our Phase 0 test, the `ReelAudio-35353.mp3` file had a max amplitude of 0.97 — no hard clipping, just a loud recording.

**Sample rate:** Demucs natively operates at 44100 Hz. Audio recorded at other rates (e.g., 48000 Hz from some cameras) gets resampled automatically via `torchaudio.functional.resample`.

**Memory:** At 44100 Hz stereo float32, 1 hour of audio = ~1.2 GB RAM. Processing in 2-minute outer chunks caps peak usage at ~210 MB per chunk regardless of file length.

**Processing speed (CPU, PyTorch):** Roughly 1-3x real-time. A 2-hour recording takes 2-6 hours to process on CPU. ONNX Runtime INT8 quantization (v2 roadmap) can bring this to 1-1.5x real-time.
