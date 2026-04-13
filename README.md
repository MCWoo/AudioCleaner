# AudioCleaner

CLI tool that enhances a speaker's voice in audio recordings. Uses AI source separation (Demucs) to isolate the speaker from background noise, then boosts them while preserving room ambiance — so it sounds like they had a dedicated mic.

Built for processing church Bible study and sermon recordings on CPU. No cloud, no GPU required.

## How it works

1. Splits the audio into stems (vocals, drums, bass, other) using Meta's Demucs model
2. Boosts the vocals stem (+6 dB by default) and attenuates the others (-6 dB)
3. Mixes everything back together into a single enhanced track

The result is the speaker more prominent, background noise quieter, but the room still sounds natural.

## Requirements

- Python 3.11+
- No system ffmpeg needed (bundled automatically)
- ~500 MB disk for Demucs model weights (downloaded on first run)
- ~4 GB RAM for processing

## Setup

```bash
# Create virtual environment
python -m venv .venv
.venv/Scripts/activate        # Windows
# source .venv/bin/activate   # Mac/Linux

# Install dependencies
pip install -e .

# Download AI models (once)
audiocleaner setup
```

## Usage

### Enhance a recording

```bash
audiocleaner process recording.mp3 --enhance-speaker
```

This will:
1. Show file info and estimated processing time
2. Generate a 30-second A/B preview for you to listen to
3. Ask for confirmation before processing the full file
4. Save output as `output/recording_enhanced.mp3`

### Skip the preview

```bash
audiocleaner process recording.mp3 --enhance-speaker --no-preview
```

### Custom output path

```bash
audiocleaner process recording.mp3 --enhance-speaker --output output/sunday_service_clean.mp3
```

### Save individual stems for manual mixing

Export each stem (vocals, drums, bass, other) as a separate WAV file for manual remixing in Audacity or any DAW:

```bash
audiocleaner process recording.mp3 --enhance-speaker --stems
# output/recording_enhanced.mp3   ← full mix as normal
# output/recording_vocals.wav
# output/recording_drums.wav
# output/recording_bass.wav
# output/recording_other.wav
```

### Reduce reverb and background noise

Apply DeepFilterNet to the vocals stem for additional noise and reverb reduction:

```bash
# Install the extra dependency first (one time)
pip install -e ".[denoise]"
# or: pip install deepfilternet

audiocleaner process recording.mp3 --enhance-speaker --denoise
```

Can be combined with `--stems` to get the denoised vocals as a separate file:

```bash
audiocleaner process recording.mp3 --enhance-speaker --denoise --stems
```

### Adjust the boost level

```bash
# Stronger enhancement
audiocleaner process recording.mp3 --enhance-speaker --speaker-boost 9

# Subtle enhancement
audiocleaner process recording.mp3 --enhance-speaker --speaker-boost 3
```

### Inspect a file before processing

```bash
audiocleaner info recording.mp3
```

Output:
```
File: recording.mp3
  Duration:    64.1s (1.1 min)
  Sample rate: 44100 Hz
  Channels:    2
  Format:      MP3
  Clipping:    0.0% of samples clipped
```

### Check job history

```bash
audiocleaner status
```

### Resume an interrupted job

Long recordings (1-2 hours) take 60-90 minutes to process. If the process is interrupted, resume it:

```bash
audiocleaner status             # find the job ID
audiocleaner resume <job-id>
```

## Supported formats

Input: MP3, WAV, FLAC, OGG, M4A, AAC  
Output: MP3 (default), WAV, FLAC

## Processing time

Roughly 0.75–1.5x real-time on CPU. A 2-hour recording takes approximately 1.5–3 hours. Jobs are checkpointed so you can cancel and resume without losing progress.

## Scripting / automation

Use `--quiet` and `--json` flags to suppress interactive output and get machine-readable results:

```bash
audiocleaner process recording.mp3 --enhance-speaker --no-preview --quiet --json
# {"status": "completed", "job_id": "...", "output": "recording_enhanced.mp3", "elapsed_s": 142.3}
```
