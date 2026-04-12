"""Audio I/O — decode/encode audio files and inspect metadata."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf


def _ffmpeg_exe() -> str:
    """Return path to ffmpeg binary — system install or bundled fallback."""
    system = shutil.which("ffmpeg")
    if system:
        return system
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise RuntimeError(
            "ffmpeg not found. Install it (https://ffmpeg.org) or run: "
            "pip install imageio-ffmpeg"
        )


def _ffprobe_exe() -> str:
    """Return path to ffprobe binary — system install or bundled fallback."""
    system = shutil.which("ffprobe")
    if system:
        return system
    # imageio-ffmpeg ships ffmpeg only; derive ffprobe path from ffmpeg path
    try:
        import imageio_ffmpeg
        ffmpeg_path = Path(imageio_ffmpeg.get_ffmpeg_exe())
        ffprobe_path = ffmpeg_path.parent / ffmpeg_path.name.replace("ffmpeg", "ffprobe")
        if ffprobe_path.exists():
            return str(ffprobe_path)
    except ImportError:
        pass
    # ffprobe not available — fall back to ffmpeg for probing
    return _ffmpeg_exe()


class AudioIO:
    """Handles reading and writing audio files via soundfile (with ffmpeg fallback)."""

    SUPPORTED_FORMATS = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac"}

    @staticmethod
    def inspect(path: Path) -> dict:
        """Return metadata and clipping analysis for an audio file.

        Uses ffprobe/ffmpeg for duration/sr/channels to avoid loading the full
        file.  Clipping is estimated by sampling a 30-second window.
        """
        path = Path(path)
        ffmpeg = _ffmpeg_exe()
        ffprobe = _ffprobe_exe()

        # Probe duration, sample rate, channels without decoding
        if "ffprobe" in ffprobe:
            probe = subprocess.run(
                [ffprobe, "-v", "error", "-select_streams", "a:0",
                 "-show_entries", "stream=sample_rate,channels,duration",
                 "-of", "csv=p=0", str(path)],
                capture_output=True, text=True,
            )
            parts = probe.stdout.strip().split(",")
            sr = int(parts[0])
            channels = int(parts[1]) if len(parts) > 1 else 2
            # duration may be in format entry instead
            duration_s = float(parts[2]) if len(parts) > 2 and parts[2] else None
        else:
            probe = subprocess.run([ffmpeg, "-i", str(path)], capture_output=True, text=True)
            import re
            m = re.search(r"(\d+) Hz, (\w+)", probe.stderr)
            sr = int(m.group(1)) if m else 44100
            channels = 1 if (m and m.group(2) == "mono") else 2
            duration_s = None

        if duration_s is None:
            # Parse from format duration line
            probe2 = subprocess.run(
                [ffmpeg, "-i", str(path)], capture_output=True, text=True,
            )
            import re
            dm = re.search(r"Duration: (\d+):(\d+):(\d+\.?\d*)", probe2.stderr)
            if dm:
                h, m2, s = int(dm.group(1)), int(dm.group(2)), float(dm.group(3))
                duration_s = h * 3600 + m2 * 60 + s
            else:
                duration_s = 0.0

        # Sample a 30-second window at 30% point for clipping estimate
        sample_start_s = max(0.0, duration_s * 0.3)
        sample_duration_s = min(30.0, duration_s)
        proc = subprocess.run(
            [
                ffmpeg, "-v", "error",
                "-ss", str(sample_start_s),
                "-t", str(sample_duration_s),
                "-i", str(path),
                "-f", "f32le", "-acodec", "pcm_f32le", "-",
            ],
            capture_output=True,
        )
        clipping_pct = 0.0
        if proc.returncode == 0 and proc.stdout:
            sample = np.frombuffer(proc.stdout, dtype=np.float32)
            clipped = int(np.sum(np.abs(sample) >= 0.999))
            clipping_pct = 100.0 * clipped / sample.size if sample.size > 0 else 0.0

        return {
            "duration_s": duration_s,
            "sample_rate": sr,
            "channels": channels,
            "format": path.suffix.lstrip(".").upper(),
            "clipping_pct": clipping_pct,
            "total_samples": int(duration_s * sr),
        }

    @staticmethod
    def load(path: Path) -> tuple[np.ndarray, int]:
        """
        Load audio file as float32 numpy array.

        Returns:
            audio: shape (channels, samples) — always 2D, always stereo
            sr: sample rate in Hz
        """
        path = Path(path)
        suffix = path.suffix.lower()

        # soundfile handles WAV, FLAC, OGG natively
        if suffix in {".wav", ".flac", ".ogg"}:
            audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
            audio = audio.T  # soundfile returns (samples, channels) → transpose to (channels, samples)
        else:
            # MP3, M4A, AAC: decode via ffmpeg to a temporary WAV in memory
            audio, sr = AudioIO._load_via_ffmpeg(path)

        # Ensure stereo
        if audio.ndim == 1:
            audio = np.stack([audio, audio])
        elif audio.shape[0] == 1:
            audio = np.concatenate([audio, audio], axis=0)

        return audio, sr

    @staticmethod
    def _load_via_ffmpeg(path: Path) -> tuple[np.ndarray, int]:
        """Decode any audio format to float32 PCM using ffmpeg."""
        # First, probe to get sample rate and channel count
        ffprobe = _ffprobe_exe()
        ffmpeg = _ffmpeg_exe()

        # Use ffmpeg -i to get stream info when ffprobe isn't a separate binary
        probe_cmd = (
            [ffprobe, "-v", "error", "-select_streams", "a:0",
             "-show_entries", "stream=sample_rate,channels", "-of", "csv=p=0", str(path)]
            if "ffprobe" in ffprobe
            else [ffmpeg, "-v", "error", "-i", str(path), "-f", "null", "-"]
        )

        if "ffprobe" in ffprobe:
            probe = subprocess.run(probe_cmd, capture_output=True, text=True)
            if probe.returncode != 0:
                raise ValueError(f"Cannot read audio file: {path}\n{probe.stderr}")
            parts = probe.stdout.strip().split(",")
            sr = int(parts[0])
            channels = int(parts[1]) if len(parts) > 1 else 2
        else:
            # Parse sr/channels from ffmpeg stderr (-i alone prints stream info then exits with error 1)
            probe = subprocess.run(
                [ffmpeg, "-i", str(path)],
                capture_output=True, text=True,
            )
            import re
            m = re.search(r"(\d+) Hz, (\w+)", probe.stderr)
            if not m:
                raise ValueError(f"Cannot probe audio file: {path}")
            sr = int(m.group(1))
            channels = 1 if m.group(2) == "mono" else 2

        # Decode to raw f32le PCM
        proc = subprocess.run(
            [
                ffmpeg, "-v", "error",
                "-i", str(path),
                "-f", "f32le",
                "-acodec", "pcm_f32le",
                "-",
            ],
            capture_output=True,
        )
        if proc.returncode != 0:
            raise ValueError(f"ffmpeg decode failed: {proc.stderr.decode()}")

        raw = np.frombuffer(proc.stdout, dtype=np.float32)
        if channels > 1:
            audio = raw.reshape(-1, channels).T
        else:
            audio = raw.reshape(1, -1)
            audio = np.concatenate([audio, audio], axis=0)  # mono → stereo

        return audio, sr

    @staticmethod
    def save(
        audio: np.ndarray,
        path: Path,
        sr: int,
        bitrate: int = 192,
    ) -> None:
        """
        Save float32 audio array to file.

        Args:
            audio: shape (channels, samples)
            path: output file path (format inferred from extension)
            sr: sample rate
            bitrate: for MP3 output
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # soundfile for WAV/FLAC — use 32-bit float to preserve precision
        if path.suffix.lower() in {".wav", ".flac"}:
            sf.write(str(path), audio.T, sr, subtype="FLOAT")
            return

        # MP3: encode via ffmpeg
        channels, samples = audio.shape
        raw = audio.T.astype(np.float32).tobytes()

        proc = subprocess.run(
            [
                _ffmpeg_exe(), "-y", "-v", "error",
                "-f", "f32le",
                "-ar", str(sr),
                "-ac", str(channels),
                "-i", "pipe:0",
                "-b:a", f"{bitrate}k",
                str(path),
            ],
            input=raw,
            capture_output=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg encode failed: {proc.stderr.decode()}")

    @staticmethod
    def get_duration(path: Path) -> float:
        """Return audio duration in seconds without loading the full file."""
        probe = subprocess.run(
            [
                _ffprobe_exe(), "-v", "error",
                "-show_entries", "format=duration",
                "-of", "csv=p=0",
                str(path),
            ],
            capture_output=True, text=True,
        )
        if probe.returncode == 0:
            try:
                return float(probe.stdout.strip())
            except ValueError:
                pass
        # Fallback: load and measure
        audio, sr = AudioIO.load(path)
        return audio.shape[-1] / sr
