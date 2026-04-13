"""Audio I/O — decode/encode audio files and inspect metadata."""

from __future__ import annotations

import re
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
    try:
        import imageio_ffmpeg
        ffmpeg_path = Path(imageio_ffmpeg.get_ffmpeg_exe())
        ffprobe_path = ffmpeg_path.parent / ffmpeg_path.name.replace("ffmpeg", "ffprobe")
        if ffprobe_path.exists():
            return str(ffprobe_path)
    except ImportError:
        pass
    return _ffmpeg_exe()


def _probe_sr_channels(path: Path) -> tuple[int, int]:
    """Return (sample_rate, channels) using ffprobe or ffmpeg -i."""
    ffprobe = _ffprobe_exe()
    ffmpeg = _ffmpeg_exe()

    if "ffprobe" in ffprobe:
        probe = subprocess.run(
            [ffprobe, "-v", "error", "-select_streams", "a:0",
             "-show_entries", "stream=sample_rate,channels",
             "-of", "csv=p=0", str(path)],
            capture_output=True, text=True,
        )
        if probe.returncode == 0:
            parts = probe.stdout.strip().split(",")
            if len(parts) >= 2:
                return int(parts[0]), int(parts[1])

    # Fallback: parse from ffmpeg -i stderr
    probe = subprocess.run([ffmpeg, "-i", str(path)], capture_output=True, text=True)
    m = re.search(r"(\d+) Hz, (\w+)", probe.stderr)
    if not m:
        raise ValueError(f"Cannot probe audio file: {path}")
    sr = int(m.group(1))
    channels = 1 if m.group(2) == "mono" else 2
    return sr, channels


class AudioIO:
    """Handles reading and writing audio files via soundfile (with ffmpeg fallback)."""

    SUPPORTED_FORMATS = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac"}

    @staticmethod
    def inspect(path: Path) -> dict:
        """Return metadata and clipping analysis without loading the full file.

        Uses ffprobe/ffmpeg for duration/sr/channels. Clipping is estimated
        from a 30-second sample window at 30% into the file.
        """
        path = Path(path)
        ffmpeg = _ffmpeg_exe()
        ffprobe = _ffprobe_exe()

        # Probe sr, channels, and stream duration
        sr, channels = _probe_sr_channels(path)
        duration_s: float | None = None

        if "ffprobe" in ffprobe:
            probe = subprocess.run(
                [ffprobe, "-v", "error", "-select_streams", "a:0",
                 "-show_entries", "stream=duration",
                 "-of", "csv=p=0", str(path)],
                capture_output=True, text=True,
            )
            val = probe.stdout.strip()
            if val and val != "N/A":
                try:
                    duration_s = float(val)
                except ValueError:
                    pass

        if duration_s is None:
            probe2 = subprocess.run([ffmpeg, "-i", str(path)], capture_output=True, text=True)
            dm = re.search(r"Duration: (\d+):(\d+):(\d+\.?\d*)", probe2.stderr)
            if dm:
                h, m2, s = int(dm.group(1)), int(dm.group(2)), float(dm.group(3))
                duration_s = h * 3600 + m2 * 60 + s
            else:
                duration_s = 0.0

        # Sample a 30-second window for clipping estimate
        sample_start_s = max(0.0, duration_s * 0.3)
        sample_duration_s = min(30.0, duration_s)
        proc = subprocess.run(
            [ffmpeg, "-v", "error",
             "-ss", str(sample_start_s), "-t", str(sample_duration_s),
             "-i", str(path),
             "-f", "f32le", "-acodec", "pcm_f32le", "-"],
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
        """Load entire audio file as float32 stereo array.

        For large files prefer load_chunk() to avoid loading everything into RAM.

        Returns:
            audio: shape (2, samples) — always stereo float32
            sr: sample rate in Hz
        """
        path = Path(path)
        suffix = path.suffix.lower()

        if suffix in {".wav", ".flac", ".ogg"}:
            audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
            audio = audio.T
        else:
            audio, sr = AudioIO._decode_via_ffmpeg(path)

        return AudioIO._ensure_stereo(audio), sr

    @staticmethod
    def load_chunk(path: Path, start_s: float, duration_s: float) -> tuple[np.ndarray, int]:
        """Load a time slice without decoding the whole file.

        Uses soundfile seek for WAV/FLAC, ffmpeg input-seek for compressed formats.

        Args:
            path: audio file path
            start_s: start position in seconds
            duration_s: how many seconds to load

        Returns:
            audio: shape (2, samples) — stereo float32
            sr: sample rate in Hz
        """
        path = Path(path)
        suffix = path.suffix.lower()

        if suffix in {".wav", ".flac", ".ogg"}:
            with sf.SoundFile(str(path)) as f:
                sr = f.samplerate
                start_frame = int(start_s * sr)
                n_frames = int(duration_s * sr)
                f.seek(start_frame)
                audio = f.read(frames=n_frames, dtype="float32", always_2d=True)
            audio = audio.T  # (samples, ch) → (ch, samples)
        else:
            audio, sr = AudioIO._decode_chunk_via_ffmpeg(path, start_s, duration_s)

        return AudioIO._ensure_stereo(audio), sr

    @staticmethod
    def _ensure_stereo(audio: np.ndarray) -> np.ndarray:
        if audio.ndim == 1:
            return np.stack([audio, audio])
        if audio.shape[0] == 1:
            return np.concatenate([audio, audio], axis=0)
        return audio

    @staticmethod
    def _decode_via_ffmpeg(path: Path) -> tuple[np.ndarray, int]:
        """Decode entire file to float32 PCM via ffmpeg."""
        ffmpeg = _ffmpeg_exe()
        sr, channels = _probe_sr_channels(path)

        proc = subprocess.run(
            [ffmpeg, "-v", "error", "-i", str(path),
             "-f", "f32le", "-acodec", "pcm_f32le", "-"],
            capture_output=True,
        )
        if proc.returncode != 0:
            raise ValueError(f"ffmpeg decode failed: {proc.stderr.decode()}")

        raw = np.frombuffer(proc.stdout, dtype=np.float32)
        return _raw_to_array(raw, channels), sr

    @staticmethod
    def _decode_chunk_via_ffmpeg(
        path: Path, start_s: float, duration_s: float
    ) -> tuple[np.ndarray, int]:
        """Decode a time slice via ffmpeg input-seek (accurate for audio)."""
        ffmpeg = _ffmpeg_exe()
        sr, channels = _probe_sr_channels(path)

        proc = subprocess.run(
            [ffmpeg, "-v", "error",
             "-ss", f"{start_s:.6f}",   # input seek — fast and accurate for audio
             "-t", f"{duration_s:.6f}",
             "-i", str(path),
             "-f", "f32le", "-acodec", "pcm_f32le", "-"],
            capture_output=True,
        )
        if proc.returncode != 0:
            raise ValueError(f"ffmpeg chunk decode failed: {proc.stderr.decode()}")

        raw = np.frombuffer(proc.stdout, dtype=np.float32)
        return _raw_to_array(raw, channels), sr

    @staticmethod
    def save(
        audio: np.ndarray,
        path: Path,
        sr: int,
        bitrate: int = 192,
    ) -> None:
        """Save float32 stereo array to file (format from extension).

        WAV/FLAC: written as 32-bit float. MP3: encoded via ffmpeg.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        if path.suffix.lower() in {".wav", ".flac"}:
            sf.write(str(path), audio.T, sr, subtype="FLOAT")
            return

        channels, _ = audio.shape
        raw = audio.T.astype(np.float32).tobytes()
        proc = subprocess.run(
            [_ffmpeg_exe(), "-y", "-v", "error",
             "-f", "f32le", "-ar", str(sr), "-ac", str(channels),
             "-i", "pipe:0", "-b:a", f"{bitrate}k", str(path)],
            input=raw, capture_output=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg encode failed: {proc.stderr.decode()}")

    @staticmethod
    def get_duration(path: Path) -> float:
        """Return audio duration in seconds without loading the file."""
        probe = subprocess.run(
            [_ffprobe_exe(), "-v", "error",
             "-show_entries", "format=duration",
             "-of", "csv=p=0", str(path)],
            capture_output=True, text=True,
        )
        if probe.returncode == 0:
            try:
                return float(probe.stdout.strip())
            except ValueError:
                pass
        audio, sr = AudioIO.load(path)
        return audio.shape[-1] / sr


def _raw_to_array(raw: np.ndarray, channels: int) -> np.ndarray:
    """Reshape flat f32le PCM bytes into (channels, samples)."""
    if channels > 1:
        return raw.reshape(-1, channels).T
    audio = raw.reshape(1, -1)
    return np.concatenate([audio, audio], axis=0)  # mono → stereo
