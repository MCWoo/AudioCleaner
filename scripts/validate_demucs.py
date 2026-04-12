"""Phase 0 validation — test Demucs on sample recordings.

Run: .venv/Scripts/python scripts/validate_demucs.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from audiocleaner.processing.audio_io import AudioIO
from audiocleaner.processing.voice_isolate import VoiceIsolator
from audiocleaner.processing.remix import remix

RESOURCES = Path(__file__).parent.parent / "resources"
OUT_DIR = Path(__file__).parent.parent / "validation_output"
OUT_DIR.mkdir(exist_ok=True)


def validate(audio_file: Path) -> None:
    print(f"\n{'='*60}")
    print(f"File: {audio_file.name}")
    print(f"{'='*60}")

    meta = AudioIO.inspect(audio_file)
    print(f"Duration:  {meta['duration_s']:.1f}s ({meta['duration_s']/60:.1f} min)")
    print(f"Sample rate: {meta['sample_rate']} Hz")
    print(f"Clipping:  {meta['clipping_pct']:.1f}%")

    # For long files, just test on a 30-second excerpt
    audio, sr = AudioIO.load(audio_file)
    test_duration_s = min(30.0, audio.shape[1] / sr)
    test_samples = int(test_duration_s * sr)
    # Pick middle of file for representative content
    mid = audio.shape[1] // 2
    start = max(0, mid - test_samples // 2)
    snippet = audio[:, start:start + test_samples]

    print(f"\nTesting on {test_duration_s:.0f}s excerpt (from {start/sr:.0f}s)...")
    print("Running Demucs (this may take a minute)...\n")

    isolator = VoiceIsolator()
    chunks_done = [0]

    def progress(pct: float) -> None:
        bar = int(pct * 30)
        print(f"\r  [{'#'*bar}{'.'*(30-bar)}] {pct*100:.0f}%", end="", flush=True)

    stems = isolator.separate(snippet, sr, progress_callback=progress)
    print()

    # Report stem energy levels
    print("\nStem energy levels (RMS):")
    for name, stem in stems.items():
        rms = float((stem ** 2).mean() ** 0.5)
        input_rms = float((snippet ** 2).mean() ** 0.5)
        ratio_db = 20 * __import__("math").log10(rms / input_rms + 1e-8)
        print(f"  {name:10s}: {rms:.4f}  ({ratio_db:+.1f} dB vs input)")

    # Save stems and the enhanced mix
    for name, stem in stems.items():
        out = OUT_DIR / f"{audio_file.stem}_{name}.wav"
        AudioIO.save(stem, out, sr)

    mixed = remix(stems, speaker_boost_db=6.0, background_reduction_db=6.0)
    enhanced_out = OUT_DIR / f"{audio_file.stem}_enhanced.wav"
    AudioIO.save(mixed, enhanced_out, sr)

    # Save the original excerpt too for comparison
    original_out = OUT_DIR / f"{audio_file.stem}_original_excerpt.wav"
    AudioIO.save(snippet, original_out, sr)

    print(f"\nOutput files in: {OUT_DIR}/")
    print(f"  {audio_file.stem}_original_excerpt.wav  (listen to this first)")
    print(f"  {audio_file.stem}_vocals.wav            (isolated vocals stem)")
    print(f"  {audio_file.stem}_enhanced.wav          (boosted speaker mix)")
    print(f"\nDone. Listen and compare the originals vs enhanced.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="*", help="Specific files to validate (default: all in resources/)")
    args = parser.parse_args()

    if args.files:
        files = [Path(f) for f in args.files]
    else:
        files = list(RESOURCES.glob("*.mp3"))
        if not files:
            print("No MP3 files found in resources/")
            sys.exit(1)
        # Start with the smaller file (clipping sample) for fast feedback
        files.sort(key=lambda f: f.stat().st_size)

    for f in files:
        validate(f)
