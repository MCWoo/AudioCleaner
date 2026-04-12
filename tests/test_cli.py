"""Tests for CLI commands."""

from typer.testing import CliRunner
from audiocleaner.cli.main import app

runner = CliRunner()


def test_help():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "enhance" in result.output.lower() or "process" in result.output.lower()


def test_process_no_mode_shows_help():
    result = runner.invoke(app, ["process", "fake.mp3"])
    assert result.exit_code == 2
    assert "--enhance-speaker" in result.output


def test_process_missing_file():
    result = runner.invoke(app, ["process", "nonexistent.mp3", "--enhance-speaker"])
    assert result.exit_code == 1
    assert "not found" in result.output.lower()


def test_info_missing_file():
    result = runner.invoke(app, ["info", "nonexistent.mp3"])
    assert result.exit_code == 1
