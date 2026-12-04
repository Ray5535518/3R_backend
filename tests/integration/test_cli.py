"""Integration tests for the Iris prediction CLI."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from example.cli import main

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
IRIS_TEST_CSV = DATA_DIR / "iris_test.csv"
IRIS_TEST_FEATURES_CSV = DATA_DIR / "iris_test_features.csv"
IRIS_BAD_CSV = DATA_DIR / "iris_bad.csv"


def test_cli_main_predicts_test_csv(capsys) -> None:
    """CLI prints 30 prediction lines with species and probabilities on valid CSV."""
    exit_code = main(["--input", str(IRIS_TEST_CSV)])
    captured = capsys.readouterr()

    assert exit_code == 0
    lines = [line for line in captured.out.strip().splitlines() if line]
    assert len(lines) == 30
    assert "predicted_species=" in lines[0]
    assert "confidence=" in lines[0]
    assert "probabilities=" in lines[0]


def test_cli_subprocess_predicts_feature_only_csv() -> None:
    """Invoking `python -m example.cli --input ...` succeeds via subprocess."""
    completed = subprocess.run(
        [sys.executable, "-m", "example.cli", "--input", str(IRIS_TEST_FEATURES_CSV)],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0
    lines = [line for line in completed.stdout.strip().splitlines() if line]
    assert len(lines) == 30


def test_cli_main_rejects_bad_csv(capsys) -> None:
    """CLI returns exit code 1 and prints an error when required columns are missing."""
    exit_code = main(["--input", str(IRIS_BAD_CSV)])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "Missing required feature column" in captured.err


def test_cli_main_rejects_missing_file(capsys) -> None:
    """CLI returns exit code 1 when the input CSV path does not exist."""
    exit_code = main(["--input", str(DATA_DIR / "does_not_exist.csv")])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "Error:" in captured.err
