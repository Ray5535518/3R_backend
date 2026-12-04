"""Command-line interface for Iris species prediction."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from example.demo_module import predict_csv


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the Iris prediction CLI."""
    parser = argparse.ArgumentParser(
        prog="iris-predict",
        description="Predict Iris species and class probabilities from a CSV file.",
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to the input CSV file containing Iris feature columns.",
    )
    return parser


def format_prediction_line(prediction: dict) -> str:
    """Format a single prediction dictionary as a human-readable stdout line."""
    probs_str = ", ".join(
        f"{species}={prob:.4f}" for species, prob in prediction["probabilities"].items()
    )
    return (
        f"row={prediction['row_index']} | "
        f"predicted_species={prediction['predicted_species']} | "
        f"confidence={prediction['confidence']:.4f} | "
        f"probabilities=({probs_str})"
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI prediction workflow and return a POSIX exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        predictions = predict_csv(args.input)
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    for prediction in predictions:
        print(format_prediction_line(prediction))
    return 0


if __name__ == "__main__":
    sys.exit(main())
