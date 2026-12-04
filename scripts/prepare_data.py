"""Generate stratified Iris test datasets and negative test fixtures."""

from __future__ import annotations

import argparse
from pathlib import Path

from example.demo_module import (
    FEATURE_COLUMNS,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
    load_iris_splits,
)


def prepare_datasets(
    output_dir: Path,
    random_state: int = RANDOM_STATE,
    test_size: int = TEST_SIZE,
) -> dict[str, Path]:
    """Create Iris test CSV fixtures under output_dir using stratified sampling."""
    output_dir.mkdir(parents=True, exist_ok=True)
    train_df, test_df = load_iris_splits(
        random_state=random_state,
        test_size=test_size,
    )

    test_labeled_path = output_dir / "iris_test.csv"
    test_features_path = output_dir / "iris_test_features.csv"
    bad_csv_path = output_dir / "iris_bad.csv"

    test_df.to_csv(test_labeled_path, index=False)
    test_df[list(FEATURE_COLUMNS)].to_csv(test_features_path, index=False)
    test_df[["sepal_length", "sepal_width"]].head(5).to_csv(bad_csv_path, index=False)

    species_counts = test_df[TARGET_COLUMN].value_counts().sort_index().to_dict()
    print(
        f"Training split size: {len(train_df)} rows (held in-memory deterministically)"
    )
    print(f"Testing split size : {len(test_df)} rows ({species_counts})")
    print(f"Saved labeled test CSV : {test_labeled_path}")
    print(f"Saved feature-only CSV : {test_features_path}")
    print(f"Saved bad-schema CSV   : {bad_csv_path}")

    return {
        "test_labeled": test_labeled_path,
        "test_features": test_features_path,
        "bad_csv": bad_csv_path,
    }


def main() -> None:
    """CLI entry point for generating Iris test CSV datasets."""
    parser = argparse.ArgumentParser(
        description="Prepare stratified Iris test and error-handling CSV files."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("tests/data"),
        help="Directory where generated test CSV files will be stored.",
    )
    args = parser.parse_args()
    prepare_datasets(output_dir=args.output_dir)


if __name__ == "__main__":
    main()
