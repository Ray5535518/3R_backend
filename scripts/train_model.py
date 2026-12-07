"""Train the Iris classification model once locally and export JSON parameters."""

from __future__ import annotations

import argparse
from pathlib import Path

from example.demo_module import (
    DEFAULT_MODEL_PATH,
    RANDOM_STATE,
    TEST_SIZE,
    evaluate_model,
    load_iris_splits,
    save_model_parameters,
    train_model,
)


def main() -> None:
    """Train on the 120-row Iris split and persist learned parameters to JSON."""
    parser = argparse.ArgumentParser(
        description="Train the Iris model locally and save parameters to JSON."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Output path for the serialized model parameter JSON file.",
    )
    args = parser.parse_args()

    train_df, test_df = load_iris_splits(
        random_state=RANDOM_STATE,
        test_size=TEST_SIZE,
    )
    model = train_model(train_df=train_df, random_state=RANDOM_STATE)
    saved_path = save_model_parameters(model, model_path=args.output)
    accuracy = evaluate_model(test_df=test_df, model=model)

    print(f"Trained on {len(train_df)} rows (random_state={RANDOM_STATE})")
    print(f"Evaluated on {len(test_df)} stratified test rows: accuracy={accuracy:.4f}")
    print(f"Saved pretrained model parameters to: {saved_path}")


if __name__ == "__main__":
    main()
