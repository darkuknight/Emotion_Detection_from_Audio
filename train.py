from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split

from src.audio_features import EMOTION_LABELS, build_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an emotion classifier on RAVDESS.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Path to the RAVDESS root directory.")
    parser.add_argument("--output", type=Path, default=Path("models/emotion_model.pkl"))
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    examples = build_dataset(args.data_dir)

    if not examples:
        raise SystemExit(
            "No audio files were found. Point --data-dir at the extracted RAVDESS dataset root."
        )

    features = np.vstack([example.features for example in examples])
    labels = np.array([example.label_id for example in examples])
    label_order = sorted(set(labels))
    label_names = {value: EMOTION_LABELS[value] for value in label_order}

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=labels,
    )

    classifier = RandomForestClassifier(
        n_estimators=300,
        random_state=args.random_state,
        class_weight="balanced_subsample",
    )
    classifier.fit(X_train, y_train)

    predictions = classifier.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print(
        classification_report(
            y_test,
            predictions,
            labels=label_order,
            target_names=[label_names[label] for label in label_order],
            zero_division=0,
        )
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": classifier,
            "label_names": label_names,
            "label_order": label_order,
            "sample_rate": 22050,
            "mfcc_count": 40,
        },
        args.output,
    )
    print(f"Saved model bundle to {args.output}")


if __name__ == "__main__":
    main()
