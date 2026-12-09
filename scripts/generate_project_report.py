"""Generate a Markdown presentation report from the current trained model."""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loader import load_config
from src.models.trainer import load_model_artifacts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("presentation/model-report.md"))
    args = parser.parse_args()
    try:
        artifacts = load_model_artifacts(load_config(), PROJECT_ROOT)
    except FileNotFoundError as exc:
        parser.exit(1, f"{exc}\n")

    metrics = artifacts["metrics"]
    test = metrics["test"]
    split = metrics["split_rows"]
    (true_negatives, false_positives), (false_negatives, true_positives) = test["confusion_matrix"]
    lines = [
        "# Machine failure prediction",
        "",
        f"The {metrics['training_profile']} profile selected {test['model']} on validation F1. "
        f"The pipeline applied {metrics['calibration']} calibration before evaluation.",
        "",
        f"The AI4I split contains {split['train']:,} training, {split['validation']:,} validation, "
        f"and {split['test']:,} test rows, using seed {metrics['seed']}. The test set contains "
        f"{metrics['test_failures']} failures.",
        "",
        "| Metric | Held-out result |",
        "| --- | ---: |",
    ]
    for key, label in {
        "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
        "f1": "F1", "pr_auc": "Average precision", "roc_auc": "ROC-AUC", "brier_score": "Brier score",
    }.items():
        lines.append(f"| {label} | {test[key]:.4f} |")
    lines.extend([
        "",
        f"At the {metrics['threshold']:.0%} decision threshold, the model flagged "
        f"{true_positives} failures, missed {false_negatives}, and correctly left "
        f"{true_negatives} normal readings unflagged. There were {false_positives} false alarms.",
        "",
        "AI4I is synthetic. These scores describe a random split of this benchmark. "
        "Plant use requires evaluation on local telemetry over time.",
        "",
        "[AI4I 2020 Predictive Maintenance Dataset](https://doi.org/10.24432/C5HS5C)",
        "",
    ])
    output = PROJECT_ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
