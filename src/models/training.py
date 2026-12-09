"""Evaluation and persistence shared by the training profiles."""

from hashlib import sha256
from importlib.metadata import version

from src.evaluation.evaluator import evaluate_all_models, evaluate_model_on_test, save_results
from src.explainability.local import sample_background
from src.models.trainer import calibrate_model, save_model_artifacts


def finish_training(selection, processed, config, project_root, dataset_path, profile):
    """Calibrate the validation winner and evaluate it on the untouched test split."""
    model = selection["best_model"]
    name = selection["best_model_name"]
    test_x, test_y = processed["X_test"], processed["y_test"]
    threshold = config["prediction"]["probability_threshold"]

    # Calibrate with cross-validation on the unresampled training rows.
    calibrated = calibrate_model(
        model, processed["X_train_original_scaled"], processed["y_train_original"], config, name
    )
    candidates = evaluate_all_models(selection["all_trained_models"], test_x, test_y)
    deployed = evaluate_model_on_test(calibrated, test_x, test_y, name, threshold=threshold)
    metrics = {
        "training_profile": profile,
        "seed": config["project"]["random_seed"],
        "libraries": {name: version(name) for name in ("scikit-learn", "numpy", "pandas", "scipy")},
        "dataset": str(dataset_path.relative_to(project_root).as_posix()),
        "dataset_sha256": sha256(dataset_path.read_bytes()).hexdigest(),
        "split_rows": {
            "train": len(processed["y_train_original"]),
            "validation": len(processed["y_val"]),
            "test": len(test_y),
        },
        "test_failures": int(test_y.sum()),
        "threshold": threshold,
        "calibration": config["calibration"]["method"],
        "selection_metrics": [
            {key: row[key] for key in ("model", "f1", "pr_auc")}
            for row in selection["comparison_table"]
        ],
        "test": {key: value for key, value in deployed.items() if key != "classification_report"},
    }
    artifacts = {
        "training_profile": profile,
        "best_model": model,
        "best_model_calibrated": calibrated,
        "best_model_name": name,
        "all_models": selection["all_trained_models"],
        "config": config,
        "test_results": candidates,
        "selection_results": {
            "best_model_name": name,
            "comparison_table": selection["comparison_table"],
        },
        "metrics": metrics,
        "shap_background": sample_background(
            processed["X_train_original"], config, config["shap"]["local_background_samples"]
        ),
        **{key: processed[key] for key in ("scaler", "feature_stats", "feature_names", "numerical_cols")},
    }
    save_model_artifacts(artifacts, config, project_root)
    save_results(metrics, config, project_root, "metrics.json")
    save_results(candidates, config, project_root, "model_comparison.json")
    uncalibrated = next(row for row in candidates if row["model"] == name)
    save_results({
        "brier_uncalibrated": uncalibrated["brier_score"],
        "brier_calibrated": deployed["brier_score"],
        "improvement": round(uncalibrated["brier_score"] - deployed["brier_score"], 4),
        "method": config["calibration"]["method"],
    }, config, project_root, "calibration_results.json")
    return artifacts
