"""Train the fixed-hyperparameter candidate models for a quick start."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from threadpoolctl import threadpool_limits

from src.data.loader import load_training_dataset
from src.models.trainer import artifact_path, evaluate_and_select_best
from src.models.training import finish_training
from src.preprocessing.pipeline import run_preprocessing_pipeline

logger = logging.getLogger(__name__)


def train_baseline(config, project_root=None, progress=None, generate_plots=True):
    """Train two candidates, select on validation F1 and persist the winner."""
    project_root = project_root or Path(__file__).resolve().parents[2]
    settings = config["baseline"]
    seed = config["project"]["random_seed"]
    config = {**config, "calibration": {**config["calibration"], "cv_folds": settings["calibration_folds"]}}

    def say(message):
        (progress or logger.info)(message)

    started = time.perf_counter()
    say("Loading the bundled training data...")
    raw, dataset_path = load_training_dataset(config, project_root)
    processed = run_preprocessing_pipeline(raw, config)
    trained = []
    with threadpool_limits(limits=settings["threads"]):
        for name, key, estimator in (
            ("Random Forest", "random_forest", RandomForestClassifier),
            ("HistGradientBoosting", "hist_gradient_boosting", HistGradientBoostingClassifier),
        ):
            say(f"Training {name}...")
            params = dict(settings[key])
            if config["imbalance"]["strategy"] != "class_weight":
                params["class_weight"] = None
            before = time.perf_counter()
            fitted = estimator(random_state=seed, **params).fit(processed["X_train"], processed["y_train"])
            trained.append({
                "name": name,
                "best_estimator": fitted,
                "best_params": params,
                "best_cv_score": None,
                "train_time_seconds": round(time.perf_counter() - before, 2),
                "model_type": "tree",
            })

        say("Selecting on validation data and evaluating on held-out data...")
        selection = evaluate_and_select_best(trained, processed["X_val"], processed["y_val"], config)
        artifacts = finish_training(selection, processed, config, project_root, dataset_path, "baseline")
        if generate_plots:
            _plot_evaluation(raw, processed, artifacts, config, project_root)

    return {
        "best_model_name": artifacts["best_model_name"],
        "test_results": artifacts["test_results"],
        "metrics": artifacts["metrics"],
        "elapsed_seconds": round(time.perf_counter() - started, 1),
        "model_dir": str(artifact_path(config, project_root).parent),
    }


def _plot_evaluation(raw, processed, artifacts, config, project_root):
    from matplotlib import pyplot as plt

    from src.evaluation.evaluator import (
        generate_all_plots,
        plot_class_distribution,
        plot_correlation_heatmap,
        plot_feature_distributions,
    )

    figures_dir = project_root / config["artifacts"]["figures_dir"]
    figures_dir.mkdir(parents=True, exist_ok=True)
    models = {**artifacts["all_models"], f'{artifacts["best_model_name"]} (Calibrated)': artifacts["best_model_calibrated"]}
    generate_all_plots(
        models, processed["X_test"], processed["y_test"], artifacts["test_results"], config, project_root
    )
    plot_class_distribution(raw[config["data"]["target_column"]], "Class distribution", figures_dir)
    eda = processed["X_train_unscaled"].assign(machine_failure=processed["y_train_original"])
    plot_feature_distributions(eda, "machine_failure", figures_dir)
    plot_correlation_heatmap(eda, figures_dir)
    plt.close("all")


def artifacts_present(config, project_root=None):
    """Return whether the current model bundle has been trained."""
    return artifact_path(config, project_root).is_file()
