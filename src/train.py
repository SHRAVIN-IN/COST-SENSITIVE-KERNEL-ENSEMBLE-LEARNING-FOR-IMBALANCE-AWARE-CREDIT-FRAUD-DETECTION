"""Training and validation orchestration for baseline and kernel SVM models.

Rules enforced:
- Loads ONLY data/processed/train.csv and data/processed/val.csv.
- Never loads or touches test.csv.
- Trains strictly on training data.
- Keeps baseline and kernel results separate.
"""

import argparse
from pathlib import Path
import sys
import time
import joblib
import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation import evaluate_predictions, plot_confusion_matrix
from src.kernel_ensemble import (
    EQUAL_WEIGHTS,
    calibrate_linear_svm,
    predict_ensemble_probabilities,
    predict_hard_voting,
)
from src.models import get_baseline_models, get_kernel_models

TRAIN_PATH = Path("data") / "processed" / "train.csv"
VAL_PATH = Path("data") / "processed" / "val.csv"
MODELS_DIR = Path("models")
BASELINE_RESULTS_PATH = Path("results") / "baseline_results.csv"
BASELINE_DIR = Path("results") / "baseline"
KERNEL_RESULTS_PATH = Path("results") / "kernel_results.csv"
KERNEL_DIR = Path("results") / "kernel"
ENSEMBLE_RESULTS_PATH = Path("results") / "ensemble_results.csv"
ENSEMBLE_DIR = Path("results") / "ensemble"
MODEL_COMPARISON_PATH = Path("results") / "model_comparison.csv"
TARGET_COL = "Class"
DEFAULT_THRESHOLD = 0.5
KERNEL_SUBSET_SIZE = 30000


def load_split(path: Path | str, target_col: str = TARGET_COL) -> tuple[pd.DataFrame, pd.Series]:
    """Load a preprocessed split CSV and separate features and target."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Processed split not found: '{file_path}'")
    df = pd.read_csv(file_path)
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' missing from '{file_path}'")
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y


def create_fraud_preserving_subset(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    max_samples: int = KERNEL_SUBSET_SIZE,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Create a class-aware training subset preserving all fraud samples where feasible."""
    fraud_idx = y_train[y_train == 1].index
    legit_idx = y_train[y_train == 0].index

    n_fraud = len(fraud_idx)
    if n_fraud >= max_samples:
        selected_fraud = fraud_idx[:max_samples]
        selected_legit = legit_idx[:0]
    else:
        n_legit_needed = min(len(legit_idx), max_samples - n_fraud)
        selected_fraud = fraud_idx
        selected_legit = legit_idx.to_series().sample(
            n=n_legit_needed, random_state=random_state
        ).index

    selected_idx = selected_fraud.union(selected_legit)
    X_sub = X_train.loc[selected_idx].sample(frac=1.0, random_state=random_state)
    y_sub = y_train.loc[X_sub.index]

    info = {
        "total_samples": int(len(y_sub)),
        "fraud_samples": int((y_sub == 1).sum()),
        "legit_samples": int((y_sub == 0).sum()),
        "strategy": "all_fraud_preserved_plus_random_legitimate",
    }
    return X_sub, y_sub, info


def run_baseline_training(
    train_path: Path | str = TRAIN_PATH,
    val_path: Path | str = VAL_PATH,
    models_dir: Path | str = MODELS_DIR,
    results_path: Path | str = BASELINE_RESULTS_PATH,
    baseline_dir: Path | str = BASELINE_DIR,
    threshold: float = DEFAULT_THRESHOLD,
) -> pd.DataFrame:
    """Train baseline models on train split and evaluate on validation split."""
    X_train, y_train = load_split(train_path)
    X_val, y_val = load_split(val_path)

    models_out = Path(models_dir)
    models_out.mkdir(parents=True, exist_ok=True)
    baseline_out = Path(baseline_dir)
    baseline_out.mkdir(parents=True, exist_ok=True)
    results_file = Path(results_path)
    results_file.parent.mkdir(parents=True, exist_ok=True)

    models = get_baseline_models(random_state=42)
    records: list[dict] = []
    pred_df = pd.DataFrame({"y_true": y_val.values})

    for name, model in models.items():
        print(f"\nTraining {name} on {len(X_train):,} samples...")
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        train_time = time.perf_counter() - t0

        t1 = time.perf_counter()
        y_prob = model.predict_proba(X_val)[:, 1]
        pred_time = time.perf_counter() - t1

        metrics = evaluate_predictions(y_val.values, y_prob, threshold=threshold)

        joblib.dump(model, models_out / f"{name}.joblib")
        plot_confusion_matrix(
            metrics["confusion_matrix"],
            model_name=name.replace("_", " ").title(),
            output_path=baseline_out / f"{name}_cm.png",
            threshold=threshold,
        )

        pred_df[f"{name}_prob"] = y_prob
        pred_df[f"{name}_pred"] = metrics["y_pred"]

        records.append(
            {
                "model": name,
                "train_samples": len(X_train),
                "threshold": metrics["threshold"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "roc_auc": metrics["roc_auc"],
                "pr_auc": metrics["pr_auc"],
                "mcc": metrics["mcc"],
                "tn": metrics["tn"],
                "fp": metrics["fp"],
                "fn": metrics["fn"],
                "tp": metrics["tp"],
                "train_time_sec": round(train_time, 4),
                "pred_time_sec": round(pred_time, 4),
            }
        )

    results_df = pd.DataFrame(records)
    results_df.to_csv(results_file, index=False)
    pred_df.to_csv(baseline_out / "validation_predictions.csv", index=False)
    return results_df


def run_kernel_training(
    train_path: Path | str = TRAIN_PATH,
    val_path: Path | str = VAL_PATH,
    models_dir: Path | str = MODELS_DIR,
    results_path: Path | str = KERNEL_RESULTS_PATH,
    kernel_dir: Path | str = KERNEL_DIR,
    max_kernel_samples: int = KERNEL_SUBSET_SIZE,
) -> pd.DataFrame:
    """Train LinearSVC (full train) and RBF/Poly SVC (fraud-preserving subset) and evaluate on full val."""
    X_train, y_train = load_split(train_path)
    X_val, y_val = load_split(val_path)

    models_out = Path(models_dir)
    models_out.mkdir(parents=True, exist_ok=True)
    kernel_out = Path(kernel_dir)
    kernel_out.mkdir(parents=True, exist_ok=True)
    results_file = Path(results_path)
    results_file.parent.mkdir(parents=True, exist_ok=True)

    X_sub, y_sub, sub_info = create_fraud_preserving_subset(
        X_train, y_train, max_samples=max_kernel_samples, random_state=42
    )
    print(
        f"Kernel SVC subset prepared: {sub_info['total_samples']:,} samples "
        f"(Fraud={sub_info['fraud_samples']:,}, Legit={sub_info['legit_samples']:,}, "
        f"strategy={sub_info['strategy']})."
    )

    models = get_kernel_models(random_state=42)
    records: list[dict] = []
    pred_df = pd.DataFrame({"y_true": y_val.values})

    for name, model in models.items():
        if name == "linear_svm":
            X_fit, y_fit = X_train, y_train
            score_type = "decision_function"
            threshold = 0.0
        else:
            X_fit, y_fit = X_sub, y_sub
            score_type = "predict_proba"
            threshold = DEFAULT_THRESHOLD

        print(f"\nTraining {name} on {len(X_fit):,} samples...")
        try:
            t0 = time.perf_counter()
            model.fit(X_fit, y_fit)
            train_time = time.perf_counter() - t0

            t1 = time.perf_counter()
            if score_type == "decision_function":
                y_score = model.decision_function(X_val)
            else:
                y_score = model.predict_proba(X_val)[:, 1]
            pred_time = time.perf_counter() - t1

            metrics = evaluate_predictions(y_val.values, y_score, threshold=threshold)

            joblib.dump(model, models_out / f"{name}.joblib")
            plot_confusion_matrix(
                metrics["confusion_matrix"],
                model_name=name.replace("_", " ").title(),
                output_path=kernel_out / f"{name}_cm.png",
                threshold=threshold,
            )

            col_suffix = "score" if score_type == "decision_function" else "prob"
            pred_df[f"{name}_{col_suffix}"] = y_score
            pred_df[f"{name}_pred"] = metrics["y_pred"]

            records.append(
                {
                    "model": name,
                    "train_samples": len(X_fit),
                    "score_type": score_type,
                    "threshold": metrics["threshold"],
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "f1": metrics["f1"],
                    "roc_auc": metrics["roc_auc"],
                    "pr_auc": metrics["pr_auc"],
                    "mcc": metrics["mcc"],
                    "tn": metrics["tn"],
                    "fp": metrics["fp"],
                    "fn": metrics["fn"],
                    "tp": metrics["tp"],
                    "train_time_sec": round(train_time, 4),
                    "pred_time_sec": round(pred_time, 4),
                    "status": "ok",
                }
            )
            print(
                f"  Done in {train_time:.2f}s (pred {pred_time:.3f}s) | "
                f"P={metrics['precision']:.4f} R={metrics['recall']:.4f} "
                f"F1={metrics['f1']:.4f} ROC-AUC={metrics['roc_auc']:.4f} "
                f"PR-AUC={metrics['pr_auc']:.4f} MCC={metrics['mcc']:.4f}"
            )
        except Exception as exc:
            print(f"  ERROR training {name}: {exc}", file=sys.stderr)
            records.append(
                {
                    "model": name,
                    "train_samples": len(X_fit),
                    "score_type": score_type,
                    "threshold": threshold,
                    "status": f"failed: {exc}",
                }
            )

    results_df = pd.DataFrame(records)
    results_df.to_csv(results_file, index=False)
    pred_df.to_csv(kernel_out / "validation_predictions.csv", index=False)
    return results_df


def run_ensemble_training(
    train_path: Path | str = TRAIN_PATH,
    val_path: Path | str = VAL_PATH,
    models_dir: Path | str = MODELS_DIR,
    results_path: Path | str = ENSEMBLE_RESULTS_PATH,
    ensemble_dir: Path | str = ENSEMBLE_DIR,
    comparison_path: Path | str = MODEL_COMPARISON_PATH,
    threshold: float = DEFAULT_THRESHOLD,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calibrate LinearSVC on training data, build soft/hard kernel ensembles, and evaluate on validation."""
    X_train, y_train = load_split(train_path)
    X_val, y_val = load_split(val_path)

    models_out = Path(models_dir)
    ensemble_out = Path(ensemble_dir)
    ensemble_out.mkdir(parents=True, exist_ok=True)
    results_file = Path(results_path)
    results_file.parent.mkdir(parents=True, exist_ok=True)

    # Load existing trained RBF-SVM and Polynomial SVM
    rbf_path = models_out / "rbf_svm.joblib"
    poly_path = models_out / "polynomial_svm.joblib"
    if not rbf_path.exists() or not poly_path.exists():
        raise FileNotFoundError(
            "Required kernel models (rbf_svm.joblib / polynomial_svm.joblib) not found in models/."
        )
    rbf_svm = joblib.load(rbf_path)
    poly_svm = joblib.load(poly_path)

    # Fit sigmoid calibration for LinearSVC strictly on training data (5-fold stratified CV)
    print("\nCalibrating LinearSVC (5-fold StratifiedKFold, sigmoid) on training data...")
    cal_linear_svm, cal_time = calibrate_linear_svm(X_train, y_train, random_state=42, n_splits=5)
    print(f"  Calibration completed in {cal_time:.2f}s.")

    bundle = {
        "calibrated_linear_svm": cal_linear_svm,
        "rbf_svm": rbf_svm,
        "polynomial_svm": poly_svm,
        "weights": EQUAL_WEIGHTS,
        "threshold": threshold,
        "model_names": ["linear_svm_calibrated", "rbf_svm", "polynomial_svm"],
    }
    joblib.dump(bundle, models_out / "kernel_ensemble.joblib")

    # Predict probabilities on full validation set
    p_soft, indiv_probs, pred_time = predict_ensemble_probabilities(bundle, X_val)
    soft_metrics = evaluate_predictions(y_val.values, p_soft, threshold=threshold)
    plot_confusion_matrix(
        soft_metrics["confusion_matrix"],
        model_name="Soft Voting Kernel Ensemble",
        output_path=ensemble_out / "soft_voting_cm.png",
        threshold=threshold,
    )

    # Hard voting ensemble (majority vote >= 2/3)
    y_hard, vote_frac = predict_hard_voting(indiv_probs, threshold=threshold)
    hard_metrics = evaluate_predictions(y_val.values, vote_frac, threshold=2.0 / 3.0)
    plot_confusion_matrix(
        hard_metrics["confusion_matrix"],
        model_name="Hard Voting Kernel Ensemble",
        output_path=ensemble_out / "hard_voting_cm.png",
        threshold=threshold,
    )

    records = [
        {
            "model": "soft_voting_kernel_ensemble",
            "threshold": soft_metrics["threshold"],
            "accuracy": soft_metrics["accuracy"],
            "precision": soft_metrics["precision"],
            "recall": soft_metrics["recall"],
            "f1": soft_metrics["f1"],
            "roc_auc": soft_metrics["roc_auc"],
            "pr_auc": soft_metrics["pr_auc"],
            "mcc": soft_metrics["mcc"],
            "tn": soft_metrics["tn"],
            "fp": soft_metrics["fp"],
            "fn": soft_metrics["fn"],
            "tp": soft_metrics["tp"],
            "train_time_sec": round(cal_time, 4),
            "pred_time_sec": round(pred_time, 4),
        },
        {
            "model": "hard_voting_kernel_ensemble",
            "threshold": threshold,
            "accuracy": hard_metrics["accuracy"],
            "precision": hard_metrics["precision"],
            "recall": hard_metrics["recall"],
            "f1": hard_metrics["f1"],
            "roc_auc": hard_metrics["roc_auc"],
            "pr_auc": hard_metrics["pr_auc"],
            "mcc": hard_metrics["mcc"],
            "tn": hard_metrics["tn"],
            "fp": hard_metrics["fp"],
            "fn": hard_metrics["fn"],
            "tp": hard_metrics["tp"],
            "train_time_sec": round(cal_time, 4),
            "pred_time_sec": round(pred_time, 4),
        },
    ]

    ensemble_df = pd.DataFrame(records)
    ensemble_df.to_csv(results_file, index=False)

    # Save validation predictions and probabilities for downstream cost optimization
    pred_df = pd.DataFrame(
        {
            "y_true": y_val.values,
            "linear_svm_cal_prob": indiv_probs["linear_svm_calibrated"],
            "rbf_svm_prob": indiv_probs["rbf_svm"],
            "polynomial_svm_prob": indiv_probs["polynomial_svm"],
            "soft_voting_prob": p_soft,
            "soft_voting_pred": soft_metrics["y_pred"],
            "hard_voting_vote_fraction": vote_frac,
            "hard_voting_pred": y_hard,
        }
    )
    pred_df.to_csv(ensemble_out / "validation_predictions.csv", index=False)

    # Build combined comparison table across all 7 models
    frames = []
    for path in [BASELINE_RESULTS_PATH, KERNEL_RESULTS_PATH]:
        if path.exists():
            df_part = pd.read_csv(path)
            if "accuracy" not in df_part.columns and {"tn", "fp", "fn", "tp"}.issubset(df_part.columns):
                total = df_part["tn"] + df_part["fp"] + df_part["fn"] + df_part["tp"]
                df_part["accuracy"] = (df_part["tn"] + df_part["tp"]) / total
            frames.append(df_part)
    frames.append(ensemble_df)

    cols = [
        "model", "threshold", "accuracy", "precision", "recall", "f1",
        "roc_auc", "pr_auc", "mcc", "tn", "fp", "fn", "tp",
        "train_time_sec", "pred_time_sec",
    ]
    comparison_df = pd.concat(
        [f[[c for c in cols if c in f.columns]] for f in frames],
        ignore_index=True,
    )
    comparison_df.to_csv(Path(comparison_path), index=False)

    return ensemble_df, comparison_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Train fraud detection models.")
    parser.add_argument(
        "--stage",
        choices=["baseline", "kernel", "ensemble"],
        default="ensemble",
        help="Which model stage to train and evaluate.",
    )
    args = parser.parse_args()

    if args.stage == "baseline":
        df_results = run_baseline_training()
        print("\nSaved baseline results to:", BASELINE_RESULTS_PATH)
        print(df_results.to_string(index=False))
    elif args.stage == "kernel":
        df_results = run_kernel_training()
        print("\nSaved kernel results to:", KERNEL_RESULTS_PATH)
        print(df_results.to_string(index=False))
    else:
        ens_df, comp_df = run_ensemble_training()
        print("\nSaved ensemble results to:", ENSEMBLE_RESULTS_PATH)
        print(ens_df.to_string(index=False))
        print("\nSaved model comparison to:", MODEL_COMPARISON_PATH)
        print(comp_df.to_string(index=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR during training: {exc}", file=sys.stderr)
        sys.exit(1)
