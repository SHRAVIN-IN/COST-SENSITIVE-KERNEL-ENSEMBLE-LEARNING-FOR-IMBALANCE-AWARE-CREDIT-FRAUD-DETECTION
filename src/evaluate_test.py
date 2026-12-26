"""Final single-use evaluation on the untouched preprocessed test set.

Loads already-trained models directly and evaluates them on data/processed/test.csv.
- Does NOT retrain any model.
- Does NOT re-scale test.csv (already scaled in preprocessing).
- Does NOT tune thresholds or weights. Uses locked validation thresholds.
- Does NOT modify any prior validation results or model files.
"""

from pathlib import Path
import sys
import time
import joblib
import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cost_optimizer import compute_total_cost
from src.evaluation import evaluate_predictions, plot_confusion_matrix
from src.kernel_ensemble import (
    load_kernel_ensemble,
    predict_ensemble_probabilities,
    predict_hard_voting,
)

TEST_PATH = Path("data") / "processed" / "test.csv"
MODELS_DIR = Path("models")
VAL_COMPARISON_PATH = Path("results") / "model_comparison.csv"
FINAL_DIR = Path("results") / "final_test"
FINAL_RESULTS_PATH = Path("results") / "final_test_results.csv"
FINAL_COST_PATH = Path("results") / "final_test_cost_comparison.csv"
FINAL_PREDS_PATH = Path("results") / "final_test_predictions.csv"
FINAL_REPORT_PATH = Path("results") / "final_test_report.md"

TARGET_COL = "Class"

# Locked validation-selected thresholds (unchanged)
LOCKED_SCENARIOS = {
    "Scenario_A": {"c_fn": 5, "c_fp": 1, "threshold": 0.28},
    "Scenario_B": {"c_fn": 10, "c_fp": 1, "threshold": 0.28},
    "Scenario_C": {"c_fn": 20, "c_fp": 1, "threshold": 0.10},
}


def run_final_test_evaluation() -> tuple[pd.DataFrame, pd.DataFrame]:
    if not TEST_PATH.exists():
        raise FileNotFoundError(f"Test dataset not found: '{TEST_PATH}'")

    FINAL_DIR.mkdir(parents=True, exist_ok=True)

    df_test = pd.read_csv(TEST_PATH)
    X_test = df_test.drop(columns=[TARGET_COL])
    y_test = df_test[TARGET_COL].values

    preds_dict: dict[str, object] = {"y_true": y_test}
    results_rows: list[dict] = []

    # 1. Individual models (already trained, used directly on scaled test features)
    indiv_specs = [
        ("logistic_regression", MODELS_DIR / "logistic_regression.joblib", "predict_proba", 0.50),
        ("random_forest", MODELS_DIR / "random_forest.joblib", "predict_proba", 0.50),
        ("linear_svm", MODELS_DIR / "linear_svm.joblib", "decision_function", 0.00),
        ("rbf_svm", MODELS_DIR / "rbf_svm.joblib", "predict_proba", 0.50),
        ("polynomial_svm", MODELS_DIR / "polynomial_svm.joblib", "predict_proba", 0.50),
    ]

    for name, model_path, method, thr in indiv_specs:
        model = joblib.load(model_path)
        t0 = time.perf_counter()
        if method == "decision_function":
            scores = model.decision_function(X_test)
        else:
            scores = model.predict_proba(X_test)[:, 1]
        pred_time = time.perf_counter() - t0

        m = evaluate_predictions(y_test, scores, threshold=thr)
        plot_confusion_matrix(
            m["confusion_matrix"],
            model_name=f"{name.replace('_', ' ').title()} (Test)",
            output_path=FINAL_DIR / f"{name}_cm.png",
            threshold=thr,
        )

        preds_dict[f"{name}_score"] = scores
        preds_dict[f"{name}_pred"] = m["y_pred"]
        results_rows.append(
            {
                "model": name,
                "threshold": thr,
                "accuracy": m["accuracy"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "roc_auc": m["roc_auc"],
                "pr_auc": m["pr_auc"],
                "mcc": m["mcc"],
                "tn": m["tn"],
                "fp": m["fp"],
                "fn": m["fn"],
                "tp": m["tp"],
                "pred_time_sec": round(pred_time, 4),
            }
        )

    # 2. Soft & Hard Voting Kernel Ensembles
    bundle = load_kernel_ensemble(MODELS_DIR / "kernel_ensemble.joblib")
    p_soft, indiv_probs, ens_pred_time = predict_ensemble_probabilities(bundle, X_test)

    soft_m = evaluate_predictions(y_test, p_soft, threshold=0.50)
    plot_confusion_matrix(
        soft_m["confusion_matrix"],
        model_name="Soft Voting Kernel Ensemble (Test)",
        output_path=FINAL_DIR / "soft_voting_kernel_ensemble_cm.png",
        threshold=0.50,
    )
    preds_dict["soft_voting_prob"] = p_soft
    preds_dict["soft_voting_pred_0_50"] = soft_m["y_pred"]
    results_rows.append(
        {
            "model": "soft_voting_kernel_ensemble",
            "threshold": 0.50,
            "accuracy": soft_m["accuracy"],
            "precision": soft_m["precision"],
            "recall": soft_m["recall"],
            "f1": soft_m["f1"],
            "roc_auc": soft_m["roc_auc"],
            "pr_auc": soft_m["pr_auc"],
            "mcc": soft_m["mcc"],
            "tn": soft_m["tn"],
            "fp": soft_m["fp"],
            "fn": soft_m["fn"],
            "tp": soft_m["tp"],
            "pred_time_sec": round(ens_pred_time, 4),
        }
    )

    y_hard, vote_frac = predict_hard_voting(indiv_probs, threshold=0.50)
    hard_m = evaluate_predictions(y_test, vote_frac, threshold=2.0 / 3.0)
    plot_confusion_matrix(
        hard_m["confusion_matrix"],
        model_name="Hard Voting Kernel Ensemble (Test)",
        output_path=FINAL_DIR / "hard_voting_kernel_ensemble_cm.png",
        threshold=0.50,
    )
    preds_dict["hard_voting_vote_fraction"] = vote_frac
    preds_dict["hard_voting_pred"] = y_hard
    results_rows.append(
        {
            "model": "hard_voting_kernel_ensemble",
            "threshold": 0.50,
            "accuracy": hard_m["accuracy"],
            "precision": hard_m["precision"],
            "recall": hard_m["recall"],
            "f1": hard_m["f1"],
            "roc_auc": hard_m["roc_auc"],
            "pr_auc": hard_m["pr_auc"],
            "mcc": hard_m["mcc"],
            "tn": hard_m["tn"],
            "fp": hard_m["fp"],
            "fn": hard_m["fn"],
            "tp": hard_m["tp"],
            "pred_time_sec": round(ens_pred_time, 4),
        }
    )

    results_df = pd.DataFrame(results_rows)
    results_df.to_csv(FINAL_RESULTS_PATH, index=False)

    # 3. Cost-optimized locked scenarios on Soft Voting Kernel Ensemble (test set)
    cost_rows: list[dict] = []
    cost_candidates = [
        ("soft_voting_ensemble_default", p_soft, 0.50),
        ("random_forest_default", preds_dict["random_forest_score"], 0.50),
        ("logistic_regression_default", preds_dict["logistic_regression_score"], 0.50),
    ]
    for s_name, cfg in LOCKED_SCENARIOS.items():
        cost_candidates.append(
            (f"soft_voting_ensemble_{s_name}", p_soft, cfg["threshold"])
        )

    for label, probs, thr in cost_candidates:
        m = evaluate_predictions(y_test, probs, threshold=thr)
        if label.startswith("soft_voting_ensemble_Scenario_"):
            s_key = label.replace("soft_voting_ensemble_", "")
            plot_confusion_matrix(
                m["confusion_matrix"],
                model_name=f"Soft Voting Ensemble {s_key} (Test)",
                output_path=FINAL_DIR / f"soft_voting_{s_key.lower()}_cm.png",
                threshold=thr,
            )
            preds_dict[f"soft_voting_pred_{s_key}"] = m["y_pred"]

        row = {
            "model": label,
            "threshold": thr,
            "precision": m["precision"],
            "recall": m["recall"],
            "f1": m["f1"],
            "mcc": m["mcc"],
            "tn": m["tn"],
            "fp": m["fp"],
            "fn": m["fn"],
            "tp": m["tp"],
        }
        for s_name, cfg in LOCKED_SCENARIOS.items():
            row[f"cost_{s_name}"] = compute_total_cost(
                m["fn"], m["fp"], cfg["c_fn"], cfg["c_fp"]
            )
        cost_rows.append(row)

    cost_df = pd.DataFrame(cost_rows)
    cost_df.to_csv(FINAL_COST_PATH, index=False)
    pd.DataFrame(preds_dict).to_csv(FINAL_PREDS_PATH, index=False)

    # 4. Write concise markdown report
    _write_report(results_df, cost_df, len(y_test), int((y_test == 1).sum()))
    return results_df, cost_df


def _write_report(
    results_df: pd.DataFrame,
    cost_df: pd.DataFrame,
    n_test: int,
    n_fraud: int,
) -> None:
    lines = [
        "# Final Test Evaluation Report",
        "",
        f"**Test Set:** `data/processed/test.csv` ({n_test:,} transactions, {n_fraud:,} fraud, {n_test - n_fraud:,} legitimate)",
        "**Rule:** First and only final evaluation. No retraining, re-scaling, or threshold tuning performed.",
        "**Cost Disclaimer:** All cost values (`C_FN`, `C_FP`) are **assumed experimental values**, not real banking loss data.",
        "",
        "## 1. Test Performance (All 7 Models)",
        "| Model | Thr. | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | MCC | TN | FP | FN | TP | Pred (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in results_df.iterrows():
        lines.append(
            f"| {r['model']} | {r['threshold']:.2f} | {r['accuracy']:.4f} | {r['precision']:.4f} | "
            f"{r['recall']:.4f} | {r['f1']:.4f} | {r['roc_auc']:.4f} | {r['pr_auc']:.4f} | "
            f"{r['mcc']:.4f} | {int(r['tn']):,} | {int(r['fp']):,} | {int(r['fn']):,} | {int(r['tp']):,} | {r['pred_time_sec']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Locked Cost-Sensitive Threshold Scenarios (Assumed Experimental Costs)",
            "| Model | Thr. | Precision | Recall | F1 | MCC | FP | FN | Cost A (5/1) | Cost B (10/1) | Cost C (20/1) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, r in cost_df.iterrows():
        lines.append(
            f"| {r['model']} | {r['threshold']:.2f} | {r['precision']:.4f} | {r['recall']:.4f} | "
            f"{r['f1']:.4f} | {r['mcc']:.4f} | {int(r['fp']):,} | {int(r['fn']):,} | "
            f"{r['cost_Scenario_A']:.0f} | {r['cost_Scenario_B']:.0f} | {r['cost_Scenario_C']:.0f} |"
        )

    if VAL_COMPARISON_PATH.exists():
        val_df = pd.read_csv(VAL_COMPARISON_PATH)
        merged = val_df[["model", "f1", "roc_auc", "pr_auc", "mcc"]].merge(
            results_df[["model", "f1", "roc_auc", "pr_auc", "mcc"]],
            on="model",
            suffixes=("_val", "_test"),
        )
        lines.extend(
            [
                "",
                "## 3. Validation vs. Test Generalization",
                "| Model | Val F1 | Test F1 | Val ROC-AUC | Test ROC-AUC | Val PR-AUC | Test PR-AUC | Val MCC | Test MCC |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for _, r in merged.iterrows():
            lines.append(
                f"| {r['model']} | {r['f1_val']:.4f} | {r['f1_test']:.4f} | "
                f"{r['roc_auc_val']:.4f} | {r['roc_auc_test']:.4f} | "
                f"{r['pr_auc_val']:.4f} | {r['pr_auc_test']:.4f} | "
                f"{r['mcc_val']:.4f} | {r['mcc_test']:.4f} |"
            )

    lines.append("")
    FINAL_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    try:
        res_df, c_df = run_final_test_evaluation()
        print("Final test evaluation completed successfully.")
        print("\n=== ALL 7 MODELS (TEST SET) ===")
        print(res_df.to_string(index=False))
        print("\n=== COST SCENARIOS (TEST SET, ASSUMED EXPERIMENTAL COSTS) ===")
        print(c_df.to_string(index=False))
    except Exception as exc:
        print(f"ERROR during final test evaluation: {exc}", file=sys.stderr)
        sys.exit(1)
