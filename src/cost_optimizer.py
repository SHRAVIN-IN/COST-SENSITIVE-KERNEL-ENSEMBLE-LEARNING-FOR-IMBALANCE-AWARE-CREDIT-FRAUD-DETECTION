"""Cost-sensitive decision threshold optimization on validation predictions.

Minimizes assumed experimental total misclassification cost:
    Total Cost = (C_FN * FN) + (C_FP * FP)

NOTE: Cost values are assumed experimental parameters for academic evaluation,
not actual banking or financial loss data.

Rules enforced:
- Uses validation predictions only (never loads test.csv).
- Does not modify trained model artifacts or prior result files.
"""

import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation import evaluate_predictions, plot_confusion_matrix

ENSEMBLE_PREDS_PATH = Path("results") / "ensemble" / "validation_predictions.csv"
BASELINE_PREDS_PATH = Path("results") / "baseline" / "validation_predictions.csv"
OUTPUT_DIR = Path("results") / "cost_optimization"

DEFAULT_COST_SCENARIOS = {
    "Scenario_A": {"c_fn": 5, "c_fp": 1},
    "Scenario_B": {"c_fn": 10, "c_fp": 1},
    "Scenario_C": {"c_fn": 20, "c_fp": 1},
}


def compute_total_cost(fn: int, fp: int, c_fn: float, c_fp: float) -> float:
    """Compute assumed experimental total misclassification cost."""
    return float(c_fn * fn + c_fp * fp)


def sweep_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cost_scenarios: dict = DEFAULT_COST_SCENARIOS,
    start: float = 0.01,
    stop: float = 0.99,
    step: float = 0.01,
) -> tuple[pd.DataFrame, dict]:
    """Evaluate thresholds from start to stop and identify cost-optimal threshold per scenario."""
    thresholds = np.round(np.arange(start, stop + step / 2, step), 2)
    rows: list[dict] = []

    for thr in thresholds:
        metrics = evaluate_predictions(y_true, y_prob, threshold=float(thr))
        row = {
            "threshold": float(thr),
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "mcc": metrics["mcc"],
            "tn": metrics["tn"],
            "fp": metrics["fp"],
            "fn": metrics["fn"],
            "tp": metrics["tp"],
        }
        for s_name, costs in cost_scenarios.items():
            row[f"cost_{s_name}"] = compute_total_cost(
                metrics["fn"], metrics["fp"], costs["c_fn"], costs["c_fp"]
            )
        rows.append(row)

    sweep_df = pd.DataFrame(rows)

    optimal: dict = {}
    for s_name, costs in cost_scenarios.items():
        cost_col = f"cost_{s_name}"
        best_idx = int(sweep_df[cost_col].idxmin())
        best_row = sweep_df.loc[best_idx]
        optimal[s_name] = {
            "c_fn": costs["c_fn"],
            "c_fp": costs["c_fp"],
            "note": "Assumed experimental cost value (not real banking data).",
            "optimal_threshold": float(best_row["threshold"]),
            "total_cost": float(best_row[cost_col]),
            "precision": float(best_row["precision"]),
            "recall": float(best_row["recall"]),
            "f1": float(best_row["f1"]),
            "mcc": float(best_row["mcc"]),
            "tn": int(best_row["tn"]),
            "fp": int(best_row["fp"]),
            "fn": int(best_row["fn"]),
            "tp": int(best_row["tp"]),
        }

    return sweep_df, optimal


def _plot_cost_curves(
    sweep_df: pd.DataFrame,
    optimal: dict,
    cost_scenarios: dict,
    output_dir: Path,
) -> Path:
    fig, ax = plt.subplots(figsize=(9, 5.5))
    colors = ["#2b6cb0", "#d69e2e", "#c53030"]
    for (s_name, costs), color in zip(cost_scenarios.items(), colors):
        col = f"cost_{s_name}"
        label = f"{s_name} (C_FN={costs['c_fn']}, C_FP={costs['c_fp']})"
        ax.plot(sweep_df["threshold"], sweep_df[col], label=label, color=color, linewidth=2)
        opt_t = optimal[s_name]["optimal_threshold"]
        opt_c = optimal[s_name]["total_cost"]
        ax.scatter([opt_t], [opt_c], color=color, s=60, zorder=5)
        ax.annotate(
            f"t*={opt_t:.2f} (cost={opt_c:.0f})",
            xy=(opt_t, opt_c),
            xytext=(opt_t + 0.03, opt_c + max(sweep_df[col].max() * 0.03, 5)),
            fontsize=8.5,
            color=color,
        )
    ax.axvline(0.5, color="gray", linestyle="--", linewidth=1, label="Default t=0.50")
    ax.set_title(
        "Estimated Total Cost vs. Threshold (Experimental Assumed Costs)",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Classification Threshold")
    ax.set_ylabel("Total Estimated Cost (Assumed Units)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_file = output_dir / "cost_vs_threshold.png"
    fig.savefig(out_file, dpi=150)
    plt.close(fig)
    return out_file


def _plot_precision_recall_threshold(
    sweep_df: pd.DataFrame,
    optimal: dict,
    output_dir: Path,
) -> Path:
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(sweep_df["threshold"], sweep_df["precision"], label="Precision", color="#2b6cb0", linewidth=2)
    ax.plot(sweep_df["threshold"], sweep_df["recall"], label="Recall", color="#c53030", linewidth=2)
    ax.plot(sweep_df["threshold"], sweep_df["f1"], label="F1-Score", color="#2f855a", linewidth=1.8, linestyle="--")
    for s_name, info in optimal.items():
        ax.axvline(
            info["optimal_threshold"],
            linestyle=":",
            alpha=0.75,
            label=f"{s_name} t*={info['optimal_threshold']:.2f}",
        )
    ax.set_title(
        "Precision, Recall, and F1 vs. Threshold (Soft Voting Kernel Ensemble)",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Classification Threshold")
    ax.set_ylabel("Score")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="best", fontsize=8.5)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_file = output_dir / "precision_recall_vs_threshold.png"
    fig.savefig(out_file, dpi=150)
    plt.close(fig)
    return out_file


def run_cost_optimization(
    ensemble_preds_path: Path | str = ENSEMBLE_PREDS_PATH,
    baseline_preds_path: Path | str = BASELINE_PREDS_PATH,
    output_dir: Path | str = OUTPUT_DIR,
    cost_scenarios: dict = DEFAULT_COST_SCENARIOS,
) -> tuple[pd.DataFrame, dict]:
    """Run full cost-sensitive threshold optimization on validation predictions."""
    ens_path = Path(ensemble_preds_path)
    base_path = Path(baseline_preds_path)
    if not ens_path.exists():
        raise FileNotFoundError(f"Ensemble validation predictions not found: '{ens_path}'")
    if not base_path.exists():
        raise FileNotFoundError(f"Baseline validation predictions not found: '{base_path}'")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ens_df = pd.read_csv(ens_path)
    base_df = pd.read_csv(base_path)

    y_true = ens_df["y_true"].values
    p_ens = ens_df["soft_voting_prob"].values

    sweep_df, optimal = sweep_thresholds(y_true, p_ens, cost_scenarios=cost_scenarios)
    sweep_df.to_csv(out_dir / "threshold_results.csv", index=False)

    with open(out_dir / "optimal_thresholds.json", "w", encoding="utf-8") as f:
        json.dump(optimal, f, indent=2)

    # Plots
    _plot_cost_curves(sweep_df, optimal, cost_scenarios, out_dir)
    _plot_precision_recall_threshold(sweep_df, optimal, out_dir)

    for s_name, info in optimal.items():
        m = evaluate_predictions(y_true, p_ens, threshold=info["optimal_threshold"])
        plot_confusion_matrix(
            m["confusion_matrix"],
            model_name=f"Soft Voting Ensemble ({s_name})",
            output_path=out_dir / f"cm_{s_name.lower()}.png",
            threshold=info["optimal_threshold"],
        )

    # Build comparison table across all scenarios
    comp_rows: list[dict] = []
    candidates = [
        ("soft_voting_ensemble_default", y_true, p_ens, 0.5),
        ("random_forest_default", base_df["y_true"].values, base_df["random_forest_prob"].values, 0.5),
        ("logistic_regression_default", base_df["y_true"].values, base_df["logistic_regression_prob"].values, 0.5),
    ]
    for s_name, info in optimal.items():
        candidates.append(
            (f"soft_voting_ensemble_{s_name}", y_true, p_ens, info["optimal_threshold"])
        )

    for label, yt, yp, thr in candidates:
        m = evaluate_predictions(yt, yp, threshold=thr)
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
        for s_name, costs in cost_scenarios.items():
            row[f"cost_{s_name}"] = compute_total_cost(
                m["fn"], m["fp"], costs["c_fn"], costs["c_fp"]
            )
        comp_rows.append(row)

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(out_dir / "cost_comparison.csv", index=False)

    return comp_df, optimal


if __name__ == "__main__":
    try:
        comparison_df, optimal_dict = run_cost_optimization()
        print("Cost-sensitive threshold optimization completed.")
        print("NOTE: Cost values are assumed experimental values, not real banking data.\n")
        for name, info in optimal_dict.items():
            print(
                f"{name} (C_FN={info['c_fn']}, C_FP={info['c_fp']}): "
                f"t*={info['optimal_threshold']:.2f} | Cost={info['total_cost']:.0f} | "
                f"P={info['precision']:.4f} R={info['recall']:.4f} "
                f"F1={info['f1']:.4f} MCC={info['mcc']:.4f} | "
                f"FP={info['fp']} FN={info['fn']} TP={info['tp']}"
            )
        print("\nCost comparison table:")
        print(comparison_df.to_string(index=False))
    except Exception as exc:
        print(f"ERROR during cost optimization: {exc}", file=sys.stderr)
        sys.exit(1)
