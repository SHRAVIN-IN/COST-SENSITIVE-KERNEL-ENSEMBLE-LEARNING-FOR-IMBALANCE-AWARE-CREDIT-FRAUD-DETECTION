"""Exploratory Data Analysis (EDA) for Credit Card Fraud Detection.

Reads data/raw/creditcard.csv without modifying it, computes summary statistics,
saves visualizations to results/eda/, and writes reports/eda_report.md.
"""

from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import DEFAULT_DATA_PATH, load_credit_card_data

RESULTS_DIR = Path("results") / "eda"
REPORT_PATH = Path("reports") / "eda_report.md"


def run_eda(
    data_path: Path | str = DEFAULT_DATA_PATH,
    results_dir: Path | str = RESULTS_DIR,
    report_path: Path | str = REPORT_PATH,
) -> dict:
    """Execute full EDA, save plots, and write a concise markdown report."""
    df = load_credit_card_data(data_path)

    results_path = Path(results_dir)
    results_path.mkdir(parents=True, exist_ok=True)
    report_file = Path(report_path)
    report_file.parent.mkdir(parents=True, exist_ok=True)

    # 1. Shape, columns, dtypes
    n_rows, n_cols = df.shape
    columns = list(df.columns)
    dtypes_summary = df.dtypes.astype(str).value_counts().to_dict()

    # 2. Missing values
    missing_per_col = df.isnull().sum()
    total_missing = int(missing_per_col.sum())

    # 3. Duplicate rows (do NOT drop)
    duplicate_count = int(df.duplicated().sum())
    duplicate_pct = (duplicate_count / n_rows) * 100.0 if n_rows else 0.0

    # 4. Class counts, fraud percentage, imbalance ratio
    class_counts = df["Class"].value_counts().sort_index()
    legit_count = int(class_counts.get(0, 0))
    fraud_count = int(class_counts.get(1, 0))
    fraud_pct = (fraud_count / n_rows) * 100.0 if n_rows else 0.0
    imbalance_ratio = (legit_count / fraud_count) if fraud_count > 0 else float("inf")

    # 5. Amount descriptive statistics
    amount_stats = df["Amount"].describe()
    amount_by_class = df.groupby("Class")["Amount"].describe()

    # 6. Visualizations
    sns.set_theme(style="whitegrid")
    plot_files = _generate_plots(df, class_counts, results_path)

    # 7. Markdown report
    _write_report(
        report_file=report_file,
        data_path=Path(data_path),
        n_rows=n_rows,
        n_cols=n_cols,
        columns=columns,
        dtypes_summary=dtypes_summary,
        total_missing=total_missing,
        duplicate_count=duplicate_count,
        duplicate_pct=duplicate_pct,
        legit_count=legit_count,
        fraud_count=fraud_count,
        fraud_pct=fraud_pct,
        imbalance_ratio=imbalance_ratio,
        amount_stats=amount_stats,
        amount_by_class=amount_by_class,
        plot_files=plot_files,
    )

    return {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "total_missing": total_missing,
        "duplicate_count": duplicate_count,
        "duplicate_pct": duplicate_pct,
        "legit_count": legit_count,
        "fraud_count": fraud_count,
        "fraud_pct": fraud_pct,
        "imbalance_ratio": imbalance_ratio,
        "amount_stats": amount_stats.to_dict(),
        "amount_by_class": amount_by_class.to_dict(orient="index"),
        "plot_files": [str(p) for p in plot_files],
        "report_path": str(report_file),
    }


def _generate_plots(
    df: pd.DataFrame, class_counts: pd.Series, results_path: Path
) -> list[Path]:
    """Generate and save the four required EDA plots."""
    saved: list[Path] = []

    # Plot 1: Class distribution (log scale annotated with exact counts)
    p1 = results_path / "class_distribution.png"
    fig, ax = plt.subplots(figsize=(7, 5))
    labels = ["Legitimate (0)", "Fraud (1)"]
    values = [int(class_counts.get(0, 0)), int(class_counts.get(1, 0))]
    bars = ax.bar(labels, values, color=["#2b6cb0", "#c53030"], width=0.55)
    ax.set_yscale("log")
    ax.set_title("Class Distribution (Log Scale)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Number of Transactions (log scale)")
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val * 1.15,
            f"{val:,}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # Plot 2: Transaction amount distribution (overall + zoomed <= 500)
    p2 = results_path / "amount_distribution.png"
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.histplot(df["Amount"], bins=60, ax=axes[0], color="#2b6cb0", edgecolor="none")
    axes[0].set_title("Transaction Amount Distribution (All)")
    axes[0].set_xlabel("Amount")
    axes[0].set_ylabel("Count")
    axes[0].set_yscale("log")

    subset = df.loc[df["Amount"] <= 500, "Amount"]
    sns.histplot(subset, bins=50, ax=axes[1], color="#319795", edgecolor="none")
    axes[1].set_title("Transaction Amount Distribution (<= 500)")
    axes[1].set_xlabel("Amount")
    axes[1].set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # Plot 3: Transaction amount comparison by class (boxplot on log1p scale)
    p3 = results_path / "amount_by_class.png"
    fig, ax = plt.subplots(figsize=(8, 5))
    plot_df = df[["Amount", "Class"]].copy()
    plot_df["ClassLabel"] = plot_df["Class"].map({0: "Legitimate (0)", 1: "Fraud (1)"})
    sns.boxplot(
        data=plot_df,
        x="ClassLabel",
        y="Amount",
        hue="ClassLabel",
        palette=["#2b6cb0", "#c53030"],
        legend=False,
        ax=ax,
    )
    ax.set_yscale("symlog", linthresh=1.0)
    ax.set_title("Transaction Amount by Class (SymLog Scale)", fontsize=13, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Amount (symlog scale)")
    fig.tight_layout()
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    # Plot 4: Correlation heatmap
    p4 = results_path / "correlation_heatmap.png"
    corr = df.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(14, 11))
    sns.heatmap(
        corr,
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.1,
        cbar_kws={"shrink": 0.75},
        ax=ax,
    )
    ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4)

    return saved


def _write_report(
    report_file: Path,
    data_path: Path,
    n_rows: int,
    n_cols: int,
    columns: list[str],
    dtypes_summary: dict,
    total_missing: int,
    duplicate_count: int,
    duplicate_pct: float,
    legit_count: int,
    fraud_count: int,
    fraud_pct: float,
    imbalance_ratio: float,
    amount_stats: pd.Series,
    amount_by_class: pd.DataFrame,
    plot_files: list[Path],
) -> None:
    dtype_lines = ", ".join(f"`{k}`: {v}" for k, v in dtypes_summary.items())
    col_list = ", ".join(f"`{c}`" for c in columns)

    lines = [
        "# Exploratory Data Analysis (EDA) Report",
        "",
        f"**Dataset:** `{data_path.as_posix()}` (read-only, unmodified)",
        "",
        "## 1. Dataset Overview",
        f"- **Rows:** {n_rows:,}",
        f"- **Columns:** {n_cols}",
        f"- **Data types:** {dtype_lines}",
        f"- **Column names:** {col_list}",
        "",
        "## 2. Data Quality",
        f"- **Missing values:** {total_missing:,}",
        f"- **Duplicate rows:** {duplicate_count:,} ({duplicate_pct:.2f}%) — *retained, not automatically deleted*",
        "",
        "## 3. Class Imbalance",
        f"- **Legitimate (`Class = 0`):** {legit_count:,} ({100.0 - fraud_pct:.4f}%)",
        f"- **Fraudulent (`Class = 1`):** {fraud_count:,} ({fraud_pct:.4f}%)",
        f"- **Imbalance ratio (Legitimate : Fraud):** {imbalance_ratio:.2f} : 1",
        "",
        "## 4. Transaction Amount Statistics (Overall)",
        "| Statistic | Amount |",
        "| --- | ---: |",
        f"| Count | {amount_stats['count']:,.0f} |",
        f"| Mean | {amount_stats['mean']:.2f} |",
        f"| Std | {amount_stats['std']:.2f} |",
        f"| Min | {amount_stats['min']:.2f} |",
        f"| 25% | {amount_stats['25%']:.2f} |",
        f"| 50% (Median) | {amount_stats['50%']:.2f} |",
        f"| 75% | {amount_stats['75%']:.2f} |",
        f"| Max | {amount_stats['max']:.2f} |",
        "",
        "## 5. Transaction Amount by Class",
        "| Class | Count | Mean | Std | Min | Median | Max |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for cls_val, label in [(0, "Legitimate (0)"), (1, "Fraud (1)")]:
        if cls_val in amount_by_class.index:
            row = amount_by_class.loc[cls_val]
            lines.append(
                f"| {label} | {row['count']:,.0f} | {row['mean']:.2f} | {row['std']:.2f} "
                f"| {row['min']:.2f} | {row['50%']:.2f} | {row['max']:.2f} |"
            )

    lines.extend(
        [
            "",
            "## 6. Saved Visualizations",
        ]
    )
    for p in plot_files:
        lines.append(f"- `{p.as_posix()}`")

    lines.extend(
        [
            "",
            "## 7. Notes",
            "- No SMOTE or resampling was applied.",
            "- No machine learning models were trained.",
            "- The original CSV file was not modified.",
            "",
        ]
    )

    report_file.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    try:
        summary = run_eda()
        print("EDA completed successfully.")
        print(f"Shape: {summary['n_rows']:,} rows x {summary['n_cols']} columns")
        print(f"Missing values: {summary['total_missing']:,}")
        print(f"Duplicate rows: {summary['duplicate_count']:,} ({summary['duplicate_pct']:.2f}%)")
        print(f"Legitimate (0): {summary['legit_count']:,}")
        print(f"Fraud (1): {summary['fraud_count']:,} ({summary['fraud_pct']:.4f}%)")
        print(f"Imbalance ratio: {summary['imbalance_ratio']:.2f} : 1")
        print(f"Report saved to: {summary['report_path']}")
        print("Plots saved:")
        for pf in summary["plot_files"]:
            print(f"  - {pf}")
    except Exception as exc:
        print(f"ERROR during EDA: {exc}", file=sys.stderr)
        sys.exit(1)
