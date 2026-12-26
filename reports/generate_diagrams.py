"""Generate 5 clean architecture and workflow diagrams for the final project report."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT_DIR = Path("reports") / "diagrams"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _draw_box(ax, x, y, w, h, text, facecolor="#1e3a5f", edgecolor="#60a5fa", fontsize=9.5, textcolor="white"):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=1.8,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=textcolor, fontsize=fontsize, fontweight="bold")


def _draw_arrow(ax, x1, y1, x2, y2, color="#334155"):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="->", color=color, lw=2.0),
    )


def make_flow_diagram(filename: str, title: str, steps: list[str], colors: list[str] | None = None):
    fig, ax = plt.subplots(figsize=(12, 3.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("#f8fafc")
    ax.set_title(title, fontsize=14, fontweight="bold", color="#0f172a", pad=12)

    n = len(steps)
    margin = 0.03
    gap = 0.035
    w = (1 - 2 * margin - (n - 1) * gap) / n
    h = 0.50
    y = 0.25

    for i, label in enumerate(steps):
        x = margin + i * (w + gap)
        fc = colors[i] if colors else "#1e3a5f"
        _draw_box(ax, x, y, w, h, label, facecolor=fc, edgecolor="#0f172a", fontsize=9.0)
        if i < n - 1:
            _draw_arrow(ax, x + w, y + h / 2, x + w + gap, y + h / 2)

    fig.tight_layout()
    fig.savefig(OUT_DIR / filename, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


def make_kernel_ensemble_diagram():
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("#f8fafc")
    ax.set_title("Soft Voting Kernel-Ensemble Architecture", fontsize=14, fontweight="bold", color="#0f172a", pad=10)

    _draw_box(ax, 0.03, 0.37, 0.16, 0.26, "Scaled Features\n(Time, V1–V28,\nAmount)", facecolor="#0f172a", edgecolor="#38bdf8", fontsize=9.5)

    # 3 base kernel models
    _draw_box(ax, 0.27, 0.68, 0.24, 0.20, "LinearSVC\n(Full 199,364 Train)\n+ 5-Fold Sigmoid Cal.", facecolor="#1e40af", edgecolor="#0f172a", fontsize=8.8)
    _draw_box(ax, 0.27, 0.40, 0.24, 0.20, "RBF-SVM (SVC)\n(30,000 Subset,\nAll 344 Fraud)", facecolor="#0f766e", edgecolor="#0f172a", fontsize=8.8)
    _draw_box(ax, 0.27, 0.12, 0.24, 0.20, "Polynomial SVM\n(degree=2, 30,000\nSubset, All Fraud)", facecolor="#7c2d12", edgecolor="#0f172a", fontsize=8.8)

    # Equal weights
    _draw_box(ax, 0.59, 0.37, 0.18, 0.26, "Soft Voting\nCombiner\n\nWeights:\n1/3, 1/3, 1/3", facecolor="#334155", edgecolor="#0f172a", fontsize=9.2)
    _draw_box(ax, 0.82, 0.37, 0.15, 0.26, "Cost-Sensitive\nThreshold (t*)\n\nFraud / Legit", facecolor="#991b1b", edgecolor="#0f172a", fontsize=9.2)

    for y_mid in [0.78, 0.50, 0.22]:
        _draw_arrow(ax, 0.19, 0.50, 0.27, y_mid)
        _draw_arrow(ax, 0.51, y_mid, 0.59, 0.50)
    _draw_arrow(ax, 0.77, 0.50, 0.82, 0.50)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "kernel_ensemble_architecture.png", dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    make_flow_diagram(
        "system_architecture.png",
        "Overall System Architecture",
        [
            "Raw Dataset\ncreditcard.csv\n(284,807 × 31)",
            "EDA & Quality\nChecks\n(0 Missing,\n577.88:1)",
            "Stratified Split\n70% / 15% / 15%\n+ Train-Only\nStandardScaler",
            "Baselines &\nKernel SVMs\n(LR, RF, Linear,\nRBF, Poly)",
            "Soft & Hard\nKernel\nEnsembles",
            "Cost-Sensitive\nThreshold\nOptimization\n+ Test Eval",
            "Streamlit\nFraud Detection\nDashboard",
        ],
        ["#0f172a", "#1e3a5f", "#1e40af", "#0f766e", "#6d28d9", "#b91c1c", "#0369a1"],
    )

    make_flow_diagram(
        "preprocessing_workflow.png",
        "Leakage-Free Data Preprocessing Workflow",
        [
            "Load Raw CSV\n(Read-Only,\nRetain Dupes)",
            "Separate X & y\n(Target: Class)",
            "Stratified Split\n70% Train (199,364)\n15% Val (42,721)\n15% Test (42,722)",
            "Fit StandardScaler\nONLY on Train\n(Time & Amount)",
            "Transform\nTrain, Val & Test\n(V1–V28 Untouched)",
            "Save Splits &\nscaler.joblib",
        ],
        ["#0f172a", "#1e3a5f", "#1d4ed8", "#047857", "#0f766e", "#334155"],
    )

    make_kernel_ensemble_diagram()

    make_flow_diagram(
        "cost_optimization_workflow.png",
        "Cost-Sensitive Threshold Optimization Workflow",
        [
            "Validation\nSoft-Voting\nProbabilities",
            "Define Assumed\nCosts (C_FN, C_FP)\nA: 5/1 | B: 10/1\nC: 20/1",
            "Sweep Thresholds\nt = 0.01 to 0.99\n(step = 0.01)",
            "Minimize\nTotal Cost =\nC_FN·FN + C_FP·FP",
            "Lock Optimal t*\nA: 0.28 | B: 0.28\nC: 0.10",
            "Evaluate Once\non Untouched\nTest Set",
        ],
        ["#0f172a", "#1e40af", "#7c3aed", "#b45309", "#b91c1c", "#065f46"],
    )

    make_flow_diagram(
        "application_workflow.png",
        "Streamlit Fraud Detection Application Workflow",
        [
            "User Uploads\nTransaction CSV",
            "Validate Columns\n(Time, V1–V28,\nAmount) & NaNs",
            "Apply Saved\nStandardScaler\n(Time & Amount)",
            "Load Calibrated\nSoft Voting\nKernel Ensemble",
            "Apply Selected\nThreshold\n(0.28 / 0.10 / 0.50)",
            "Display Results\n& Download\nPredictions CSV",
        ],
        ["#0f172a", "#1e3a5f", "#0f766e", "#1d4ed8", "#b91c1c", "#0369a1"],
    )

    print("Generated 5 diagrams in", OUT_DIR)
