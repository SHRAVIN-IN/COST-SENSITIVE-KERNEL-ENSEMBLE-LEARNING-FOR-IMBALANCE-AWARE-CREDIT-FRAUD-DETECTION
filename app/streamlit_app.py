"""Modern, user-friendly Streamlit dashboard for Credit Card Fraud Detection.

Final Deployed Architecture:
    Random Forest + Extra Trees + XGBoost -> Unstandardized Logistic Regression
    (Tree-Only Stacking)

Launch via double-click:
    START_CREDIT_FRAUD_APP.bat
Or from Windows PowerShell:
    .venv\\Scripts\\streamlit.exe run app\\streamlit_app.py
"""

from pathlib import Path
import sys
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.model_inference import (
    EXPERIMENTAL_THRESHOLDS,
    load_final_pipeline,
    predict_with_final_model,
)

RESULTS_DIR = PROJECT_ROOT / "results"
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "creditcard.csv"
TASK023_SUMMARY_PATH = RESULTS_DIR / "fresh_fold_confirmation" / "summary_metrics.csv"
GLOBAL_COST_PATH = RESULTS_DIR / "final_model_training" / "global_thresholds_comparison.csv"

PAGES = [
    "Home",
    "How to Use",
    "Fraud Prediction",
    "Cost Optimization",
    "Model Performance",
    "About the Project",
    "Project Team",
]

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Soothing dark navy, muted blue, teal & soft violet theme
st.markdown(
    """
    <style>
        .stApp {
            background-color: #0b1220;
            color: #e6edf7;
            font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
        }
        [data-testid="stSidebar"] {
            background-color: #101a2d;
            border-right: 1px solid #1e2f4d;
        }
        h1, h2, h3 {
            color: #f1f5f9 !important;
            letter-spacing: -0.01em;
        }
        .hero-box {
            background: linear-gradient(135deg, #121f38 0%, #162442 60%, #1b2447 100%);
            border: 1px solid #263a5f;
            border-radius: 16px;
            padding: 2.2rem 2.4rem;
            margin-bottom: 1.5rem;
        }
        .hero-title {
            font-size: 2.05rem;
            font-weight: 700;
            color: #f8fafc;
            line-height: 1.25;
            margin-bottom: 0.75rem;
        }
        .hero-sub {
            font-size: 1.08rem;
            color: #cbd5e1;
            max-width: 780px;
            line-height: 1.6;
        }
        .ui-card {
            background-color: #132038;
            border: 1px solid #24385c;
            border-radius: 14px;
            padding: 1.35rem 1.5rem;
            height: 100%;
            transition: border-color 0.2s ease, transform 0.2s ease;
        }
        .ui-card:hover {
            border-color: #38bdf8;
            transform: translateY(-2px);
        }
        .card-title {
            font-size: 1.12rem;
            font-weight: 600;
            color: #e2e8f0;
            margin-bottom: 0.45rem;
        }
        .card-text {
            font-size: 0.94rem;
            color: #9fb3d4;
            line-height: 1.55;
        }
        .status-pill {
            display: inline-block;
            background-color: #152b47;
            border: 1px solid #2b4c74;
            color: #7dd3fc;
            padding: 0.35rem 0.85rem;
            border-radius: 999px;
            font-size: 0.85rem;
            font-weight: 500;
            margin-right: 0.6rem;
            margin-top: 0.4rem;
        }
        .note-box {
            background-color: #132038;
            border-left: 4px solid #2dd4bf;
            border-radius: 8px;
            padding: 0.95rem 1.25rem;
            margin: 1rem 0;
            color: #cbd5e1;
            font-size: 0.94rem;
            line-height: 1.55;
        }
        .step-box {
            background-color: #132038;
            border: 1px solid #24385c;
            border-left: 4px solid #60a5fa;
            border-radius: 10px;
            padding: 1.0rem 1.3rem;
            margin-bottom: 0.85rem;
        }
        .team-card {
            background-color: #132038;
            border: 1px solid #263a5f;
            border-top: 3px solid #8b5cf6;
            border-radius: 14px;
            padding: 1.4rem 1.5rem;
            margin-bottom: 0.8rem;
        }
        .guide-card {
            background-color: #132038;
            border: 1px solid #263a5f;
            border-top: 3px solid #2dd4bf;
            border-radius: 14px;
            padding: 1.2rem 1.4rem;
        }
        .footer-box {
            margin-top: 2.5rem;
            padding: 1.4rem 1.6rem;
            background-color: #101a2d;
            border: 1px solid #1e2f4d;
            border-radius: 14px;
            text-align: center;
            color: #9fb3d4;
            font-size: 0.92rem;
            line-height: 1.6;
        }
        div[data-testid="stMetric"] {
            background-color: #132038;
            border: 1px solid #24385c;
            border-radius: 12px;
            padding: 12px 16px;
        }
        div[data-testid="stMetric"] label {
            color: #9fb3d4 !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_pipeline() -> dict:
    return load_final_pipeline()


@st.cache_data
def load_csv_if_exists(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


@st.cache_data
def get_sample_csv_bytes() -> bytes | None:
    if RAW_DATA_PATH.exists():
        sample = pd.read_csv(RAW_DATA_PATH, nrows=25)
        if "Class" in sample.columns:
            sample = sample.drop(columns=["Class"])
        return sample.to_csv(index=False).encode("utf-8")
    return None


def go_to_page(page_name: str):
    st.session_state["nav_page"] = page_name


def render_footer():
    st.markdown(
        """
        <div class="footer-box">
            <div style="font-size:1.1rem; font-weight:600; color:#f1f5f9; margin-bottom:0.35rem;">Get in Touch</div>
            <div>Email: <a href="mailto:janashravin140307@gmail.com" style="color:#7dd3fc;">janashravin140307@gmail.com</a></div>
            <div style="margin-top:0.5rem;">Thank you for exploring our Credit Card Fraud Detection project.</div>
            <div>Developed as an academic project by the AIML and AIDS students.</div>
            <div style="margin-top:0.45rem; font-size:0.84rem; color:#7c92b8;">
                Cost-Sensitive Kernel-Ensemble Learning for Imbalance-Aware Credit Card Fraud Detection
                &nbsp;|&nbsp; JANA SHRAVIN S &bull; PRAVIN SM &bull; MEERA HUSSAIN A
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_home():
    st.markdown(
        """
        <div class="hero-box">
            <div class="hero-title">Welcome to Cost-Sensitive Kernel-Ensemble Learning for Imbalance-Aware Credit Card Fraud Detection</div>
            <div class="hero-sub">
                An intelligent machine learning application designed to identify potentially fraudulent
                credit card transactions using ensemble learning techniques.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
            <div class="ui-card">
                <div class="card-title">🔍 Fraud Detection</div>
                <div class="card-text">
                    Upload a CSV of credit card transactions and receive clear Potential Fraud or
                    Legitimate predictions with probability scores.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="ui-card">
                <div class="card-title">⚖️ Cost Optimization</div>
                <div class="card-text">
                    Explore how adjusting the detection threshold balances missed fraud cases
                    against false alarms under experimental cost assumptions.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="ui-card">
                <div class="card-title">📊 Model Performance</div>
                <div class="card-text">
                    Review verified nested cross-validation comparisons between Random Forest,
                    Tree-Only Stacking, and experimental hybrid models.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:1.1rem;'></div>", unsafe_allow_html=True)
    if st.button("🚀 Start Fraud Detection", type="primary", on_click=go_to_page, args=("Fraud Prediction",)):
        st.rerun()

    st.markdown("<div style='height:0.9rem;'></div>", unsafe_allow_html=True)
    st.markdown(
        """
        <div>
            <span class="status-pill">✓ Machine Learning Based</span>
            <span class="status-pill">✓ CSV Upload Supported</span>
            <span class="status-pill">✓ Real-Time Prediction After Upload</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_footer()


def show_how_to_use():
    st.title("How to Use")
    st.markdown("Follow these five simple steps to check transactions for potential fraud.")

    sample_bytes = get_sample_csv_bytes()

    steps = [
        (
            "Step 1: Prepare Your CSV",
            "Create or export a CSV file containing the required transaction columns "
            "(<code>Time</code>, <code>V1</code> through <code>V28</code>, and <code>Amount</code>). "
            "<strong>Time</strong> and <strong>Amount</strong> must be in their original, unscaled form.",
        ),
        (
            "Step 2: Upload Your File",
            "Open the <strong>Fraud Prediction</strong> page from the left sidebar, upload your CSV file "
            "from your computer, and let the application validate the columns.",
        ),
        (
            "Step 3: Choose Detection Threshold",
            "Select one of the experimental thresholds: <strong>0.02</strong>, <strong>0.07</strong>, "
            "<strong>0.32</strong>, or <strong>0.50</strong>. Lower thresholds generally flag more transactions "
            "as potentially fraudulent, while higher thresholds are more selective.",
        ),
        (
            "Step 4: View Predictions",
            "Review the summary counts and the results table. Each transaction is clearly labeled as "
            "<strong>Potential Fraud</strong> or <strong>Legitimate</strong> along with its estimated fraud probability.",
        ),
        (
            "Step 5: Download Results",
            "Click <strong>Download Predictions CSV</strong> to save the scored transaction table to your computer.",
        ),
    ]

    for title, body in steps:
        st.markdown(
            f'<div class="step-box"><div class="card-title">{title}</div>'
            f'<div class="card-text">{body}</div></div>',
            unsafe_allow_html=True,
        )

    if sample_bytes is not None:
        st.download_button(
            label="📥 Download Sample CSV (25 Raw Transactions)",
            data=sample_bytes,
            file_name="sample_transactions.csv",
            mime="text/csv",
        )

    st.markdown(
        '<div class="note-box">'
        "This application provides machine learning predictions for educational and demonstration purposes. "
        "It should not be treated as a replacement for professional banking fraud investigation."
        "</div>",
        unsafe_allow_html=True,
    )
    render_footer()


def show_prediction():
    st.title("Fraud Prediction")
    st.markdown(
        "Upload a transaction CSV file to screen for potentially fraudulent activity using the "
        "saved **Tree-Only Stacking** model (`Random Forest + Extra Trees + XGBoost → Logistic Regression`)."
    )

    col_up, col_dl = st.columns([3, 1.3])
    with col_up:
        uploaded = st.file_uploader("Upload Transaction CSV (raw Time & Amount)", type=["csv"])
    with col_dl:
        st.markdown("<div style='height:1.65rem;'></div>", unsafe_allow_html=True)
        sample_bytes = get_sample_csv_bytes()
        if sample_bytes is not None:
            st.download_button(
                label="📥 Download Sample CSV",
                data=sample_bytes,
                file_name="sample_transactions.csv",
                mime="text/csv",
                use_container_width=True,
            )

    threshold_label = st.selectbox(
        "Choose Detection Threshold (Experimental Configurations)",
        list(EXPERIMENTAL_THRESHOLDS.keys()),
    )
    threshold = float(EXPERIMENTAL_THRESHOLDS[threshold_label])
    st.caption(
        f"Lower thresholds flag more transactions as Potential Fraud; higher thresholds are more selective. "
        f"Current threshold: **{threshold:.2f}**."
    )

    if uploaded is None:
        st.markdown(
            '<div class="note-box">'
            "Waiting for a CSV file. Use the <strong>Download Sample CSV</strong> button above if you want "
            "a ready-to-test file with the correct raw column format."
            "</div>",
            unsafe_allow_html=True,
        )
        return

    if st.button("🔎 Predict Transactions", type="primary"):
        try:
            with st.spinner("Validating file and running predictions..."):
                df_in = pd.read_csv(uploaded)
                pipeline = get_pipeline()
                raw_out = predict_with_final_model(
                    df_in,
                    pipeline=pipeline,
                    threshold=threshold,
                    already_scaled=False,
                )

            display_df = raw_out.copy()
            display_df["Result"] = display_df["prediction_binary"].map(
                {1: "Potential Fraud", 0: "Legitimate"}
            )
            display_df["Fraud Probability"] = display_df["fraud_probability"]

            total = len(display_df)
            n_fraud = int((display_df["prediction_binary"] == 1).sum())
            n_legit = total - n_fraud

            c1, c2, c3 = st.columns(3)
            c1.metric("Transactions Analysed", f"{total:,}")
            c2.metric("Potential Fraud", f"{n_fraud:,}")
            c3.metric("Legitimate", f"{n_legit:,}")

            st.markdown(
                f'<div class="note-box">'
                f"Transactions with a fraud probability of <strong>{threshold:.2f} or higher</strong> "
                f"are labeled <strong>Potential Fraud</strong>; all others are labeled <strong>Legitimate</strong>."
                f"</div>",
                unsafe_allow_html=True,
            )

            front_cols = ["Result", "Fraud Probability", "Time", "Amount"]
            other_cols = [c for c in display_df.columns if c not in front_cols + ["prediction", "fraud_probability", "prediction_binary", "threshold_used"]]
            st.subheader("Prediction Results (Preview)")
            st.dataframe(display_df[front_cols + other_cols].head(100), use_container_width=True)

            csv_bytes = display_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Download Predictions CSV",
                data=csv_bytes,
                file_name="fraud_prediction_results.csv",
                mime="text/csv",
            )
        except Exception as exc:
            st.error(f"We could not process this file: {exc}")

    render_footer()


def show_cost_optimization():
    st.title("Cost Optimization")
    st.markdown(
        '<div class="note-box">'
        "<strong>Experimental Assumption Disclaimer:</strong> The cost ratios below (FN vs. FP) are "
        "<strong>hypothetical experimental assumptions</strong> used to study threshold trade-offs on "
        "training-only out-of-fold predictions — they are <strong>not</strong> verified banking losses."
        "</div>",
        unsafe_allow_html=True,
    )

    df_cost = load_csv_if_exists(GLOBAL_COST_PATH)
    if df_cost is None:
        st.warning("Cost optimization results file not found.")
        return

    cards = [
        ("Scenario A — Balanced", "FN Cost = 5 | FP Cost = 1", "0.07", "323", "15.00%"),
        ("Scenario B — Higher Fraud Penalty", "FN Cost = 10 | FP Cost = 1", "0.02", "597", "18.78%"),
        ("Scenario C — Strict Fraud Focus", "FN Cost = 20 | FP Cost = 1", "0.02", "1,137", "21.31%"),
    ]
    cols = st.columns(3)
    for col, (title, ratio, thr, cost, red) in zip(cols, cards):
        with col:
            st.markdown(
                f"""
                <div class="ui-card">
                    <div class="card-title">{title}</div>
                    <div class="card-text">
                        <strong>Assumption:</strong> {ratio}<br/>
                        <strong>Selected Threshold:</strong> {thr}<br/>
                        <strong>Assumed OOF Cost:</strong> {cost}<br/>
                        <strong>Reduction vs. 0.50:</strong> {red}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:1.1rem;'></div>", unsafe_allow_html=True)
    st.subheader("Detailed Threshold Comparison (Training-Only OOF)")
    st.dataframe(df_cost, use_container_width=True)
    st.caption(
        "Total Cost = (False Negatives × FN Cost) + (False Positives × FP Cost). "
        "Threshold 0.32 maximizes F1-score (0.8633) on the training-only OOF predictions."
    )
    render_footer()


def show_model_performance():
    st.title("Model Performance")
    st.markdown(
        '<div class="note-box">'
        "<strong>Nested Cross-Validation Disclaimer:</strong> These metrics are "
        "<strong>5-outer × 4-inner nested cross-validation out-of-fold (OOF)</strong> results "
        "on <code>data/processed/train.csv</code> (<code>random_state=2027</code>, <code>t=0.50</code>). "
        "They are <strong>not</strong> independent test-set results."
        "</div>",
        unsafe_allow_html=True,
    )

    df_t23 = load_csv_if_exists(TASK023_SUMMARY_PATH)
    if df_t23 is None:
        st.warning("TASK 023 summary metrics not found.")
        return

    st.subheader("Architecture Comparison Table (TASK 023)")
    st.dataframe(df_t23, use_container_width=True)

    st.subheader("Key Metric Snapshot (Simple Side-by-Side)")
    chart_df = df_t23.set_index("model")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**PR-AUC (Higher is better)**")
        st.bar_chart(chart_df[["pr_auc"]], color="#38bdf8")
    with c2:
        st.markdown("**ROC-AUC (Higher is better)**")
        st.bar_chart(chart_df[["roc_auc"]], color="#8b5cf6")

    st.markdown(
        """
        <div class="ui-card" style="margin-top:0.8rem;">
            <div class="card-title">Why Tree-Only Stacking Was Selected</div>
            <div class="card-text">
                On fresh-fold 5×4 nested cross-validation, <strong>Tree-Only Stacking</strong>
                (<code>Random Forest + Extra Trees + XGBoost → Unstandardized Logistic Regression</code>)
                outperformed both the standalone Random Forest baseline and the experimental hybrid model
                on <strong>PR-AUC (0.8567)</strong>, <strong>ROC-AUC (0.9665)</strong>, and
                <strong>Brier Score (0.000429)</strong>, while remaining simpler and easier to maintain.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_footer()


def show_about():
    st.title("About the Project")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="ui-card">
                <div class="card-title">Purpose</div>
                <div class="card-text">
                    Credit card fraud is difficult to detect because fraudulent transactions are
                    extremely rare compared with legitimate transactions. This project uses
                    machine learning to identify suspicious transactions.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="ui-card">
                <div class="card-title">Dataset</div>
                <div class="card-text">
                    <strong>European Credit Card Fraud Detection dataset</strong><br/>
                    284,807 transactions (284,315 legitimate, 492 fraudulent — 0.1727% fraud rate)
                    with <code>Time</code>, <code>V1</code>–<code>V28</code> (PCA features), and <code>Amount</code>.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.9rem;'></div>", unsafe_allow_html=True)
    st.markdown(
        """
        <div class="ui-card">
            <div class="card-title">How It Works</div>
            <div class="card-text">
                1. User uploads transaction data (CSV with raw <code>Time</code> and <code>Amount</code>).<br/>
                2. The application validates and prepares the input features using the saved scaler.<br/>
                3. Three trained tree-based models (<strong>Random Forest</strong>, <strong>Extra Trees</strong>, and <strong>XGBoost</strong>) analyse each transaction.<br/>
                4. A <strong>Logistic Regression</strong> meta-learner combines their probabilities.<br/>
                5. The application applies the selected threshold and displays the final prediction.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:0.9rem;'></div>", unsafe_allow_html=True)
    st.markdown(
        """
        <div class="ui-card">
            <div class="card-title">Final Deployed Model &amp; Research Experiments</div>
            <div class="card-text">
                <strong>Final Deployed Model:</strong> <code>Random Forest + Extra Trees + XGBoost → Logistic Regression</code>
                (<strong>Tree-Only Stacking</strong>).<br/><br/>
                <strong>Research Experiments:</strong> Kernel-based SVM models (Linear, RBF, Polynomial) and
                Hybrid Kernel+Tree stacking models were also investigated and rigorously evaluated.
                Based on the nested cross-validation experiments, <strong>Tree-Only Stacking</strong> was
                selected as the final deployed architecture.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_footer()


def show_team():
    st.title("Meet the Team")
    st.markdown("Designed and developed as an academic machine learning project.")

    members = [
        ("JANA SHRAVIN S", "212224243003", "Artificial Intelligence and Machine Learning (AIML)", "3rd Year"),
        ("PRAVIN SM", "212224243004", "Artificial Intelligence and Machine Learning (AIML)", "3rd Year"),
        ("MEERA HUSSAIN A", "212224230155", "Artificial Intelligence and Data Science (AIDS)", "3rd Year"),
    ]
    cols = st.columns(3)
    for col, (name, reg, dept, year) in zip(cols, members):
        with col:
            st.markdown(
                f"""
                <div class="team-card">
                    <div class="card-title" style="font-size:1.18rem;">{name}</div>
                    <div class="card-text">
                        <strong>Register Number:</strong> {reg}<br/>
                        <strong>Department:</strong> {dept}<br/>
                        <strong>Year:</strong> {year}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:1.1rem;'></div>", unsafe_allow_html=True)
    st.subheader("Project Guides")
    g1, g2 = st.columns(2)
    with g1:
        st.markdown(
            """
            <div class="guide-card">
                <div class="card-title">Dr. Sripriya Ranganathan</div>
                <div class="card-text">Associate Professor</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with g2:
        st.markdown(
            """
            <div class="guide-card">
                <div class="card-title">Dr. P. Shankar</div>
                <div class="card-text">Associate Professor</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_footer()


def main():
    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = "Home"

    st.sidebar.markdown("## 🛡️ Fraud Detection")
    st.sidebar.caption("Tree-Only Stacking Application")
    st.sidebar.markdown("---")

    selected = st.sidebar.radio("Navigation", PAGES, key="nav_page")

    st.sidebar.markdown("---")
    st.sidebar.caption("Model: RF + ET + XGB → LR")
    st.sidebar.caption("Educational & Demo Use Only")

    if selected == "Home":
        show_home()
    elif selected == "How to Use":
        show_how_to_use()
    elif selected == "Fraud Prediction":
        show_prediction()
    elif selected == "Cost Optimization":
        show_cost_optimization()
    elif selected == "Model Performance":
        show_model_performance()
    elif selected == "About the Project":
        show_about()
    else:
        show_team()


if __name__ == "__main__":
    main()
