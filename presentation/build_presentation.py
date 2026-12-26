"""Generate the final 20-slide dark-navy PowerPoint presentation."""

from pathlib import Path
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "presentation" / "credit_card_fraud_detection_final.pptx"
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

NAVY = RGBColor(0x0B, 0x12, 0x20)
CARD = RGBColor(0x14, 0x21, 0x3A)
ACCENT = RGBColor(0x3B, 0x82, 0xF6)
WHITE = RGBColor(0xF1, 0xF5, 0xF9)
MUTED = RGBColor(0x9C, 0xB2, 0xD6)
GREEN = RGBColor(0x22, 0xC5, 0x5E)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]


def set_bg(slide):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = NAVY


def add_header(slide, title: str, subtitle: str = ""):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.10))
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.65), Inches(0.32), Inches(12.0), Inches(0.75))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(30)
    p.font.bold = True
    p.font.color.rgb = WHITE

    if subtitle:
        p2 = tf.add_paragraph()
        p2.text = subtitle
        p2.font.size = Pt(14)
        p2.font.color.rgb = MUTED


def add_bullets(slide, items: list[str], left=0.75, top=1.45, width=11.8, height=5.3, size=20):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, text in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = f"•  {text}"
        p.font.size = Pt(size)
        p.font.color.rgb = WHITE
        p.space_after = Pt(12)


def add_notes(slide, text: str):
    slide.notes_slide.notes_text_frame.text = text


def add_footer(slide, page_num: int):
    tb = slide.shapes.add_textbox(Inches(0.65), Inches(7.02), Inches(12.0), Inches(0.35))
    p = tb.text_frame.paragraphs[0]
    p.text = f"Cost-Sensitive Kernel-Ensemble Learning for Imbalance-Aware Credit Fraud Detection   |   Slide {page_num} / 20"
    p.font.size = Pt(10)
    p.font.color.rgb = MUTED
    p.alignment = PP_ALIGN.RIGHT


def add_image_safe(slide, rel_path: str, left, top, width=None, height=None):
    img = ROOT / rel_path
    if img.exists():
        kwargs = {}
        if width:
            kwargs["width"] = Inches(width)
        if height:
            kwargs["height"] = Inches(height)
        slide.shapes.add_picture(str(img), Inches(left), Inches(top), **kwargs)


def make_table(slide, headers, rows, left=0.75, top=1.65, width=11.8, row_h=0.52, font_sz=14):
    shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(row_h * (len(rows) + 1)))
    tbl = shape.table
    for c, h in enumerate(headers):
        cell = tbl.cell(0, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = ACCENT
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.font.size = Pt(font_sz)
        p.font.bold = True
        p.font.color.rgb = WHITE
        p.alignment = PP_ALIGN.CENTER
    for r_idx, row in enumerate(rows, start=1):
        for c, val in enumerate(row):
            cell = tbl.cell(r_idx, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = CARD if r_idx % 2 == 1 else NAVY
            p = cell.text_frame.paragraphs[0]
            p.text = str(val)
            p.font.size = Pt(font_sz)
            p.font.color.rgb = WHITE
            p.alignment = PP_ALIGN.CENTER if c > 0 else PP_ALIGN.LEFT


# Slide 1: Title
s = prs.slides.add_slide(BLANK)
set_bg(s)
bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(1.8), Inches(1.6), Inches(0.10))
bar.fill.solid()
bar.fill.fore_color.rgb = ACCENT
bar.line.fill.background()
tb = s.shapes.add_textbox(Inches(0.8), Inches(2.1), Inches(11.7), Inches(3.2))
tf = tb.text_frame
tf.word_wrap = True
p = tf.paragraphs[0]
p.text = "COST-SENSITIVE KERNEL-ENSEMBLE LEARNING\nFOR IMBALANCE-AWARE CREDIT FRAUD DETECTION"
p.font.size = Pt(36)
p.font.bold = True
p.font.color.rgb = WHITE
p2 = tf.add_paragraph()
p2.space_before = Pt(24)
p2.text = "Final College Mini-Project Review  |  Machine Learning & Streamlit Deployment"
p2.font.size = Pt(19)
p2.font.color.rgb = MUTED
p3 = tf.add_paragraph()
p3.space_before = Pt(14)
p3.text = "Note: Kernel, Hybrid, and Tree-Only Stacking architectures were systematically evaluated.\nFinal deployed model: Random Forest + Extra Trees + XGBoost → Logistic Regression."
p3.font.size = Pt(14)
p3.font.color.rgb = GREEN
add_notes(s, "Good morning everyone. Today I am presenting our mini-project: Cost-Sensitive Kernel-Ensemble Learning for Imbalance-Aware Credit Fraud Detection. I will walk you through how we studied class imbalance, tested kernel SVMs and hybrid ensembles, and selected our best final model based on strict nested cross-validation.")

# Slide 2: Introduction
s = prs.slides.add_slide(BLANK)
set_bg(s)
add_header(s, "Introduction", "Why automated fraud detection matters")
add_bullets(s, [
    "Digital payment volumes continue to grow rapidly worldwide.",
    "Fraudulent transactions are extremely rare compared to genuine ones.",
    "Standard accuracy is misleading when fraud is below 0.2% of data.",
    "Missing fraud (False Negative) costs much more than a false alarm (False Positive).",
    "Effective systems need leakage-free validation, calibrated probabilities, and cost-aware thresholds.",
])
add_footer(s, 2)
add_notes(s, "In credit card fraud detection, accuracy does not work well because almost every transaction is genuine. Also, missing a real fraud is much more expensive than flagging a genuine transaction for review.")

# Slide 3: Problem Statement
s = prs.slides.add_slide(BLANK)
set_bg(s)
add_header(s, "Problem Statement")
add_bullets(s, [
    "Classify anonymized credit card transactions (Time, V1–V28, Amount) as Genuine (0) or Fraud (1).",
    "Handle severe class imbalance (577.88 : 1) without data leakage.",
    "Produce reliable, well-calibrated fraud probability estimates.",
    "Replace the arbitrary 0.50 cutoff with cost-sensitive decision thresholds.",
    "Deliver a reproducible, testable web application for live CSV scoring.",
])
add_footer(s, 3)
add_notes(s, "Our goal is to accurately detect rare fraud transactions, keep our probabilities properly calibrated, prevent any data leakage, and choose thresholds based on asymmetric error costs.")

# Slide 4: Project Objectives
s = prs.slides.add_slide(BLANK)
set_bg(s)
add_header(s, "Project Objectives")
add_bullets(s, [
    "1. Perform EDA and build a leakage-free stratified preprocessing pipeline.",
    "2. Train baseline classifiers (Logistic Regression, Random Forest).",
    "3. Evaluate three SVM kernel models (Linear, RBF, Polynomial) and Kernel Ensembles.",
    "4. Benchmark tree ensembles and compare Tree-Only vs. Hybrid Stacking using 5×4 nested CV.",
    "5. Optimize thresholds under assumed experimental cost ratios (5/1, 10/1, 20/1).",
    "6. Deploy the selected model in a tested 5-page Streamlit dashboard.",
])
add_footer(s, 4)
add_notes(s, "We followed six clear objectives, moving step by step from EDA and baselines to kernel ensembles, nested cross-validation, cost optimization, and Streamlit deployment.")

# Slide 5: Dataset Description
s = prs.slides.add_slide(BLANK)
set_bg(s)
add_header(s, "Dataset Description", "data/raw/creditcard.csv (read-only, unmodified)")
make_table(s, ["Property", "Value"], [
    ["Total Transactions", "284,807 rows × 31 columns"],
    ["Features", "Time, V1–V28 (PCA anonymized), Amount"],
    ["Target Column", "Class (0 = Legitimate, 1 = Fraud)"],
    ["Missing Values", "0"],
    ["Duplicate Rows", "1,081 (0.38%) — retained, not auto-deleted"],
    ["Transaction Amount", "Mean = 88.35 | Median = 22.00 | Max = 25,691.16"],
], left=0.8, top=1.65, width=11.7, row_h=0.68, font_sz=16)
add_footer(s, 5)
add_notes(s, "The dataset contains 284,807 transactions and 31 columns. V1 through V28 are PCA features. There are zero missing values, and we kept the 1,081 duplicate rows untouched for transparency.")

# Slide 6: Class Imbalance Problem
s = prs.slides.add_slide(BLANK)
set_bg(s)
add_header(s, "Class Imbalance Problem", "577.88 : 1 Legitimate-to-Fraud Ratio")
add_bullets(s, [
    "Legitimate (Class 0): 284,315 (99.8273%)",
    "Fraudulent (Class 1): 492 (0.1727%)",
    "A dummy classifier predicting '0' achieves 99.83% accuracy with 0% fraud recall.",
    "Therefore we rely on PR-AUC, ROC-AUC, F1, Recall, MCC, and Brier Score.",
], left=0.65, top=1.6, width=5.6, height=4.5, size=18)
add_image_safe(s, "results/eda/class_distribution.png", left=6.5, top=1.45, width=6.2)
add_footer(s, 6)
add_notes(s, "Only 492 out of 284,807 transactions are fraudulent. That is why we evaluate models using PR-AUC, ROC-AUC, F1, and MCC instead of accuracy.")

# Slide 7: Data Preprocessing
s = prs.slides.add_slide(BLANK)
set_bg(s)
add_header(s, "Data Preprocessing", "Strict leakage-free pipeline")
add_image_safe(s, "reports/diagrams/preprocessing_workflow.png", left=0.65, top=1.55, width=12.0)
add_bullets(s, [
    "Stratified split (random_state=42): 70% Train (199,364) | 15% Val (42,721) | 15% Test (42,722).",
    "StandardScaler fitted ONLY on training Time and Amount columns (V1–V28 untouched).",
    "Validation and test splits transformed only — never fitted.",
], left=0.8, top=4.95, width=11.7, height=1.8, size=17)
add_footer(s, 7)
add_notes(s, "To prevent data leakage, we split the data first using stratified sampling. StandardScaler was fitted only on the training set's Time and Amount columns.")

# Slide 8: Existing System & Limitations
s = prs.slides.add_slide(BLANK)
set_bg(s)
add_header(s, "Existing System and Limitations")
add_bullets(s, [
    "Single classifiers often struggle to balance precision and recall under extreme skew.",
    "Naive accuracy hides high false-negative rates.",
    "Resampling or scaling before splitting causes subtle data leakage.",
    "Fixed 0.50 thresholds ignore unequal business costs of FN vs. FP.",
    "Uncalibrated SVM probabilities from fraud-enriched subsets suffer severe prior shift.",
])
add_footer(s, 8)
add_notes(s, "Many baseline approaches evaluate accuracy, scale data before splitting, or keep the default 0.50 threshold without thinking about the cost of missed fraud.")

# Slide 9: Proposed Methodology
s = prs.slides.add_slide(BLANK)
set_bg(s)
add_header(s, "Proposed Methodology", "Iterative, evidence-driven model selection")
add_bullets(s, [
    "Stage 1: Baselines — Logistic Regression & Random Forest.",
    "Stage 2: Experimental Kernel SVMs — LinearSVC, RBF-SVM, Polynomial SVM (deg=2).",
    "Stage 3: Experimental Kernel Ensemble & Bayes prior-shift calibration.",
    "Stage 4: 5×4 Nested-CV Tree Benchmark (RF, Extra Trees, XGBoost, BRF, HGB).",
    "Stage 5: Tree-Only vs. Hybrid Stacking comparison + statistical & ablation audits.",
    "Stage 6: Cost-sensitive threshold optimization & Streamlit deployment.",
])
add_footer(s, 9)
add_notes(s, "We followed a disciplined 6-stage methodology. Instead of guessing which model is best, we tested kernel ensembles, hybrid stacking, and tree-only stacking under the exact same leak-free nested cross-validation.")

# Slide 10: Kernel SVM Models
s = prs.slides.add_slide(BLANK)
set_bg(s)
add_header(s, "Experimental Kernel SVM Models", "Original validation set (42,721 rows)")
make_table(s, ["Model", "Train Rows", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"], [
    ["LinearSVC (t=0.0)", "199,364", "0.0780", "0.8784", "0.1433", "0.9705", "0.6569"],
    ["RBF-SVM (t=0.50)", "30,000*", "0.3840", "0.6486", "0.4824", "0.9599", "0.3941"],
    ["Polynomial SVM (deg=2)", "30,000*", "0.6818", "0.6081", "0.6429", "0.9532", "0.5302"],
], left=0.8, top=1.75, width=11.7, row_h=0.68, font_sz=15)
add_bullets(s, [
    "*RBF and Polynomial SVMs used a 30,000-row fraud-preserving subset (all 344 fraud rows) for CPU feasibility.",
    "LinearSVC used 5-fold sigmoid calibration to output probabilities for ensembling.",
], left=0.8, top=4.7, width=11.7, height=1.8, size=17)
add_footer(s, 10)
add_notes(s, "LinearSVC trained on the full training data, while RBF and Polynomial SVMs used a 30,000-row subset keeping all 344 fraud cases so training stayed fast on CPU.")

# Slide 11: Original Kernel Ensemble
s = prs.slides.add_slide(BLANK)
set_bg(s)
add_header(s, "Original Kernel Ensemble (Experimental)", "Linear + RBF + Polynomial SVMs")
add_image_safe(s, "reports/diagrams/kernel_ensemble_architecture.png", left=0.65, top=1.5, width=7.2)
add_bullets(s, [
    "Validation Soft Voting (t=0.50):\nF1 = 0.7153 | ROC-AUC = 0.9653\nPR-AUC = 0.6051 | MCC = 0.7172",
    "Original Locked Test (t=0.50):\nF1 = 0.7424 | ROC-AUC = 0.9762\nPR-AUC = 0.7451 | MCC = 0.7476",
    "Audit found prior-shift inflation in RBF/Poly subsets — fixed via exact Bayes prior-shift correction (Spearman = 1.0000).",
], left=8.05, top=1.6, width=4.8, height=5.0, size=15)
add_footer(s, 11)
add_notes(s, "Our original kernel ensemble achieved strong ROC-AUC (0.9762 on the original locked test set). Auditing it revealed probability prior shift in RBF and Polynomial SVMs, which we fixed using exact Bayes prior-shift correction.")

# Slide 12: Tree Model Benchmarking
s = prs.slides.add_slide(BLANK)
set_bg(s)
add_header(s, "Tree Model Benchmarking (Nested-CV OOF)", "5-fold outer CV on data/processed/train.csv (t=0.50)")
add_image_safe(s, "results/tree_model_benchmark/tree_comparison.png", left=0.75, top=1.45, width=7.2)
add_bullets(s, [
    "Extra Trees: #1 PR-AUC (0.8560), 4.4× faster than RF (51.5s).",
    "Random Forest: #1 F1 (0.8535), MCC (0.8572), Brier (0.000429).",
    "XGBoost: #1 ROC-AUC (0.9798), 17× faster than RF (13.5s).",
    "These 3 complementary models form our stacking base learners.",
], left=8.15, top=1.7, width=4.6, height=4.6, size=16)
add_footer(s, 12)
add_notes(s, "When we benchmarked five tree ensembles on the exact same 5 outer folds, Extra Trees led PR-AUC, Random Forest led F1 and MCC, and XGBoost led ROC-AUC and speed.")

# Slide 13: Hybrid Stacking Experiment
s = prs.slides.add_slide(BLANK)
set_bg(s)
add_header(s, "Hybrid Stacking Experiment", "Kernel + Tree vs. Tree-Only Stacking (OOF, t=0.50)")
make_table(s, ["Architecture", "PR-AUC", "F1", "ROC-AUC", "MCC", "Brier"], [
    ["Tree-Only Stacking (RF+ET+XGB)", "0.8610", "0.8532", "0.9691", "0.8547", "0.000415"],
    ["Hybrid Stacking (3 Kernel + 3 Tree)", "0.8556", "0.8504", "0.9675", "0.8531", "0.000435"],
    ["Kernel Ensemble Equal (Prior-Adj.)", "0.7699", "0.6593", "0.9770", "0.6825", "0.000727"],
], left=0.8, top=1.75, width=11.7, row_h=0.68, font_sz=16)
add_bullets(s, [
    "Ablation study showed RBF-SVM lowered mean fold PR-AUC (-0.0108).",
    "Polynomial SVM showed lower correlation with trees (0.76–0.80), but 5-fold gains were not statistically significant.",
    "Therefore, Tree-Only Stacking was selected for final deployment.",
], left=0.8, top=4.55, width=11.7, height=2.0, size=17)
add_footer(s, 13)
add_notes(s, "Combining kernels and trees strongly improved over the kernel ensemble alone, but it did not beat tree-only stacking. Our ablation study showed RBF-SVM caused the drop in PR-AUC, so we kept tree-only stacking as the final model.")

# Slide 14: Final Tree-Only Stacking Architecture
s = prs.slides.add_slide(BLANK)
set_bg(s)
add_header(s, "Final Deployed Architecture", "Tree-Only Stacking (NOT a Kernel Ensemble)")
add_bullets(s, [
    "Level 0 (Base Learners — trained on full 199,364 rows):",
    "   1. Random Forest (n_estimators=200, class_weight='balanced_subsample')",
    "   2. Extra Trees (n_estimators=200, min_samples_leaf=2)",
    "   3. XGBoost (n_estimators=250, max_depth=5, fold-local scale_pos_weight)",
    "Level 1 (Meta-Learner — trained on 5-fold OOF base probabilities):",
    "   Unstandardized Logistic Regression (C=1.0)",
    "Reload verification passed with max_abs_diff = 0.0 across 50 rows.",
], size=19)
add_footer(s, 14)
add_notes(s, "To be completely transparent: while our approved title refers to kernel-ensemble learning, our final deployed model is Tree-Only Stacking: Random Forest, Extra Trees, and XGBoost feeding into an unstandardized Logistic Regression meta-learner.")

# Slide 15: Nested Cross-Validation Methodology
s = prs.slides.add_slide(BLANK)
set_bg(s)
add_header(s, "Nested Cross-Validation Methodology", "Strict leakage prevention")
add_bullets(s, [
    "5-fold outer StratifiedKFold × 4-fold inner StratifiedKFold (random_state=2027).",
    "Inner folds generate out-of-fold base probabilities for meta-learner training.",
    "Outer validation folds remain completely untouched during fitting, calibration, and thresholding.",
    "Automated audit checks confirmed:",
    "   • zero_inner_overlap_all_folds = true",
    "   • exact_single_inner_oof_per_train_row = true",
    "   • exact_single_outer_oof_per_row = true",
], size=19)
add_footer(s, 15)
add_notes(s, "We used 5 outer folds and 4 inner folds so that no validation sample ever influences training, calibration, or threshold selection.")

# Slide 16: Results & Random Forest Comparison (EXACT TASK 023)
s = prs.slides.add_slide(BLANK)
set_bg(s)
add_header(s, "Results: Random Forest vs. Tree-Only Stacking", "Nested-CV pooled OOF results (seed 2027, t=0.50 — NOT test-set results)")
make_table(s, ["Metric", "Random Forest", "Tree-Only Stacking", "Difference"], [
    ["Precision", "0.9359", "0.9161", "-0.0198"],
    ["Recall", "0.7645", "0.7936", "+0.0291"],
    ["F1-Score", "0.8416", "0.8505", "+0.0089"],
    ["PR-AUC", "0.8533", "0.8567", "+0.0034"],
    ["ROC-AUC", "0.9546", "0.9665", "+0.0119"],
    ["MCC", "0.8457", "0.8524", "+0.0067"],
    ["Brier Score (lower better)", "0.000439", "0.000429", "-0.000010"],
    ["Log Loss (lower better)", "0.005423", "0.002923", "-0.002500"],
], left=0.8, top=1.6, width=11.7, row_h=0.58, font_sz=15)
add_footer(s, 16)
add_notes(s, "On fresh-fold 5x4 nested CV, Tree-Only Stacking beats Random Forest on Recall, F1, PR-AUC, ROC-AUC, MCC, Brier Score, and Log Loss. Remember these are nested-CV pooled out-of-fold results, not independent test results.")

# Slide 17: Cost-Sensitive Threshold Optimization
s = prs.slides.add_slide(BLANK)
set_bg(s)
add_header(s, "Cost-Sensitive Threshold Optimization", "Hypothetical experimental cost assumptions (not real bank losses)")
make_table(s, ["Scenario", "Global t*", "Precision", "Recall", "F1", "Cost", "vs. 0.50"], [
    ["Default (t=0.50)", "0.50", "0.9161", "0.7936", "0.8505", "—", "0.00%"],
    ["Scenario A (FN=5, FP=1)", "0.07", "0.8831", "0.8343", "0.8580", "323", "-15.00%"],
    ["Scenario B (FN=10, FP=1)", "0.02", "0.8357", "0.8430", "0.8394", "597", "-18.78%"],
    ["Scenario C (FN=20, FP=1)", "0.02", "0.8357", "0.8430", "0.8394", "1,137", "-21.31%"],
    ["Max F1", "0.32", "0.9153", "0.8169", "0.8633", "—", "—"],
], left=0.75, top=1.75, width=11.8, row_h=0.65, font_sz=15)
add_bullets(s, [
    "Total Cost = (C_FN × FN) + (C_FP × FP), minimized on training-only OOF predictions.",
    "Recommended balanced demo default: t = 0.07 (Scenario A).",
], left=0.8, top=5.4, width=11.7, height=1.2, size=17)
add_footer(s, 17)
add_notes(s, "Using hypothetical cost ratios of 5:1, 10:1, and 20:1, lowering the threshold cuts assumed total cost by 15% to 21%. We recommend 0.07 as a balanced default threshold for demonstration.")

# Slide 18: Streamlit Application & Workflow
s = prs.slides.add_slide(BLANK)
set_bg(s)
add_header(s, "Streamlit Application & QA", "5-page interactive dashboard (16/16 pytest tests passing)")
add_image_safe(s, "reports/diagrams/application_workflow.png", left=0.65, top=1.55, width=12.0)
add_bullets(s, [
    "Pages: Home Dashboard | Fraud Prediction | Cost Optimization | Model Performance | About Project.",
    "Launch: .venv\\Scripts\\streamlit.exe run app\\streamlit_app.py",
    "Verified raw CSV upload, NaN/inf/non-numeric rejection, double-scaling guard, and CSV export.",
], left=0.8, top=4.95, width=11.7, height=1.8, size=17)
add_footer(s, 18)
add_notes(s, "Our Streamlit app has five clean pages. It loads the saved tree-stacking model, validates uploaded CSV files against missing values and infinities, applies scaling only once, and lets users download predictions.")

# Slide 19: Conclusion & Limitations
s = prs.slides.add_slide(BLANK)
set_bg(s)
add_header(s, "Conclusion and Limitations")
add_bullets(s, [
    "Tree-Only Stacking (RF + ET + XGB → Unstandardized LR) delivered the strongest overall nested-CV OOF performance (PR-AUC 0.8567, ROC-AUC 0.9665, Brier 0.000429).",
    "Cost-sensitive thresholding reduced assumed experimental costs by 15.00%–21.31%.",
    "Limitations:",
    "   • Cost ratios are hypothetical academic assumptions, not verified bank losses.",
    "   • Non-linear SVMs used a 30,000-row subset due to CPU scaling constraints.",
    "   • Final Tree-Only Stacking metrics are nested-CV OOF, not an independent test evaluation.",
    "   • Automated QA passed 16/16 tests; interactive browser screenshots were not auto-captured.",
], size=18)
add_footer(s, 19)
add_notes(s, "In conclusion, our project delivered a reproducible, leakage-free fraud detection pipeline and a tested Streamlit app, while honestly documenting all limitations.")

# Slide 20: Future Scope & References
s = prs.slides.add_slide(BLANK)
set_bg(s)
add_header(s, "Future Scope and References")
add_bullets(s, [
    "Future Scope: Amount-dependent cost matrices | Nyström full-data kernel scaling | SHAP explanations | Independent test evaluation of the locked final model.",
    "Key References:",
    "   • Cortes & Vapnik (1995) — Support-vector networks. Machine Learning.",
    "   • Platt (1999) — Probabilistic outputs for SVMs.",
    "   • Elkan (2001) — Foundations of cost-sensitive learning. IJCAI.",
    "   • Breiman (2001) — Random forests. Machine Learning.",
    "   • Saerens et al. (2002) — Bayes prior-shift probability adjustment. Neural Computation.",
    "   • Geurts et al. (2006) — Extremely randomized trees. Machine Learning.",
    "   • Dal Pozzolo et al. (2015); Saito & Rehmsmeier (2015); Chen & Guestrin (2016).",
], size=16)
add_footer(s, 20)
add_notes(s, "Thank you for listening! Here are the future extensions and our key academic references. I am happy to answer any questions.")

prs.save(str(OUT_PATH))
print(f"Saved {len(prs.slides)}-slide presentation to: {OUT_PATH}")
