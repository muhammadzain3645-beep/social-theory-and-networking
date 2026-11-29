"""Build a clean, large-font (21-24 pt) 16:9 PowerPoint deck for the unified Covid_Twitter_Data.mat project."""
from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt


NAVY = RGBColor(20, 42, 79)
BLUE = RGBColor(37, 99, 235)
TEAL = RGBColor(13, 148, 136)
SLATE = RGBColor(51, 65, 85)
LIGHT_BG = RGBColor(248, 250, 252)
CARD_BG = RGBColor(255, 255, 255)
BORDER = RGBColor(203, 213, 225)
DARK = RGBColor(15, 23, 42)


def new_slide(prs, title):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = LIGHT_BG

    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.95))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.5), Inches(0.12), Inches(12.3), Inches(0.72))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(27)
    p.font.bold = True
    p.font.color.rgb = RGBColor(255, 255, 255)
    return slide


def add_card(slide, left, top, width, height, heading=None, bullets=None, accent=BLUE, font_pt=22):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.adjustments[0] = 0.03
    card.fill.solid()
    card.fill.fore_color.rgb = CARD_BG
    card.line.color.rgb = BORDER
    card.line.width = Pt(1.2)

    tb = slide.shapes.add_textbox(Inches(left + 0.25), Inches(top + 0.18), Inches(width - 0.5), Inches(height - 0.36))
    tf = tb.text_frame
    tf.word_wrap = True
    first = True
    if heading:
        p = tf.paragraphs[0]
        p.text = heading
        p.font.size = Pt(font_pt + 2)
        p.font.bold = True
        p.font.color.rgb = accent
        p.space_after = Pt(10)
        first = False
    if bullets:
        for b in bullets:
            p = tf.paragraphs[0] if first else tf.add_paragraph()
            first = False
            p.text = f"• {b}"
            p.font.size = Pt(font_pt)
            p.font.color.rgb = DARK
            p.space_after = Pt(8)
    return card


def add_table(slide, left, top, width, height, headers, rows, font_pt=17):
    shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = shape.table
    for c, h in enumerate(headers):
        cell = tbl.cell(0, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.font.size = Pt(font_pt)
        p.font.bold = True
        p.font.color.rgb = RGBColor(255, 255, 255)
    for r_idx, row in enumerate(rows, start=1):
        for c, val in enumerate(row):
            cell = tbl.cell(r_idx, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor(241, 245, 249) if r_idx % 2 == 0 else CARD_BG
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.text = str(val)
            p.font.size = Pt(font_pt)
            p.font.color.rgb = DARK
    return tbl


def fit_picture(slide, img_path, left, top, max_w, max_h):
    with Image.open(img_path) as im:
        iw, ih = im.size
    scale = min(max_w / iw, max_h / ih)
    w, h = iw * scale, ih * scale
    x = left + (max_w - w) / 2
    y = top + (max_h - h) / 2
    return slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def main():
    root = Path(__file__).resolve().parent
    figs = root / "overleaf_paper" / "figures"
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # 1. Title Slide
    s1 = prs.slides.add_slide(prs.slide_layouts[6])
    s1.background.fill.solid()
    s1.background.fill.fore_color.rgb = NAVY
    tb = s1.shapes.add_textbox(Inches(0.8), Inches(1.4), Inches(11.7), Inches(4.8))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Explainable Rumor Detection & Temporal-Graph\nInfluential-Node Analysis in Social Networks"
    p.font.size = Pt(36)
    p.font.bold = True
    p.font.color.rgb = RGBColor(255, 255, 255)
    p.space_after = Pt(20)

    p2 = tf.add_paragraph()
    p2.text = "Python Extension of Zhang et al. (Scientific Reports, 2026)"
    p2.font.size = Pt(24)
    p2.font.color.rgb = RGBColor(147, 197, 253)
    p2.space_after = Pt(30)

    p3 = tf.add_paragraph()
    p3.text = "Rehan Arshad (23F-3098)   |   Zain (22F-3645)   |   SE-7A"
    p3.font.size = Pt(22)
    p3.font.bold = True
    p3.font.color.rgb = RGBColor(255, 255, 255)
    p3.space_after = Pt(8)

    p4 = tf.add_paragraph()
    p4.text = "FAST-NUCES, Chiniot-Faisalabad Campus"
    p4.font.size = Pt(20)
    p4.font.color.rgb = RGBColor(203, 213, 225)

    # 2. Problem & Motivation
    s2 = new_slide(prs, "Research Problem & Motivation")
    add_card(s2, 0.5, 1.25, 5.95, 5.8, "Why Joint Analysis Matters", [
        "False claims spread fast and outpace manual fact-checking.",
        "Text classifiers flag content, not the users amplifying it.",
        "Deep models often act as opaque black boxes."
    ], accent=BLUE, font_pt=23)
    add_card(s2, 6.85, 1.25, 5.95, 5.8, "Base Study Limitations", [
        "Zhang et al. (2026) runs in MATLAB with no fixed seed.",
        "Test fold is passed as ValidationData during CNN training.",
        "Node ranking uses only a static undirected MST heuristic."
    ], accent=TEAL, font_pt=23)

    # 3. Literature Review (1/2): Graph-Based & User-Behavior Studies
    s3 = new_slide(prs, "Literature Review: Graph-Based & User-Behavior (1/2)")
    t3 = add_table(s3, 0.5, 1.25, 12.33, 5.75,
                   ["Study", "Methodology & Datasets", "Key Findings", "Main Limitations"],
                   [
                       ["DHGAT (Lakzaei et al., 2025)", "Heterogeneous GAT, Gumbel-Softmax, FastText (LIAR)", "50.51% acc, 47.63% F1 (30% labels)", "Single political domain; metadata reliant"],
                       ["LOSS-GAT (Lakzaei et al., 2025)", "Doc2Vec, Katz propagation, GATv2 (5 EN/PT sets)", ">10% gain over baselines", "Pseudo-label error; graph scaling cost"],
                       ["MRTS (Li et al., 2026)", "Adaptive temporal seg., 3-view GNN, BERT (Weibo, PHEME)", "96.2% Weibo / 88.2% PHEME acc", "BERT-dependent; high graph cost"],
                       ["AttGCN-KS (Xiao et al., 2025)", "TD/BU-GCN, CAL, Kernel Subtree (Weibo2016, PHEME)", "86.1% PHEME / 97.5% Weibo acc", "Manual KS features; table discrepancy"],
                       ["TSFN (Hashemi et al., 2026)", "Continuous user TSFN + RF + content (PolitiFact, GossipCop)", "92.7% / 95.4% acc (10-fold CV)", "Twitter/topic bias; active-user selection"]
                   ], font_pt=16)
    for c, w in enumerate([2.8, 3.9, 2.5, 3.13]):
        t3.columns[c].width = Inches(w)

    # 4. Literature Review (2/2): Multimodal, RAG, Analytics & Base Study
    s4 = new_slide(prs, "Literature Review: Multimodal, RAG & Base Study (2/2)")
    t4 = add_table(s4, 0.5, 1.25, 12.33, 5.85,
                   ["Study", "Methodology & Datasets", "Key Findings", "Main Limitations"],
                   [
                       ["Lu & Yao (2025)", "BERT, ResNet, SlowFast, residual attn (LIAR, FNN, Weibo)", "97.7% acc, 92.4% F1", "Missing-modality sensitivity; 4.1h train"],
                       ["MGCL (Zhang et al., 2026)", "RoBERTa, VGGish, VGG19, HGT contrastive (FakeSV)", "79.35% acc, 79.30% F1", "Small Chinese dataset only"],
                       ["CDLR (Abbas & Taeihagh, 2025)", "GloVe-RNN, dual CNN, PCA, poly-kernel (5 sets)", "98.16% WELFake / 54.03% FA-KES", "Large cross-dataset variance"],
                       ["M&M-RAG (Harris et al., 2026)", "LaBSE retrieval + frozen Qwen2-VL (Urdu, MediaEval, Weibo)", "94.6% acc, 94.2% F1", "Translation drift; retrieval quality"],
                       ["Abraham et al. (2025)", "TF-IDF/XGBoost, ResNet50, VADER/NRCLex (BuzzFeed, 140k imgs)", "99.98% text / 98.85% img acc", "Separate pipelines; data on request"],
                       ["Base Study (Zhang et al., 2026)", "GloVe + 1D-CNN (HybridPool) + MST (COVID-19 Twitter)", "~99% acc + SIR overlap", "No XAI; test-as-val; static undirected MST"]
                   ], font_pt=15)
    for c, w in enumerate([2.8, 3.9, 2.5, 3.13]):
        t4.columns[c].width = Inches(w)

    # 4. Research Gap & Objectives
    s4 = new_slide(prs, "Research Gap & Project Objectives")
    add_card(s4, 0.5, 1.25, 5.95, 5.8, "Identified Gaps", [
        "Leaky evaluation and missing reproducibility controls.",
        "No SHAP explainability for rumor predictions.",
        "Static MST ignores temporal evolution & communities."
    ], accent=BLUE, font_pt=23)
    add_card(s4, 6.85, 1.25, 5.95, 5.8, "Core Objectives", [
        "Reproduce MATLAB 5-fold CV + MST in Python.",
        "Enforce a strict 70/15/15 split + Permutation SHAP.",
        "Add Temporal GCN-GRU, 5-feature composite & entropy."
    ], accent=TEAL, font_pt=23)

    # 5. Base Paper & Baselines
    s5 = new_slide(prs, "Base Paper & Baseline Approaches")
    add_card(s5, 0.5, 1.25, 5.95, 5.8, "Phase 1: Classifiers", [
        "1D-CNN: 3 Conv blocks + Hybrid Pooling (Avg + Max).",
        "Baselines: Random Forest, Poly-SVM, 3-NN, Logistic Reg.",
        "5/5 reference unit tests pass (test_reference.py)."
    ], accent=BLUE, font_pt=23)
    add_card(s5, 6.85, 1.25, 5.95, 5.8, "Phase 2: Undirected MST", [
        "Filters interactions to true-rumor messages (3 periods).",
        "Builds undirected graph with target-normalized weights.",
        "Computes Prim's MST and exact tree betweenness."
    ], accent=TEAL, font_pt=23)

    # 6. Proposed Framework Diagram
    s6 = new_slide(prs, "Proposed Two-Branch Framework")
    def box(x, y, w, h, txt, fill_rgb=CARD_BG, border_rgb=BLUE, pt=17):
        sh = s6.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        sh.adjustments[0] = 0.04
        sh.fill.solid(); sh.fill.fore_color.rgb = fill_rgb
        sh.line.color.rgb = border_rgb; sh.line.width = Pt(1.8)
        tf = sh.text_frame; tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]; p.text = txt; p.alignment = PP_ALIGN.CENTER
        p.font.size = Pt(pt); p.font.bold = True; p.font.color.rgb = DARK

    def darr(x, y):
        sh = s6.shapes.add_shape(MSO_SHAPE.DOWN_ARROW, Inches(x), Inches(y), Inches(0.28), Inches(0.28))
        sh.fill.solid(); sh.fill.fore_color.rgb = SLATE; sh.line.fill.background()

    box(1.5, 1.12, 10.3, 0.72, "COVID-19 Twitter Data: 14,300 Msgs (300-d)  |  267,798 Interactions  |  13,819 Users", RGBColor(219, 234, 254), NAVY, 18)
    darr(3.3, 1.88); darr(9.7, 1.88)

    box(0.6, 2.22, 5.7, 0.92, "Text Branch: Stratified 70/15/15 Split\n(10,010 Train / 2,145 Val / 2,145 Test)")
    darr(3.3, 3.18)
    box(0.6, 3.52, 5.7, 0.92, "1D-CNN (Hybrid Pool) + 4 Baselines\nSelected by Validation Macro-F1")
    darr(3.3, 4.48)
    box(0.6, 4.82, 5.7, 0.92, "Permutation SHAP Explanations\n300-d Embedding Attributions & Consistency")

    box(7.0, 2.22, 5.7, 0.92, "Network Branch: Cumulative Graphs\nDirected & Undirected (T <= 120, 240, 360)", CARD_BG, TEAL)
    darr(9.7, 3.18)
    box(7.0, 3.52, 5.7, 0.92, "Entropy, 5-Feature Composite (Louvain)\n& Discrete-Time Temporal GCN-GRU", CARD_BG, TEAL)
    darr(9.7, 4.48)
    box(7.0, 4.82, 5.7, 0.92, "12 Ranked User Lists (13,819 Users)\nCompared with MATLAB_MST", CARD_BG, TEAL)

    darr(3.3, 5.78); darr(9.7, 5.78)
    box(1.1, 6.12, 11.1, 0.88, "Dual Evaluation: Classification Metrics  +  SIR Reference Overlap & Paired SIR Diffusion", RGBColor(220, 252, 231), TEAL, 18)

    # 7. Experimental Setup
    s7 = new_slide(prs, "Implementation & Experimental Setup")
    add_card(s7, 0.5, 1.25, 5.95, 5.8, "Environment & Dataset", [
        "Python 3.13, PyTorch 2.15, scikit-learn 1.7, NetworkX, SHAP.",
        "Covid_Twitter_Data.mat: 8,395 authentic, 5,905 rumor.",
        "267,798 transactions across 13,819 users (3 windows)."
    ], accent=BLUE, font_pt=23)
    add_card(s7, 6.85, 1.25, 5.95, 5.8, "Fairness & Models", [
        "Fixed seed = 42; scalers fitted on training split only.",
        "Temporal GCN-GRU: 2-layer sparse GCN + GRU (T=1..3).",
        "Paired SIR: 10 trials, beta = 0.1, gamma = 1, k = 10 & 50."
    ], accent=TEAL, font_pt=23)

    # 8. Results Phase 1: Table
    s8 = new_slide(prs, "Results (Phase 1): Rumor Classification")
    add_table(s8, 0.5, 1.3, 12.3, 5.5,
              ["Protocol", "Model", "Accuracy", "Rumor F1", "Macro-F1", "ROC-AUC"],
              [
                  ["Base 5-Fold CV", "1D-CNN (4 ep.)", "0.9976", "0.9970", "—", "1.0000"],
                  ["Proposed 70/15/15", "1D-CNN (val-sel.)", "1.0000", "1.0000", "1.0000", "1.0000"],
                  ["Proposed 70/15/15", "KNN (k=5)", "0.8471", "0.7865", "0.8337", "0.9154"],
                  ["Proposed 70/15/15", "SVM (poly)", "0.8135", "0.7704", "0.8067", "0.8487"],
                  ["Proposed 70/15/15", "Random Forest", "0.8000", "0.7594", "0.7941", "0.8142"],
                  ["Proposed 70/15/15", "Logistic Regression", "0.7953", "0.7524", "0.7890", "0.8080"]
              ], font_pt=18)

    # 9. Results Phase 1: Visuals
    s9 = new_slide(prs, "Phase 1 Visuals: Confusion Matrices & ROC")
    fit_picture(s9, figs / "confusion_matrices.png", 0.4, 1.15, 12.5, 2.75)
    fit_picture(s9, figs / "roc.png", 1.5, 4.05, 10.3, 3.15)

    # 10. Results Phase 2: Table (Temporal GCN-GRU + 5F + Entropy vs MST)
    s10 = new_slide(prs, "Results (Phase 2): Improvements vs. MATLAB_MST")
    add_table(s10, 0.5, 1.25, 12.3, 4.7,
              ["Period", "Method", "Hits@300", "Prec@300", "SIR Infected (k=50)"],
              [
                  ["P1 (T<=120)", "MATLAB_MST / comp_5f_eq / entropy", "35 / 25 / 0", "0.117 / 0.083 / 0.000", "56.3 / 81.1 / 923.9"],
                  ["P2 (T<=240)", "MATLAB_MST / temporal_gcn_gru / entropy", "38 / 33 / 0", "0.127 / 0.110 / 0.000", "62.7 / 79.1 / 2612.5"],
                  ["P3 (T<=360)", "MATLAB_MST (Original)", "23", "0.0767", "85.5 ± 12.8"],
                  ["P3 (T<=360)", "temporal_gcn_gru (Ours)", "40 (+74%)", "0.1333 (Best)", "107.0 ± 19.0 (+25%)"],
                  ["P3 (T<=360)", "composite_5f_equal (Ours)", "16", "0.0533", "121.2 ± 9.6 (+42%)"],
                  ["P3 (T<=360)", "entropy (Ours)", "0", "0.0000", "5076.6 ± 90.7 (59.4x)"]
              ], font_pt=17)
    add_card(s10, 0.5, 6.1, 12.3, 1.1, None, [
        "temporal_gcn_gru beats MATLAB_MST on BOTH Period-3 reference overlap (40 vs 23) and SIR spread (107.0 vs 85.5)."
    ], accent=TEAL, font_pt=20)

    # 11. Results Phase 2: Visuals
    s11 = new_slide(prs, "Phase 2 Visuals: Precision@K & SIR Spread")
    fit_picture(s11, figs / "ranking_comparison.png", 0.4, 1.2, 6.15, 5.8)
    fit_picture(s11, figs / "sir_comparison.png", 6.75, 1.2, 6.15, 5.8)

    # 12. Why Temporal GNN & Entropy Behave Differently
    s12 = new_slide(prs, "Why Temporal GNN & Entropy Behave Differently")
    add_card(s12, 0.5, 1.25, 5.95, 5.8, "Why Entropy Wins SIR Spread", [
        "Power-law out_degree has lowest entropy (0.799–0.833).",
        "out_degree + reach receive 62.0%–79.6% of total weight.",
        "Seeding high-out_degree authors maximizes SIR cascades."
    ], accent=BLUE, font_pt=22)
    add_card(s12, 6.85, 1.25, 5.95, 5.8, "Why Temporal GCN-GRU Wins Period 3", [
        "0/498 high-out_degree authors are in SIR_top300.",
        "300/300 SIR_top300 users have in_degree > 5.",
        "GCN-GRU learns structural + active evolution across T=1..3."
    ], accent=TEAL, font_pt=22)

    # 13. SHAP Explainability
    s13 = new_slide(prs, "SHAP Explainability (300-d Embeddings)")
    fit_picture(s13, figs / "shap_examples.png", 0.4, 1.2, 6.4, 5.8)
    add_card(s13, 7.05, 1.3, 5.75, 5.6, "SHAP Verification", [
        "Permutation SHAP explains CNN rumor probability (max_evals = 601).",
        "Exact additivity: 0.0 residual (TP) and -1.7e-13 (TN).",
        "Raw words are absent in .mat, so SHAP audits embedding dimensions 1–300."
    ], accent=TEAL, font_pt=22)

    # 14. Limitations & Future Work
    s14 = new_slide(prs, "Limitations & Future Work")
    add_card(s14, 0.5, 1.25, 5.95, 5.8, "Limitations", [
        "Covid_Twitter_Data.mat omits raw text & exact timestamps.",
        "Observed direct reach duplicated out_degree (isolated via ablation).",
        "Directed betweenness used 64 sampled pivots on CPU."
    ], accent=BLUE, font_pt=22)
    add_card(s14, 6.85, 1.25, 5.95, 5.8, "Future Work", [
        "Test contextual transformers where raw tweet text is released.",
        "Explore end-to-end multimodal GNNs on full propagation trees.",
        "Evaluate continuous-time temporal graph architectures."
    ], accent=TEAL, font_pt=22)

    # 15. Conclusion
    s15 = new_slide(prs, "Conclusion & Key Contributions")
    add_card(s15, 0.6, 1.3, 12.1, 5.6, "Summary", [
        "Reproduced Zhang et al. (2026) in Python with a leak-free 70/15/15 split and 7/7 passing unit tests.",
        "1D-CNN achieved 99.7%–100% test accuracy with exact-additivity Permutation SHAP explanations.",
        "temporal_gcn_gru beat MATLAB_MST in Period 3 on both SIR_Ranking (40 vs 23 hits) and SIR spread (107.0 vs 85.5).",
        "composite_5f_equal and entropy boosted directed SIR spread up to 59.4x MATLAB_MST."
    ], accent=NAVY, font_pt=23)

    # 17. References (1/2)
    s16 = new_slide(prs, "References (1/2)")
    add_card(s16, 0.5, 1.2, 12.33, 5.9, "Graph-Based & User-Behavior Studies", [
        "[1] Lakzaei, B., Chehreghani, M. H., & Bagheri, A. (2025). A decision-based heterogeneous graph attention network for multi-class fake news detection (DHGAT). Knowledge-Based Systems, 114499.",
        "[2] Lakzaei, B., Chehreghani, M. H., & Bagheri, A. (2025). LOSS-GAT: Label propagation and one-class semi-supervised graph attention network for fake news detection. Applied Soft Computing, 174, 112965.",
        "[3] Li, A., Wang, J., Wang, Z., et al. (2026). Social media rumor detection using multi-relational temporal-semantic augmented dynamic graph neural networks (MRTS). Complex & Intelligent Systems.",
        "[4] Xiao, X., Wu, Z., Cai, C., et al. (2025). A novel high-accuracy graph neural network-based rumor detection method (AttGCN-KS). Eng. Appl. Artif. Intell., 162, 112329.",
        "[5] Hashemi, A., Moosavi, M. R., Shi, W., & Giachanou, A. (2026). Enhancing fake news detection through estimating user tendencies to spread fake news (TSFN). Data and Information Management, 10(2), 100115."
    ], accent=BLUE, font_pt=18)

    # 18. References (2/2)
    s17 = new_slide(prs, "References (2/2)")
    add_card(s17, 0.5, 1.2, 12.33, 5.9, "Multimodal, RAG, Analytics & Base Study", [
        "[6] Lu, Y., & Yao, N. (2025). A fake news detection model using the integration of multimodal attention mechanism and residual convolutional network. Scientific Reports, 15, 20544.",
        "[7] Zhang, Y., Ma, X., Song, C., et al. (2026). Multimodal graph contrastive learning for fake news video detection (MGCL). J. King Saud Univ. - Comput. Inf. Sci., 38, 11.",
        "[8] Abbas, F., & Taeihagh, A. (2025). A multi-level fusion-based framework for multimodal fake news classification using semantic feature extraction (CDLR). Int. J. Mach. Learn. & Cybern., 16, 6531–6560.",
        "[9] Harris, S., Ta, V. T., Trovati, M., et al. (2026). Multimodal misinformation detection across diverse languages using RAG and LLMs (M&M-RAG). J. Intell. Inf. Syst., 64, 1719–1746.",
        "[10] Abraham, T. M., Wen, T., Wu, T., & Chen, Y.-w. (2025). Leveraging data analytics for detection and impact evaluation of fake news and deepfakes in social networks. Humanities & Social Sciences Communications, 12, 1040.",
        "[11] Zhang, W., Qian, M., & Zhang, Q. (2026). A multi-modal approach for recognizing fake news and influential nodes in spreading them using deep learning and network analysis. Scientific Reports, 16, 9775 (Base Study)."
    ], accent=TEAL, font_pt=17)

    out = root / "presentation.pptx"
    prs.save(out)
    print("Saved presentation:", out, "slides:", len(prs.slides))


if __name__ == "__main__":
    main()
