import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, precision_recall_curve, average_precision_score
from sklearn.preprocessing import LabelBinarizer

# ==========================================================
# 1. CONFIGURATION & PATHS
# ==========================================================

OUTPUT_DIR = "/Users/apple/StudioProjects/Research Project/without_facilitator/open source models/gpt/results/genration gaps/results"

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)
    print(f"📁 Created directory: {OUTPUT_DIR}")

GGI_LABELS = [
    'slang mismatch', 'perceived disrespect', 'stereotyped expectation', 
    'ignored input', 'method divergence', 'digital disparity', 'none'
]

ORIGINAL_DIR = "/Users/apple/StudioProjects/Research Project/dataset/labeled_data_original"
GPT_DIR = "/Users/apple/StudioProjects/Research Project/without_facilitator/open source models/gpt/gpt_labels"

def normalize(text):
    if not text: return "none"
    return str(text).lower().strip().replace("_", " ").replace("-", " ")

def calculate_metrics_set(yt, yp):
    """Calculates the 6 core metrics: ACC, P, R, F1, WP, WF1"""
    acc = accuracy_score(yt, yp)
    p, r, f1, _ = precision_recall_fscore_support(yt, yp, average='macro', zero_division=0)
    wp, _, wf1, _ = precision_recall_fscore_support(yt, yp, average='weighted', zero_division=0)
    return [acc, p, r, f1, wp, wf1]

# ==========================================================
# 2. DATA EXTRACTION
# ==========================================================
y_true = []
y_pred = []

print("--- Starting Processing ---")

for i in range(1, 36):
    orig_path = os.path.join(ORIGINAL_DIR, f"transcript_{i}.json")
    gpt_path = os.path.join(GPT_DIR, f"gpt_{i}.json")

    if os.path.exists(orig_path) and os.path.exists(gpt_path):
        with open(orig_path, 'r', encoding='utf-8') as f_o, \
             open(gpt_path, 'r', encoding='utf-8') as f_g:
            try:
                data_o = json.load(f_o).get('utterances', [])
                data_g = json.load(f_g).get('utterances', [])
                loop_range = min(len(data_o), len(data_g))
                for idx in range(loop_range):
                    uo, ug = data_o[idx], data_g[idx]
                    gold = normalize(uo.get('generation_gap_indicator', 'none'))
                    pred = normalize(ug.get('generation_gap_indicator', 'none'))
                    y_true.append(gold)
                    y_pred.append(pred)
            except Exception as e:
                print(f"❌ Error in File {i}: {e}")

# ==========================================================
# 3. DUAL-MODE METRICS CALCULATION
# ==========================================================
if y_true:
    # 1. Overall Metrics (All data)
    overall_metrics = calculate_metrics_set(y_true, y_pred)

    # 2. Filtering ONLY where BOTH are 'none' (Removing easy negatives)
    y_true_no_double_none = []
    y_pred_no_double_none = []
    for t, p in zip(y_true, y_pred):
        if not (t == 'none' and p == 'none'):
            y_true_no_double_none.append(t)
            y_pred_no_double_none.append(p)
    
    # Calculate metrics for the No-Double-None case
    ndn_metrics = calculate_metrics_set(y_true_no_double_none, y_pred_no_double_none) if y_true_no_double_none else [0]*6

    # 3. Filtering for "Ground Truth is a Gap" subset
    y_true_filt_gt = [t for t, p in zip(y_true, y_pred) if t != 'none']
    y_pred_filt_gt = [p for t, p in zip(y_true, y_pred) if t != 'none']
    detection_metrics = calculate_metrics_set(y_true_filt_gt, y_pred_filt_gt) if y_true_filt_gt else [0]*6

    # ==========================================================
    # 4. REPORT GENERATION & SAVING
    # ==========================================================
    
    report_df = pd.DataFrame({
        "Metric": ["ACC", "P", "R", "F1", "WP", "WF1"],
        "Overall (All)": [round(x, 4) for x in overall_metrics],
        "Detection (GT is Gap)": [round(x, 4) for x in detection_metrics],
        "No-Double-None": [round(x, 4) for x in ndn_metrics]
    })

    results_path = os.path.join(OUTPUT_DIR, "ggi_dual_performance_report.csv")
    report_df.to_csv(results_path, index=False)

    print("\n📊 GGI PERFORMANCE REPORT")
    print("=" * 65)
    print(report_df.to_string(index=False))
    print("=" * 65)

    # --- FULL CONFUSION MATRIX ---
    plt.figure(figsize=(12, 10))
    cm = confusion_matrix(y_true, y_pred, labels=GGI_LABELS)
    sns.heatmap(cm, annot=True, fmt='d', cmap='YlOrBr', xticklabels=GGI_LABELS, yticklabels=GGI_LABELS)
    plt.title('GPT4-o')
    plt.ylabel('Actual (Ground Truth)')
    plt.xlabel('Predicted')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "ggi_confusion_matrix_overall.png"))
    plt.close()
    
    # --- NO-DOUBLE-NONE CONFUSION MATRIX ---
    if y_true_no_double_none:
        plt.figure(figsize=(12, 10))
        cm_no_dn = confusion_matrix(y_true_no_double_none, y_pred_no_double_none, labels=GGI_LABELS)
        
        sns.heatmap(cm_no_dn, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=GGI_LABELS, yticklabels=GGI_LABELS)
        
        plt.title('GPT4-o')
        plt.ylabel('Actual (Ground Truth)')
        plt.xlabel('Predicted (GPT)')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "ggi_confusion_matrix_no_double_none.png"))
        plt.close()

    # ==========================================================
    # 5. PRECISION-RECALL CURVE (Multi-class One-vs-Rest)
    # ==========================================================
    lb = LabelBinarizer()
    lb.fit(GGI_LABELS)
    y_true_bin = lb.transform(y_true)
    y_pred_bin = lb.transform(y_pred)

    plt.figure(figsize=(10, 8))
    for i, class_label in enumerate(GGI_LABELS):
        precision, recall, _ = precision_recall_curve(y_true_bin[:, i], y_pred_bin[:, i])
        ap = average_precision_score(y_true_bin[:, i], y_pred_bin[:, i])
        plt.plot(recall, precision, lw=2, label=f"{class_label} (AP={ap:.2f})")

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve (GGI Multi-Class)")
    plt.legend(loc="lower left", fontsize=8)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "ggi_precision_recall_curve.png"))
    plt.close()

    print(f"\n✅ Success! Files saved to:\n📂 {OUTPUT_DIR}")
else:
    print("❌ No data processed. Check your file paths.")
