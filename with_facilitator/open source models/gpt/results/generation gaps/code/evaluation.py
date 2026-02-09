import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

# ==========================================================
# 1. CONFIGURATION & PATHS
# ==========================================================
# Targeted output directory for GPT results
OUTPUT_DIR = "/Users/apple/StudioProjects/Research Project/with_facilitator/open source models/gpt/results/generation gaps/results"
ORIGINAL_DIR = "/Users/apple/StudioProjects/Research Project/dataset/facilitator_labeled"
GPT_DIR = "/Users/apple/StudioProjects/Research Project/with_facilitator/open source models/gpt/gpt_prediction"

# Create the directory if it doesn't exist
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)
    print(f"📁 Created directory: {OUTPUT_DIR}")

GGI_LABELS = [
    'slang mismatch', 'perceived disrespect', 'stereotyped expectation', 
    'ignored input', 'method divergence', 'digital disparity', 'none'
]

# Labels excluding 'none' for the secondary confusion matrix
NON_NONE_LABELS = [label for label in GGI_LABELS if label != 'none']

def normalize(text):
    if not text: return "none"
    return str(text).lower().strip().replace("_", " ").replace("-", " ")

def calculate_metrics_set(yt, yp):
    """Calculates the 6 core metrics: ACC, P, R, f1, WP, WF1"""
    acc = accuracy_score(yt, yp)
    p, r, f1, _ = precision_recall_fscore_support(yt, yp, average='macro', zero_division=0)
    # Using average='weighted' for WP and WF1
    wp, _, wf1, _ = precision_recall_fscore_support(yt, yp, average='weighted', zero_division=0)
    return [acc, p, r, f1, wp, wf1]

# ==========================================================
# 2. UTILITY: FIND FILES
# ==========================================================
orig_files = [f for f in os.listdir(ORIGINAL_DIR) if f.endswith('.json')] if os.path.exists(ORIGINAL_DIR) else []
gpt_files = [f for f in os.listdir(GPT_DIR) if f.endswith('.json')] if os.path.exists(GPT_DIR) else []

def find_file_by_id(file_list, number):
    target = str(number)
    for f in file_list:
        if re.search(rf'(?<!\d){target}(?!\d)', f):
            return f
    return None

# ==========================================================
# 3. DATA EXTRACTION
# ==========================================================
y_true = []
y_pred = []
found_pairs = 0

print("--- Starting GPT GGI Processing (Dual-Mode) ---")

for i in range(1, 36):
    fname_o = find_file_by_id(orig_files, i)
    fname_g = find_file_by_id(gpt_files, i)

    if fname_o and fname_g:
        path_o = os.path.join(ORIGINAL_DIR, fname_o)
        path_g = os.path.join(GPT_DIR, fname_g)
        
        try:
            with open(path_o, 'r', encoding='utf-8') as f_o, \
                 open(path_g, 'r', encoding='utf-8') as f_g:
                
                raw_o = json.load(f_o)
                raw_g = json.load(f_g)

                # Smart extraction logic for lists or dicts
                u_o = raw_o if isinstance(raw_o, list) else raw_o.get('utterances', [])
                u_g = raw_g if isinstance(raw_g, list) else raw_g.get('utterances', [])

                loop_range = min(len(u_o), len(u_g))
                if loop_range > 0:
                    found_pairs += 1
                    for idx in range(loop_range):
                        gold = normalize(u_o[idx].get('generation_gap_indicator', 'none'))
                        pred = normalize(u_g[idx].get('generation_gap_indicator', 'none'))
                        y_true.append(gold)
                        y_pred.append(pred)
                
        except Exception as e:
            print(f"❌ Error in File Pair {i}: {e}")

# ==========================================================
# 4. METRICS CALCULATION & SAVING
# ==========================================================
if y_true:
    # 1. Overall Metrics (All samples)
    overall_metrics = calculate_metrics_set(y_true, y_pred)

    # 2. Detection Metrics (Only where ground truth is NOT 'none')
    y_true_filt = [t for t, p in zip(y_true, y_pred) if t != 'none']
    y_pred_filt = [p for t, p in zip(y_true, y_pred) if t != 'none']
    detection_metrics = calculate_metrics_set(y_true_filt, y_pred_filt) if y_true_filt else [0]*6

    # 3. No-Double-None Metrics (Removing samples where BOTH are none)
    y_true_ndn = []
    y_pred_ndn = []
    for t, p in zip(y_true, y_pred):
        if not (t == 'none' and p == 'none'):
            y_true_ndn.append(t)
            y_pred_ndn.append(p)
    ndn_metrics = calculate_metrics_set(y_true_ndn, y_pred_ndn) if y_true_ndn else [0]*6

    # --- Create Final Report Table ---
    report_df = pd.DataFrame({
        "Metric": ["ACC", "P", "R", "F1", "WP", "WF1"],
        "Overall (All)": [round(x, 4) for x in overall_metrics],
        "Detection (GT Non-None)": [round(x, 4) for x in detection_metrics],
        "No-Double-None": [round(x, 4) for x in ndn_metrics]
    })

    # Save Dual Performance CSV
    report_df.to_csv(os.path.join(OUTPUT_DIR, "gpt_ggi_dual_performance.csv"), index=False)

    # Save Detailed Per-Class CSV (Original functionality)
    p_c, r_c, f1_c, _ = precision_recall_fscore_support(y_true, y_pred, labels=GGI_LABELS, zero_division=0)
    pd.DataFrame({
        "GGI_Category": GGI_LABELS, 
        "P": p_c, "R": r_c, "F1": f1_c
    }).to_csv(os.path.join(OUTPUT_DIR, "gpt_detailed_per_class.csv"), index=False)

    # --- 1. Confusion Matrix (Overall) ---
    plt.figure(figsize=(12, 10))
    cm = confusion_matrix(y_true, y_pred, labels=GGI_LABELS)
    sns.heatmap(cm, annot=True, fmt='d', cmap='YlOrBr', xticklabels=GGI_LABELS, yticklabels=GGI_LABELS)
    plt.title('GPT GGI Confusion Matrix (Overall)')
    plt.ylabel('Actual (Ground Truth)')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "gpt_ggi_confusion_matrix.png"))
    plt.close()

    # --- 2. Confusion Matrix (Non-None Gaps Only) ---
    if y_true_filt:
        plt.figure(figsize=(12, 10))
        cm_filt = confusion_matrix(y_true_filt, y_pred_filt, labels=NON_NONE_LABELS)
        sns.heatmap(cm_filt, annot=True, fmt='d', cmap='Blues', xticklabels=NON_NONE_LABELS, yticklabels=NON_NONE_LABELS)
        plt.title('GPT GGI Confusion Matrix (Non-None Gaps Only)')
        plt.ylabel('Actual (Ground Truth)')
        plt.xlabel('Predicted')
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "gpt_ggi_confusion_matrix_non_none.png"))
        plt.close()

    # --- 3. Confusion Matrix (No Double-None) ---
    if y_true_ndn:
        plt.figure(figsize=(12, 10))
        cm_ndn = confusion_matrix(y_true_ndn, y_pred_ndn, labels=GGI_LABELS)
        sns.heatmap(cm_ndn, annot=True, fmt='d', cmap='Blues', xticklabels=GGI_LABELS, yticklabels=GGI_LABELS)
        plt.title('GPT GGI Confusion Matrix (Excluding Double-None)')
        plt.ylabel('Actual (Ground Truth)')
        plt.xlabel('Predicted')
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "gpt_ggi_confusion_matrix_no_double_none.png"))
        plt.close()
    
    # --- Console Output ---
    print("\n" + "="*70)
    print("📊 GPT GGI REPORT: STABILITY VS. GAP DETECTION")
    print("="*70)
    print(report_df.to_string(index=False))
    print("-" * 70)
    print(f"Total: {len(y_true)} | Gaps: {len(y_true_filt)} | Non-Negative pairs: {len(y_true_ndn)}")
    print(f"✅ Results saved in: {OUTPUT_DIR}")
    
else:
    print("❌ Data extraction failed. Check your JSON keys and file paths.")