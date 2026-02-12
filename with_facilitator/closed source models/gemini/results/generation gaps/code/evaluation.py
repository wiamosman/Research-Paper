import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

# ==========================================================
# 1. CONFIGURATION & PATHS
# ==========================================================
GGI_LABELS = [
    'slang mismatch', 'perceived disrespect', 'stereotyped expectation', 
    'ignored input', 'method divergence', 'digital disparity', 'none'
]

# Labels for the non-none matrix
NON_NONE_LABELS = [l for l in GGI_LABELS if l != 'none']

# Input Paths
ORIGINAL_DIR = (
    "/Users/apple/StudioProjects/Research Project/dataset/facilitator_labeled"
) 

GEMINI_DIR = (
    "/Users/apple/StudioProjects/Research Project/with_facilitator/open source models/gemini/gemini_predictions"
) 

# Output Path (Target Directory)
OUTPUT_DIR = "/Users/apple/StudioProjects/Research Project/with_facilitator/open source models/gemini/results/generation gaps/results"

# Create the directory if it doesn't exist
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)
    print(f"📁 Created directory: {OUTPUT_DIR}")

def normalize(text):
    if not text: return "none"
    return str(text).lower().strip().replace("_", " ").replace("-", " ")

def calculate_metrics_set(yt, yp):
    """Calculates the 6 core metrics requested"""
    acc = accuracy_score(yt, yp)
    p, r, f1, _ = precision_recall_fscore_support(yt, yp, average='macro', zero_division=0)
    wp, _, wf1, _ = precision_recall_fscore_support(yt, yp, average='weighted', zero_division=0)
    return [acc, p, r, f1, wp, wf1]

# ==========================================================
# 2. DATA EXTRACTION (FORCED ALIGNMENT)
# ==========================================================
y_true = []
y_pred = []

print("--- Starting Gemini GGI Processing (Dual-Mode) ---")

for i in range(1, 36):
    orig_path = os.path.join(ORIGINAL_DIR, f"fac_{i}.json")
    gemini_path = os.path.join(GEMINI_DIR, f"gemini_{i}.json")

    if os.path.exists(orig_path) and os.path.exists(gemini_path):
        with open(orig_path, 'r', encoding='utf-8') as f_o, \
             open(gemini_path, 'r', encoding='utf-8') as f_g:
            try:
                data_o = json.load(f_o).get('utterances', [])
                data_g = json.load(f_g).get('utterances', [])
                
                loop_range = min(len(data_o), len(data_g))
                for idx in range(loop_range):
                    uo, ug = data_o[idx], data_g[idx]
                    if isinstance(uo, dict) and isinstance(ug, dict):
                        gold = normalize(uo.get('generation_gap_indicator', 'none'))
                        pred = normalize(ug.get('generation_gap_indicator', 'none'))
                        y_true.append(gold)
                        y_pred.append(pred)
            except Exception as e:
                print(f"❌ Error in File {i}: {e}")

# ==========================================================
# 3. DUAL-MODE CALCULATION & MATRIX
# ==========================================================
if y_true:
    # A. Confusion Matrix (Overall)
    plt.figure(figsize=(12, 10))
    cm = confusion_matrix(y_true, y_pred, labels=GGI_LABELS)
    sns.heatmap(cm, annot=True, fmt='d', cmap='BuGn', xticklabels=GGI_LABELS, yticklabels=GGI_LABELS)
    plt.title('Gemini GGI Confusion Matrix (Overall)')
    plt.ylabel('Actual (Ground Truth)')
    plt.xlabel('Predicted (Gemini)')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    matrix_path = os.path.join(OUTPUT_DIR, "gemini_ggi_confusion_matrix.png")
    plt.savefig(matrix_path)
    plt.close()

    # B. Overall Metrics
    overall = calculate_metrics_set(y_true, y_pred)

    # C. Non-None Metrics (Actual Gaps Only)
    y_t_filt = [t for t, p in zip(y_true, y_pred) if t != 'none']
    y_p_filt = [p for t, p in zip(y_true, y_pred) if t != 'none']
    filtered = calculate_metrics_set(y_t_filt, y_p_filt) if y_t_filt else [0]*6

    # NEW: D. No-Double-None Logic (Excluding cases where both are 'none')
    y_t_ndn = []
    y_p_ndn = []
    for t, p in zip(y_true, y_pred):
        if not (t == 'none' and p == 'none'):
            y_t_ndn.append(t)
            y_p_ndn.append(p)
    
    ndn_metrics = calculate_metrics_set(y_t_ndn, y_p_ndn) if y_t_ndn else [0]*6

    # Confusion Matrix (Non-None Only - Blue)
    if y_t_filt:
        plt.figure(figsize=(12, 10))
        cm_non_none = confusion_matrix(y_t_filt, y_p_filt, labels=NON_NONE_LABELS)
        sns.heatmap(cm_non_none, annot=True, fmt='d', cmap='Blues', xticklabels=NON_NONE_LABELS, yticklabels=NON_NONE_LABELS)
        plt.title('Gemini GGI Confusion Matrix (Non-None Gaps Only)')
        plt.ylabel('Actual (Ground Truth)')
        plt.xlabel('Predicted (Gemini)')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        non_none_matrix_path = os.path.join(OUTPUT_DIR, "gemini_ggi_confusion_matrix_non_none.png")
        plt.savefig(non_none_matrix_path)
        plt.close()

    # Confusion Matrix (No-Double-None - Blue)
    if y_t_ndn:
        plt.figure(figsize=(12, 10))
        cm_ndn = confusion_matrix(y_t_ndn, y_p_ndn, labels=GGI_LABELS)
        sns.heatmap(cm_ndn, annot=True, fmt='d', cmap='Blues', xticklabels=GGI_LABELS, yticklabels=GGI_LABELS)
        plt.title('Gemini GGI Confusion Matrix (Excluding Double-None)')
        plt.ylabel('Actual (Ground Truth)')
        plt.xlabel('Predicted (Gemini)')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        ndn_matrix_path = os.path.join(OUTPUT_DIR, "gemini_ggi_confusion_matrix_no_double_none.png")
        plt.savefig(ndn_matrix_path)
        plt.close()

    # ==========================================================
    # 4. EXPORT & REPORT
    # ==========================================================
    report_df = pd.DataFrame({
        "Metric": ["ACC", "P", "R", "F1", "WP", "WF1"],
        "Overall (All)": [round(x, 4) for x in overall],
        "Detection (Non-None)": [round(x, 4) for x in filtered],
        "No-Double-None": [round(x, 4) for x in ndn_metrics]
    })

    print("\n" + "="*75)
    print("📊 GEMINI GGI REPORT: STABILITY VS. GAP DETECTION VS. NO-DOUBLE-NONE")
    print("="*75)
    print(report_df.to_string(index=False))
    print("-" * 75)
    print(f"Total Utterances: {len(y_true)} | Actual Gaps: {len(y_t_filt)} | NDN Pairs: {len(y_t_ndn)}")

    # Updated Save Path for CSV
    csv_path = os.path.join(OUTPUT_DIR, "gemini_ggi_dual_performance.csv")
    report_df.to_csv(csv_path, index=False)
    
    print(f"\n✅ Gemini GGI analysis complete.")
    print(f"📈 Overall Matrix: {matrix_path}")
    if y_t_filt: print(f"📈 Non-None Matrix: {non_none_matrix_path}")
    if y_t_ndn: print(f"📈 No-Double-None Matrix: {ndn_matrix_path}")
    print(f"📄 CSV saved to: {csv_path}")
else:
    print("❌ No data processed.")