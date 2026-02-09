import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

# ==========================================================
# 1. CONFIGURATION & PATHS
# ==========================================================

# Target Output Directory
OUTPUT_DIR = "/Users/apple/StudioProjects/Research Project/without_facilitator/open source models/gemini/results/dialogue act/results"

# Source Directories
ORIGINAL_DIR = "/Users/apple/StudioProjects/Research Project/dataset/labeled_data_original"
GPT_DIR = "/Users/apple/StudioProjects/Research Project/without_facilitator/open source models/gemini/gemini_labels"

# Create the directory if it doesn't exist
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)
    print(f"📁 Created directory: {OUTPUT_DIR}")

DA_LABELS = [
    'greeting', 'question', 'answer', 'statement-opinion', 'statement-non-opinion',
    'apology', 'command', 'agreement', 'disagreement', 'acknowledge', 'backchannel', 'others'
]

def normalize(text):
    """Normalizes underscores to dashes and cleans text for Dialogue Acts"""
    if not text: return "others"
    # Matches 'statement-opinion' or 'statement opinion' to 'statement-opinion'
    return str(text).lower().strip().replace("_", "-").replace(" ", "-")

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

print("--- Starting Dialogue Act Processing (Dual-Mode) ---")

for i in range(1, 36):
    orig_path = os.path.join(ORIGINAL_DIR, f"transcript_{i}.json")
    gpt_path = os.path.join(GPT_DIR, f"gemini_{i}.json")

    if os.path.exists(orig_path) and os.path.exists(gpt_path):
        with open(orig_path, 'r', encoding='utf-8') as f_o, \
             open(gpt_path, 'r', encoding='utf-8') as f_g:
            try:
                raw_o = json.load(f_o)
                raw_g = json.load(f_g)
                
                # Support both List and Dictionary formats
                data_o = raw_o if isinstance(raw_o, list) else raw_o.get('utterances', [])
                data_g = raw_g if isinstance(raw_g, list) else raw_g.get('utterances', [])

                loop_range = min(len(data_o), len(data_g))
                
                for idx in range(loop_range):
                    uo, ug = data_o[idx], data_g[idx]
                    if isinstance(uo, dict) and isinstance(ug, dict):
                        # Use 'others' as default for DA if key is missing
                        y_true.append(normalize(uo.get('dialogue_act', 'others')))
                        y_pred.append(normalize(ug.get('dialogue_act', 'others')))
            except Exception as e:
                print(f"❌ Error in File {i}: {e}")

# ==========================================================
# 3. METRICS & VISUALIZATION
# ==========================================================

if y_true:
    # 1. Overall Metrics
    overall_metrics = calculate_metrics_set(y_true, y_pred)

    # 2. Detection Metrics (Excluding 'others' as the null class)
    y_true_filt = [t for t, p in zip(y_true, y_pred) if t != 'others']
    y_pred_filt = [p for t, p in zip(y_true, y_pred) if t != 'others']
    
    detection_metrics = calculate_metrics_set(y_true_filt, y_pred_filt) if y_true_filt else [0]*6

    # 3. Save Dual Report Table
    report_df = pd.DataFrame({
        "Metric": ["ACC", "P", "R", "F1", "WP", "WF1"],
        "Overall (All)": [round(x, 4) for x in overall_metrics],
        "Detection (Non-Others)": [round(x, 4) for x in detection_metrics]
    })
    report_df.to_csv(os.path.join(OUTPUT_DIR, "da_dual_performance.csv"), index=False)

    # 4. Detailed Per-Class Stats
    clean_labels = [normalize(l) for l in DA_LABELS]
    p_c, r_c, f1_c, _ = precision_recall_fscore_support(y_true, y_pred, labels=clean_labels, zero_division=0)
    
    pd.DataFrame({
        "Dialogue_Act": DA_LABELS,
        "P": p_c, "R": r_c, "F1": f1_c
    }).to_csv(os.path.join(OUTPUT_DIR, "da_detailed_per_class.csv"), index=False)

    # 5. Confusion Matrix (Using 'Purples' as per original design)
    plt.figure(figsize=(14, 10))
    cm = confusion_matrix(y_true, y_pred, labels=clean_labels)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Purples', xticklabels=clean_labels, yticklabels=clean_labels)
    plt.title("Dialogue Act Classification Performance (Overall)")
    plt.ylabel('Actual (Ground Truth)')
    plt.xlabel('Predicted (GPT)')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "da_confusion_matrix.png"))

    # Print Report to Console
    print("\n" + "="*55)
    print("📊 DIALOGUE ACT PERFORMANCE REPORT")
    print("="*55)
    print(report_df.to_string(index=False))
    print("-" * 55)
    print(f"Total Samples: {len(y_true)} | Valid Dialogue Acts: {len(y_true_filt)}")
    print(f"\n✅ Results saved in:\n📂 {OUTPUT_DIR}")
else:
    print("❌ No data processed.")