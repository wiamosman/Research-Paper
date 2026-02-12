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
OUTPUT_DIR = "/Users/apple/StudioProjects/Research Project/without_facilitator/open source models/gemini/results/intent/results"

# Source Directories
ORIGINAL_DIR = "/Users/apple/StudioProjects/Research Project/dataset/labeled_data_original"
GPT_DIR = "/Users/apple/StudioProjects/Research Project/without_facilitator/open source models/gemini/gemini_labels"

# Create the directory if it doesn't exist
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)
    print(f"📁 Created directory: {OUTPUT_DIR}")

INTENT_LABELS = [
    "complain", "praise", "apologize", "thank", "criticize", "agree", "taunt", "flaunt", "joke",
    "oppose", "comfort", "care", "inform", "advise", "arrange", "introduce", "leave", "prevent",
    "greet", "ask for help", "doubt", "acknowledge", "refuse", "warn", "emphasize", 
    "asking for opinions", "confirm", "explain", "invite", "plan"
]

def normalize(text):
    """Clean labels for fair comparison and handle variations"""
    if not text: return "none"
    text = str(text).lower().strip().replace("_", " ").replace("-", " ")
    if text == "apologise": return "apologize"
    return text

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

print("--- Starting Intent Processing (Dual-Mode) ---")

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
                        y_true.append(normalize(uo.get('intent', 'none')))
                        y_pred.append(normalize(ug.get('intent', 'none')))
            except Exception as e:
                print(f"❌ Error in File {i}: {e}")

# ==========================================================
# 3. METRICS & VISUALIZATION
# ==========================================================

if y_true:
    # 1. Overall Metrics (Including 'none' if present)
    overall_metrics = calculate_metrics_set(y_true, y_pred)

    # 2. Detection Metrics (Non-None Only)
    y_true_filt = [t for t, p in zip(y_true, y_pred) if t != 'none']
    y_pred_filt = [p for t, p in zip(y_true, y_pred) if t != 'none']
    
    detection_metrics = calculate_metrics_set(y_true_filt, y_pred_filt) if y_true_filt else [0]*6

    # 3. Create Final Report Table
    report_df = pd.DataFrame({
        "Metric": ["ACC", "P", "R", "F1", "WP", "WF1"],
        "Overall (All)": [round(x, 4) for x in overall_metrics],
        "Detection (Non-None)": [round(x, 4) for x in detection_metrics]
    })

    # Save Master CSV
    report_df.to_csv(os.path.join(OUTPUT_DIR, "intent_dual_performance.csv"), index=False)

    # 4. Detailed Per-Class Stats (Standard functionality)
    clean_labels = [normalize(l) for l in INTENT_LABELS]
    p_c, r_c, f1_c, _ = precision_recall_fscore_support(y_true, y_pred, labels=clean_labels, zero_division=0)
    
    pd.DataFrame({
        "Intent": INTENT_LABELS,
        "P": p_c, "R": r_c, "F1": f1_c
    }).to_csv(os.path.join(OUTPUT_DIR, "intent_detailed_per_class.csv"), index=False)

    # 5. Confusion Matrix Visualization
    plt.figure(figsize=(22, 18))
    cm = confusion_matrix(y_true, y_pred, labels=clean_labels)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=clean_labels, yticklabels=clean_labels)
    plt.title("Intent Classification: Forced Alignment (Overall)")
    plt.ylabel('Actual (Ground Truth)')
    plt.xlabel('Predicted (GPT)')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "intent_confusion_matrix.png"))

    # Print Report to Console
    print("\n" + "="*55)
    print("📊 INTENT PERFORMANCE REPORT")
    print("="*55)
    print(report_df.to_string(index=False))
    print("-" * 55)
    print(f"Total Samples: {len(y_true)} | Non-None Intents: {len(y_true_filt)}")
    print(f"\n✅ All results saved in:\n📂 {OUTPUT_DIR}")
else:
    print("❌ No data processed. Please check if your JSON files contain the 'intent' key.")