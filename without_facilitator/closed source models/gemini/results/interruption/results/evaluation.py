import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

# ==========================================
# 1. CONFIGURATION & PATHS
# ==========================================
# This is where your results will be saved
OUTPUT_DIR = "/Users/apple/StudioProjects/Research Project/without_facilitator/open source models/gemini/results/interruption/results"

# Source Directories
ORIGINAL_DIR = "/Users/apple/StudioProjects/Research Project/dataset/labeled_data_original"
# Check if your files here are named 'gpt_1.json' or 'gemini_1.json'
PREDICTION_DIR = "/Users/apple/StudioProjects/Research Project/without_facilitator/open source models/gemini/gemini_labels"

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

def normalize(text):
    if text is None: return "none"
    return str(text).lower().strip()

def calculate_metrics_set(yt, yp):
    acc = accuracy_score(yt, yp)
    p, r, f1, _ = precision_recall_fscore_support(yt, yp, average='macro', zero_division=0)
    wp, _, wf1, _ = precision_recall_fscore_support(yt, yp, average='weighted', zero_division=0)
    return [acc, p, r, f1, wp, wf1]

results = {"interruption_role": [], "interruption_type": []}

print(f"--- Starting Interruption Processing ---")
print(f"Checking files in: {PREDICTION_DIR}")

# ==========================================
# 2. DATA EXTRACTION
# ==========================================
found_count = 0
for i in range(1, 36):
    orig_path = os.path.join(ORIGINAL_DIR, f"transcript_{i}.json")
    
    # --- CRITICAL FIX: Ensure this matches your actual filename (gpt_i or gemini_i) ---
    pred_path = os.path.join(PREDICTION_DIR, f"gemini_{i}.json") 
    
    if os.path.exists(orig_path) and os.path.exists(pred_path):
        found_count += 1
        with open(orig_path, 'r', encoding='utf-8') as f_o, \
             open(pred_path, 'r', encoding='utf-8') as f_p:
            try:
                data_o = json.load(f_o).get('utterances', [])
                data_p = json.load(f_p).get('utterances', [])
                loop_range = min(len(data_o), len(data_p))
                for idx in range(loop_range):
                    uo, up = data_o[idx], data_p[idx]
                    results["interruption_role"].append((
                        normalize(uo.get('interruption_role', 'none')), 
                        normalize(up.get('interruption_role', 'none'))
                    ))
                    results["interruption_type"].append((
                        normalize(uo.get('interruption_type', 'none')), 
                        normalize(up.get('interruption_type', 'none'))
                    ))
            except Exception as e:
                print(f"❌ Error in File {i}: {e}")

if found_count == 0:
    print("‼️ ERROR: No matching files found. Check if files are named 'gpt_X.json' or 'gemini_X.json'.")

# ==========================================
# 3. METRICS & VISUALIZATION
# ==========================================
for task in ["interruption_role", "interruption_type"]:
    data = results[task]
    if not data: continue

    y_true_all = [pair[0] for pair in data]
    y_pred_all = [pair[1] for pair in data]
    
    # Overall
    overall = calculate_metrics_set(y_true_all, y_pred_all)

    # Detection (Non-None)
    y_true_filt = [pair[0] for pair in data if pair[0] != 'none']
    y_pred_filt = [pair[1] for pair in data if pair[0] != 'none']
    filtered = calculate_metrics_set(y_true_filt, y_pred_filt) if y_true_filt else [0]*6

    # Create Table
    report_df = pd.DataFrame({
        "Metric": ["ACC", "P", "R", "F1", "WP", "WF1"],
        "Overall (All)": [round(x, 4) for x in overall],
        "Detection (Non-None)": [round(x, 4) for x in filtered]
    })

    # Save
    report_df.to_csv(os.path.join(OUTPUT_DIR, f"{task}_dual_performance.csv"), index=False)

    # Matrix
    labels = sorted(list(set(y_true_all + y_pred_all)))
    plt.figure(figsize=(10, 8))
    sns.heatmap(confusion_matrix(y_true_all, y_pred_all, labels=labels), 
                annot=True, fmt='d', cmap='Greens', xticklabels=labels, yticklabels=labels)
    plt.title(f'{task.replace("_", " ").title()} Performance')
    plt.savefig(os.path.join(OUTPUT_DIR, f"{task}_matrix.png"))
    plt.close()

    # Print to Console
    print(f"\n📊 {task.upper()} REPORT")
    print(report_df.to_string(index=False))

print(f"\n✅ All results saved in: {OUTPUT_DIR}")