import os
import json
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# ==========================================
# 1. CONFIGURATION
# ==========================================
ORIGINAL_DIR = "/Users/apple/StudioProjects/Research Project/dataset/labeled_data"
GPT_DIR = "/Users/apple/StudioProjects/Research Project/models/gpt/gpt_labels"

def normalize(text):
    if text is None: return "none"
    return str(text).lower().strip()

# Helper to calculate the full suite of metrics
def calculate_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
    wp, _, wf1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
    return [acc, p, r, f1, wp, wf1]

results = {"interruption_role": [], "interruption_type": []}

print("--- Starting Dual-Mode Interruption Processing ---")

# ==========================================
# 2. DATA EXTRACTION
# ==========================================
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
                    if isinstance(uo, dict) and isinstance(ug, dict):
                        results["interruption_role"].append((normalize(uo.get('interruption_role', 'none')), normalize(ug.get('interruption_role', 'none'))))
                        results["interruption_type"].append((normalize(uo.get('interruption_type', 'none')), normalize(ug.get('interruption_type', 'none'))))
            except Exception as e:
                print(f"❌ Error in File {i}: {e}")

# ==========================================
# 3. METRICS CALCULATION (OVERALL VS NON-NONE)
# ==========================================
summary_rows = []

for task in ["interruption_role", "interruption_type"]:
    pairs = results[task]
    if not pairs: continue

    # Mode A: Overall
    y_true_all = [p[0] for p in pairs]
    y_pred_all = [p[1] for p in pairs]
    overall = calculate_metrics(y_true_all, y_pred_all)
    
    summary_rows.append({
        "Task": task.upper(),
        "Mode": "OVERALL",
        "Samples": len(y_true_all),
        "ACC": round(overall[0], 4),
        "P": round(overall[1], 4),
        "R": round(overall[2], 4),
        "F1": round(overall[3], 4),
        "WP": round(overall[4], 4),
        "WF1": round(overall[5], 4)
    })

    # Mode B: Non-None (Filtered)
    y_true_filt = [p[0] for p in pairs if p[0] != 'none']
    y_pred_filt = [p[1] for p in pairs if p[0] != 'none']
    
    if y_true_filt:
        filtered = calculate_metrics(y_true_filt, y_pred_filt)
        summary_rows.append({
            "Task": task.upper(),
            "Mode": "NON-NONE ONLY",
            "Samples": len(y_true_filt),
            "ACC": round(filtered[0], 4),
            "P": round(filtered[1], 4),
            "R": round(filtered[2], 4),
            "F1": round(filtered[3], 4),
            "WP": round(filtered[4], 4),
            "WF1": round(filtered[5], 4)
        })

# ==========================================
# 4. EXPORT & DISPLAY
# ==========================================
df_final = pd.DataFrame(summary_rows)
df_final.to_csv("interruption_dual_mode_performance.csv", index=False)

print("\n" + "="*90)
print("📊 INTERRUPTION PERFORMANCE: OVERALL VS. ACTIVE DETECTION")
print("="*90)
print(df_final.to_string(index=False))
print("\n✅ Final Report saved to: interruption_dual_mode_performance.csv")