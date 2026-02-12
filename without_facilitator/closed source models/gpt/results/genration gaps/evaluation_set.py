import os
import json
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# ==========================================================
# 1. CONFIGURATION
# ==========================================================
ORIGINAL_DIR = "/Users/apple/StudioProjects/Research Project/dataset/labeled_data"
GPT_DIR = "/Users/apple/StudioProjects/Research Project/models/gpt/gpt_labels"

def normalize(text):
    if not text: return "none"
    return str(text).lower().strip().replace("_", " ").replace("-", " ")

y_true, y_pred = [], []

# ==========================================================
# 2. DATA EXTRACTION (FORCED ALIGNMENT)
# ==========================================================
print("--- Processing GGI Results ---")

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
                        y_true.append(normalize(uo.get('generation_gap_indicator', 'none')))
                        y_pred.append(normalize(ug.get('generation_gap_indicator', 'none')))
            except Exception:
                continue

# ==========================================================
# 3. DUAL-MODE EVALUATION
# ==========================================================
def get_metrics(yt, yp):
    acc = accuracy_score(yt, yp)
    p, r, f1, _ = precision_recall_fscore_support(yt, yp, average='macro', zero_division=0)
    wp, _, wf1, _ = precision_recall_fscore_support(yt, yp, average='weighted', zero_division=0)
    return [acc, p, r, f1, wp, wf1]

# Mode A: Overall (Includes 'none')
overall = get_metrics(y_true, y_pred)

# Mode B: Filtered (Excludes 'none' from Ground Truth)
# This reveals the true detection power for actual gaps
y_t_filt = []
y_p_filt = []
for t, p in zip(y_true, y_pred):
    if t != 'none':
        y_t_filt.append(t)
        y_p_filt.append(p)

filtered = get_metrics(y_t_filt, y_p_filt) if y_t_filt else [0]*6

# ==========================================================
# 4. FINAL REPORTING
# ==========================================================
final_comparison = pd.DataFrame({
    "Metric": ["ACC", "P", "R", "F1", "WP", "WF1"],
    "Overall (with None)": overall,
    "Detection (Gaps Only)": filtered
})

# Round for readability
final_comparison = final_comparison.round(4)

print("\n" + "="*60)
print("📊 GGI RESEARCH REPORT: OVERALL VS. DETECTION POWER")
print("="*60)
print(final_comparison.to_string(index=False))
print("-" * 60)
print(f"Total Utterances: {len(y_true)}")
print(f"Actual Gaps Found: {len(y_t_filt)}")

# Export
final_comparison.to_csv("ggi_final_comparison_report.csv", index=False)
print("\n✅ Report saved: ggi_final_comparison_report.csv")