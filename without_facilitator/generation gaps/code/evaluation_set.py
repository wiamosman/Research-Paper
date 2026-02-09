import os
import json
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from google.colab import files

# ==========================================================
# 1. CONFIGURATION & GGI LABELS
# ==========================================================
BASE_RESULTS_DIR = "prediction_ggi"
GGI_LABELS = ['slang mismatch', 'perceived disrespect', 'stereotyped expectation', 
              'ignored input', 'method divergence', 'digital disparity', 'none']

def normalize(text):
    if not text: return "none"
    text = str(text).lower().strip().replace("_", " ")
    # Search for the label in the text in case model returned a sentence
    for label in GGI_LABELS:
        if label in text:
            return label
    return "none"

def calculate_metrics(yt, yp):
    acc = accuracy_score(yt, yp)
    p, r, f1, _ = precision_recall_fscore_support(yt, yp, average='macro', zero_division=0)
    wp, _, wf1, _ = precision_recall_fscore_support(yt, yp, average='weighted', zero_division=0)
    return [acc, p, r, f1, wp, wf1]

# ==========================================================
# 2. PROCESSING & DEBUGGING
# ==========================================================
summary_data = []

if os.path.exists(BASE_RESULTS_DIR):
    model_folders = [d for d in os.listdir(BASE_RESULTS_DIR) if os.path.isdir(os.path.join(BASE_RESULTS_DIR, d))]

    for model in model_folders:
        y_true, y_pred = [], []
        model_path = os.path.join(BASE_RESULTS_DIR, model)
        files_list = [f for f in os.listdir(model_path) if f.startswith("results_file_")]

        for fn in files_list:
            with open(os.path.join(model_path, fn), 'r') as f:
                data = json.load(f)
                for u in data.get('utterances', []):
                    y_true.append(normalize(u.get('gold_label', 'none')))
                    y_pred.append(normalize(u.get('predicted_label', 'none')))

        if y_true:
            # --- MODE 1: OVERALL ---
            ov = calculate_metrics(y_true, y_pred)

            # --- MODE 2: NON-NONE (Detection) ---
            y_t_gap = [t for t, p in zip(y_true, y_pred) if t != 'none']
            y_p_gap = [p for t, p in zip(y_true, y_pred) if t != 'none']
            
            # DEBUG: Check if Llama is actually predicting anything other than 'none'
            unique_preds = set(y_p_gap)
            gap = calculate_metrics(y_t_gap, y_p_gap) if y_t_gap else [0]*6

            summary_data.append({
                "Model Name": model,
                "Samples": len(y_true),
                "Gaps Found": len(y_t_gap),
                "Diverse Preds": len(unique_preds), # How many different labels did it use?
                "[OVERALL] ACC": ov[0],
                "[OVERALL] F1": ov[3],
                "[NON-NONE] ACC": gap[0],
                "[NON-NONE] F1": gap[3],
                "[NON-NONE] WF1": gap[5]
            })

# ==========================================================
# 3. REPORTING
# ==========================================================
if summary_data:
    df = pd.DataFrame(summary_data).round(4)
    df = df.sort_values(by="[NON-NONE] F1", ascending=False)

    print("\n" + "="*110)
    print("GGI RESEARCH REPORT: OVERALL vs. NON-NONE DETECTION")
    print("-" * 110)
    print(df.to_string(index=False))
    print("="*110)
    
    # Logic to explain the Zero
    llama_row = df[df['Model Name'].str.contains('Llama', case=False)]
    if not llama_row.empty and llama_row['[NON-NONE] ACC'].iloc[0] == 0:
        print("💡 ANALYSIS: Llama models show 0.0 in NON-NONE because they predicted 'none' for ALL actual gap instances.")
        print("   This is a common issue called 'Majority Class Bias' in smaller Instruct models.")
    
    df.to_csv("ggi_final_verification_report.csv", index=False)
    files.download("ggi_final_verification_report.csv")