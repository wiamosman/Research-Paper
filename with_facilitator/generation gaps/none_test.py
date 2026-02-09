import os
import json
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# ==============================
# 1. CONFIGURE PATHS
# ==============================
RESULT_DIR ="/Users/apple/StudioProjects/Research Project/with_facilitator/generation gaps/GGI_Linguist_Context_Results"
#"/Users/apple/StudioProjects/Research Project/without_facilitator/generation gaps/GGI_Final_Results"
SAVE_DIR ="/Users/apple/StudioProjects/Research Project/tesssst/without"
os.makedirs(SAVE_DIR, exist_ok=True)

# Define full list and the subset excluding 'none'
VALID_LABELS = [
    'slang mismatch', 'perceived disrespect', 'stereotyped expectation',
    'ignored input', 'method divergence', 'digital disparity', 'none'
]
LABELS_WITHOUT_NONE = [l for l in VALID_LABELS if l != 'none']

# ==============================
# 2. LOAD ALL RESULTS
# ==============================
all_models = {}
for model_folder in os.listdir(RESULT_DIR):
    model_path = os.path.join(RESULT_DIR, model_folder)
    if os.path.isdir(model_path):
        all_preds = []
        all_golds = []
        for file in os.listdir(model_path):
            if file.endswith('.json'):
                with open(os.path.join(model_path, file), 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    for u in data['utterances']:
                        all_preds.append(u['predicted_label'])
                        all_golds.append(u['gold_label'])
        all_models[model_folder] = (all_golds, all_preds)

# ==============================
# 3. EVALUATE METRICS (Excluding 'none')
# ==============================
def evaluate_metrics(golds, preds, labels_to_eval):
    # Filter the data: Only keep instances where the gold label is in our target labels
    # This ensures Accuracy matches the P/R/F1 context
    filtered_data = [(g, p) for g, p in zip(golds, preds) if g in labels_to_eval]
    
    if not filtered_data:
        return {k: 0 for k in ["ACC", "P", "R", "F1", "WP", "WF1"]}
    
    f_golds, f_preds = zip(*filtered_data)
    
    # Calculate Accuracy
    acc = accuracy_score(f_golds, f_preds)
    
    # Calculate Macro Metrics
    P_macro, R_macro, F1_macro, _ = precision_recall_fscore_support(
        f_golds, f_preds, labels=labels_to_eval, average='macro', zero_division=0
    )
    
    # Calculate Weighted Metrics
    P_weighted, _, F1_weighted, _ = precision_recall_fscore_support(
        f_golds, f_preds, labels=labels_to_eval, average='weighted', zero_division=0
    )
    
    return {
        "ACC": acc,
        "P": P_macro,
        "R": R_macro,
        "F1": F1_macro,
        "WP": P_weighted,
        "WF1": F1_weighted
    }

# ==============================
# 4. CALCULATE & SAVE
# ==============================
metrics_list = []
for model_name, (golds, preds) in all_models.items():
    # Call the evaluation using the list WITHOUT 'none'
    metrics = evaluate_metrics(golds, preds, labels_to_eval=LABELS_WITHOUT_NONE)
    metrics["Model"] = model_name
    metrics_list.append(metrics)

df_metrics = pd.DataFrame(metrics_list)
df_metrics = df_metrics[["Model", "ACC", "P", "R", "F1", "WP", "WF1"]]

# Save results to new folder
save_path = os.path.join(SAVE_DIR, "evaluation_summary_no_none.csv")
df_metrics.to_csv(save_path, index=False)

print(f"✅ Evaluation complete (Excluding 'none')! Results saved at:\n{save_path}")
print(df_metrics)