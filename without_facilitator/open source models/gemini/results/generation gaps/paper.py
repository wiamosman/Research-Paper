import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

# ==========================================================
# 1. CONFIGURATION & PATHS
# ==========================================================
RESULT_DIR = "/Users/apple/StudioProjects/Research Project/without_facilitator/generation gaps/GGI_Final_Results"
SAVE_DIR = "/Users/apple/StudioProjects/Research Project/comparison/confusion_matrix"
os.makedirs(SAVE_DIR, exist_ok=True)

VALID_LABELS = [
    'slang mismatch', 'perceived disrespect', 'stereotyped expectation',
    'ignored input', 'method divergence', 'digital disparity', 'none'
]

# ==========================================================
# 2. LOAD ALL RESULTS FROM FOLDERS
# ==========================================================
all_models = {}
for model_folder in sorted(os.listdir(RESULT_DIR)):
    model_path = os.path.join(RESULT_DIR, model_folder)
    if os.path.isdir(model_path):
        all_preds, all_golds = [], []
        for file in os.listdir(model_path):
            if file.endswith('.json'):
                with open(os.path.join(model_path, file), 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    for u in data['utterances']:
                        all_preds.append(u['predicted_label'])
                        all_golds.append(u['gold_label'])
        all_models[model_folder] = (all_golds, all_preds)

# ==========================================================
# 3. METRIC FUNCTIONS
# ==========================================================
def evaluate_metrics(golds, preds, labels=VALID_LABELS):
    acc = accuracy_score(golds, preds)
    P_macro, R_macro, F1_macro, _ = precision_recall_fscore_support(
        golds, preds, labels=labels, average='macro', zero_division=0
    )
    P_weighted, _, F1_weighted, _ = precision_recall_fscore_support(
        golds, preds, labels=labels, average='weighted', zero_division=0
    )
    return {"ACC": acc, "P": P_macro, "R": R_macro, "F1": F1_macro, "WP": P_weighted, "WF1": F1_weighted}

# ==========================================================
# 4. CALCULATE & SAVE METRICS + CONFUSION MATRICES
# ==========================================================
metrics_list = []

for model_name, (golds, preds) in all_models.items():
    metrics = evaluate_metrics(golds, preds)
    metrics["Model"] = model_name

    # Remove double-none for secondary evaluation
    golds_ndn, preds_ndn = [], []
    for g, p in zip(golds, preds):
        if not (g == 'none' and p == 'none'):
            golds_ndn.append(g)
            preds_ndn.append(p)

    if golds_ndn:
        ndn_results = evaluate_metrics(golds_ndn, preds_ndn)
        for key in ["ACC", "P", "R", "F1", "WP", "WF1"]:
            metrics[f"NDN_{key}"] = ndn_results[key]

    metrics_list.append(metrics)

    # --- GENERATE CONFUSION MATRIX WITHOUT Y-AXIS LABELS ---
    if golds_ndn:
        plt.figure(figsize=(16, 12))
        cm = confusion_matrix(golds_ndn, preds_ndn, labels=VALID_LABELS)
        ax = sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=VALID_LABELS, yticklabels=VALID_LABELS,
            annot_kws={"size": 22}
        )

        plt.title(f'{model_name}', fontsize=32, fontweight='normal', pad=25)
        plt.ylabel('')
        plt.xlabel('Predicted Label')
        
        # HIDE Y-AXIS LABELS ONLY
        ax.set_yticklabels([])  # <-- this hides Y-axis labels

        # Font settings
        plt.xticks(rotation=45, ha='right', fontsize=30)
        plt.yticks(fontsize=28)
        
        plt.tight_layout()
        plt.savefig(os.path.join(SAVE_DIR, f"cm_ndn_no_y_{model_name}.png"), dpi=300)
        plt.close()

# --- SAVE METRICS CSV ---
df_metrics = pd.DataFrame(metrics_list)
save_path = os.path.join(SAVE_DIR, "evaluation_summary_with_ndn.csv")
df_metrics.to_csv(save_path, index=False)

print(f"✅ Processed {len(all_models)} models. Plots saved in {SAVE_DIR}")
