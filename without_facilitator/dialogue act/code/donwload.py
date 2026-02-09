# ==============================================================
# DIALOGUE ACT EVALUATION & VISUALIZATION (UPDATED FOR 35 FILES)
# ==============================================================

import os, json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from google.colab import files

# Must match the directory names created in your prediction script
PRED_ROOT = "da_prediction_results"
DA_LABELS = [
    'greeting', 'question', 'answer', 'statement-opinion', 'statement-non-opinion',
    'apology', 'command', 'agreement', 'disagreement', 'acknowledge', 'backchannel', 'others'
]

def normalize(l):
    # Fixes the underscore/dash mismatch between golden and predicted
    return str(l).strip().lower().replace("_", "-").replace(" ", "-")

overall_metrics = []
per_da_f1 = {}

# Check if directory exists
if not os.path.exists(PRED_ROOT):
    print(f"❌ Error: {PRED_ROOT} not found. Run the prediction script first.")
else:
    folders = sorted([f for f in os.listdir(PRED_ROOT) if os.path.isdir(os.path.join(PRED_ROOT, f))])

    for folder in folders:
        y_true, y_pred = [], []
        m_path = os.path.join(PRED_ROOT, folder)

        # UPDATED: Target filenames matching the prediction script (1 to 35)
        target_files = [f"prediction_transcript_{i}.json" for i in range(1, 36)]

        for fn in target_files:
            p_path = os.path.join(m_path, fn)
            if os.path.exists(p_path):
                with open(p_path, 'r', encoding='utf-8') as p:
                    data = json.load(p)
                    for u in data.get("utterances", []):
                        # Normalize both to ensure consistency
                        true_label = normalize(u.get("golden", "others"))
                        pred_label = normalize(u.get("predicted", "others"))

                        # Only evaluate if the ground truth is in our authorized list
                        if true_label in DA_LABELS:
                            y_true.append(true_label)
                            y_pred.append(pred_label)

        if y_true:
            acc = accuracy_score(y_true, y_pred)
            p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)

            display_name = folder.replace("_", " ")
            overall_metrics.append({
                "Model": display_name,
                "Accuracy": acc,
                "Precision": p,
                "Recall": r,
                "F1": f1
            })

            # Calculate per-class F1
            f1_scores = precision_recall_fscore_support(
                y_true, y_pred, labels=DA_LABELS, average=None, zero_division=0
            )[2]
            per_da_f1[display_name] = f1_scores

    # --- VISUALIZATION ---
    if overall_metrics:
        df_metrics = pd.DataFrame(overall_metrics)
        df_metrics.to_csv("da_metrics.csv", index=False)

        # 1. Bar Plot for Overall Metrics
        plt.figure(figsize=(12, 6))
        df_plot = df_metrics.melt(id_vars="Model", var_name="Metric", value_name="Score")
        sns.barplot(data=df_plot, x="Model", y="Score", hue="Metric", palette="viridis")
        plt.ylim(0, 1.1)
        plt.title("Dialogue Act Classification: Overall Performance (35 Files)")
        plt.xticks(rotation=15)
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.tight_layout()
        plt.savefig("da_overall.png")
        plt.show()

        # 2. Heatmap for Per-DA F1 Scores
        df_heatmap = pd.DataFrame(per_da_f1, index=DA_LABELS)
        plt.figure(figsize=(14, 8))
        sns.heatmap(df_heatmap, annot=True, fmt=".2f", cmap="YlGnBu", linewidths=.5)
        plt.title("F1 Score per Dialogue Act Category")
        plt.tight_layout()
        plt.savefig("da_heatmap.png")
        plt.show()

        # Download results
        for f in ["da_metrics.csv", "da_overall.png", "da_heatmap.png"]:
            if os.path.exists(f):
                files.download(f)
    else:
        print("❌ No data processed. Check if prediction_transcript_X.json files exist.")