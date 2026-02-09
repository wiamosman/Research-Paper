import os
import json
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support
)

# ==========================================================
# PATHS
# ==========================================================
PREDICTION_DIR = (
    # "/Users/apple/StudioProjects/Research Project/"
    # "without_facilitator/dialogue act/da_results"
    "/Users/apple/StudioProjects/Research Project/with_facilitator/dialogue_act/facilitated_da_results"
)

SAVE_DIR = (
    # "/Users/apple/StudioProjects/Research Project/"
    # "without_facilitator/dialogue act/results"
    "/Users/apple/StudioProjects/Research Project/with_facilitator/dialogue_act/results"
)

os.makedirs(SAVE_DIR, exist_ok=True)

# ==========================================================
# DIALOGUE ACT LABEL SET (MUST MATCH TRAINING)
# ==========================================================
DA_LABELS = [
    'greeting', 'question', 'answer',
    'statement-opinion', 'statement-non-opinion',
    'apology', 'command', 'agreement',
    'disagreement', 'acknowledge',
    'backchannel', 'others'
]

# ==========================================================
# EVALUATION
# ==========================================================
rows = []

model_folders = [
    d for d in os.listdir(PREDICTION_DIR)
    if os.path.isdir(os.path.join(PREDICTION_DIR, d))
]

for model in model_folders:
    y_true, y_pred = [], []
    model_path = os.path.join(PREDICTION_DIR, model)

    for fn in os.listdir(model_path):
        if not fn.endswith(".json"):
            continue

        with open(os.path.join(model_path, fn), "r", encoding="utf-8") as f:
            data = json.load(f)

        for u in data.get("utterances", []):
            gold = u["golden"].replace("_", "-")
            pred = u["predicted"].replace("_", "-")

            if gold in DA_LABELS:
                y_true.append(gold)
                y_pred.append(pred if pred in DA_LABELS else "others")

    if not y_true:
        continue

    acc = accuracy_score(y_true, y_pred)

    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred,
        labels=DA_LABELS,
        average="macro",
        zero_division=0
    )

    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred,
        labels=DA_LABELS,
        average="weighted",
        zero_division=0
    )

    rows.append({
        "Model": model,
        "Accuracy": round(acc, 4),
        "Precision_Macro": round(p_macro, 4),
        "Recall_Macro": round(r_macro, 4),
        "F1_Macro": round(f1_macro, 4),
        "Precision_Weighted": round(p_weighted, 4),
        "Recall_Weighted": round(r_weighted, 4),
        "F1_Weighted": round(f1_weighted, 4),
        "Total_Utterances": len(y_true)
    })

# ==========================================================
# SAVE & DISPLAY
# ==========================================================
df = pd.DataFrame(rows).sort_values("F1_Macro", ascending=False)

out_csv = os.path.join(SAVE_DIR, "dialogue_act_metrics.csv")
df.to_csv(out_csv, index=False)

print("\n### DIALOGUE ACT CLASSIFICATION RESULTS ###\n")
print(df.to_markdown(index=False))
print(f"\n✅ Results saved to:\n{out_csv}")
