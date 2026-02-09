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
PREDICTION_DIR = "/Users/apple/StudioProjects/Research Project/with_facilitator/intent/facilitated_intent_results"#"/Users/apple/StudioProjects/Research Project/without_facilitator/intent/intent_results"
SAVE_DIR = "/Users/apple/StudioProjects/Research Project/with_facilitator/intent/results"#"/Users/apple/StudioProjects/Research Project/without_facilitator/intent/results"

os.makedirs(SAVE_DIR, exist_ok=True)

# ==========================================================
# EVALUATION
# ==========================================================
results = []

model_folders = [
    d for d in os.listdir(PREDICTION_DIR)
    if os.path.isdir(os.path.join(PREDICTION_DIR, d))
]

for model_name in model_folders:
    y_true, y_pred = [], []
    model_path = os.path.join(PREDICTION_DIR, model_name)

    for file in os.listdir(model_path):
        if not file.endswith(".json"):
            continue

        with open(os.path.join(model_path, file), "r", encoding="utf-8") as f:
            data = json.load(f)

        for utt in data.get("utterances", []):
            y_true.append(utt["golden"])
            y_pred.append(utt["predicted"])

    if not y_true:
        continue

    acc = accuracy_score(y_true, y_pred)

    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )

    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    results.append({
        "Model": model_name,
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
# SAVE RESULTS
# ==========================================================
df = pd.DataFrame(results).sort_values("F1_Macro", ascending=False)

csv_path = os.path.join(SAVE_DIR, "intent_classification_metrics.csv")
df.to_csv(csv_path, index=False)

print("\n### INTENT CLASSIFICATION RESULTS ###")
print(df.to_markdown(index=False))
print(f"\n✅ Saved to: {csv_path}")
