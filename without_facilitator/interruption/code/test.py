import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

# =====================================================
# 1. PATHS
# =====================================================
RESULTS_BASE_DIR = (
   # "/Users/apple/StudioProjects/Research Project/with_facilitator/interruption/Facilitated_Interruption_Results"
    "/Users/apple/StudioProjects/Research Project/without_facilitator/interruption/Final_ChatTemplate_Results"
  
)
EXPORT_DIR = (
  #  "/Users/apple/StudioProjects/Research Project/with_facilitator/interruption/test_new/Evaluation_Results/with"
   "/Users/apple/StudioProjects/Research Project/with_facilitator/interruption/test_new/Evaluation_Results/without"

)
os.makedirs(EXPORT_DIR, exist_ok=True)

# =====================================================
# 2. LABELS
# =====================================================
ROLE_LABELS = ['interrupted speaker', 'intervening speaker', 'none']
TYPE_LABELS = ['disruptive intervention', 'cooperative assistance', 'cooperative agreement', 'none']

# =====================================================
# 3. HELPER FUNCTIONS
# =====================================================
def normalize(x):
    return str(x).lower().strip() if x is not None else "none"

def compute_metrics(y_true, y_pred, labels):
    """
    Compute all six metrics.
    Returns a dict with ACC, Macro P/R/F1, Weighted P/F1
    """
    acc = accuracy_score(y_true, y_pred)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average='macro', zero_division=0
    )
    weighted_p, _, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average='weighted', zero_division=0
    )
    return {
        'ACC': acc,
        'P': macro_p,
        'R': macro_r,
        'F1': macro_f1,
        'WP': weighted_p,
        'WF1': weighted_f1
    }

def plot_cm(y_true, y_pred, labels, model_name, task_name, export_dir):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d",
                xticklabels=labels, yticklabels=labels,
                cmap="Blues")
    plt.title(f"{model_name} | {task_name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Gold")
    plt.tight_layout()
    plt.savefig(os.path.join(export_dir, f"{model_name}_{task_name}_CM.png"))
    plt.close()

# =====================================================
# 4. PROCESS MODELS
# =====================================================
model_folders = [
    d for d in os.listdir(RESULTS_BASE_DIR)
    if os.path.isdir(os.path.join(RESULTS_BASE_DIR, d))
]

summary_rows = []

for model in model_folders:
    model_path = os.path.join(RESULTS_BASE_DIR, model)
    json_files = [f for f in os.listdir(model_path) if f.endswith(".json")]

    print(f"\n➡️ {model}")
    all_rows = []
    for jf in json_files:
        with open(os.path.join(model_path, jf), "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                all_rows.extend(data)

    print(f"   Total utterances: {len(all_rows)}")

    # ---------------- ROLE TASK ----------------
    y_true_role = [normalize(x["gold_role"]) for x in all_rows]
    y_pred_role = [normalize(x["pred_role"]) for x in all_rows]
    metrics_role = compute_metrics(y_true_role, y_pred_role, ROLE_LABELS)
    summary_rows.append({
        'Model': model,
        'Task': 'ROLE',
        'Eval': 'ALL',
        **metrics_role,
        'Samples': len(y_true_role)
    })
    plot_cm(y_true_role, y_pred_role, ROLE_LABELS, model, 'ROLE', EXPORT_DIR)

    # ---------------- TYPE TASK ----------------
    y_true_type = [normalize(x["gold_type"]) for x in all_rows]
    y_pred_type = [normalize(x["pred_type"]) for x in all_rows]
    metrics_type = compute_metrics(y_true_type, y_pred_type, TYPE_LABELS)
    summary_rows.append({
        'Model': model,
        'Task': 'TYPE',
        'Eval': 'ALL',
        **metrics_type,
        'Samples': len(y_true_type)
    })
    plot_cm(y_true_type, y_pred_type, TYPE_LABELS, model, 'TYPE', EXPORT_DIR)

# =====================================================
# 5. EXPORT RESULTS
# =====================================================
df = pd.DataFrame(summary_rows)
df.to_csv(os.path.join(EXPORT_DIR, "full_metrics_all_classes.csv"), index=False)
print("\n✅ EVALUATION COMPLETE")
print(df)
