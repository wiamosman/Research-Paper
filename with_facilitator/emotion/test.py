import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

# ===========================
# CONFIGURATION
# ===========================
BASE_OUTPUT_DIR ="/Users/apple/StudioProjects/Research Project/with_facilitator/emotion/full_facilitator_results"
SAVE_DIR = "/Users/apple/StudioProjects/Research Project/with_facilitator/emotion/results"
CSV_FILENAME = "emotion_results_summary.csv"

EMOTION_LABELS = [
    'neutral', 'surprise', 'fear', 'sadness', 'joy', 'anger',
    'disgust', 'angry', 'happy', 'sad', 'frustrated', 'excited'
]

os.makedirs(SAVE_DIR, exist_ok=True)

# ===========================
# FUNCTION TO EVALUATE AND SAVE
# ===========================
def evaluate_emotions(base_dir=BASE_OUTPUT_DIR, save_dir=SAVE_DIR, filename=CSV_FILENAME):
    summary = []

    # Get model folders
    model_folders = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]

    for folder in model_folders:
        y_true, y_pred = [], []
        folder_path = os.path.join(base_dir, folder)

        # JSON files starting with prediction_transcript_ (adjust if needed)
        result_files = [f for f in os.listdir(folder_path) if f.endswith(".json")]

        for f_name in result_files:
            with open(os.path.join(folder_path, f_name), "r", encoding="utf-8") as f:
                data = json.load(f)
                for u in data.get("utterances", []):
                    true_label = str(u.get("golden", "")).strip().lower()
                    pred_label = str(u.get("predicted", "")).strip().lower()
                    if true_label in EMOTION_LABELS:
                        y_true.append(true_label)
                        y_pred.append(pred_label)

        if y_true:
            acc = accuracy_score(y_true, y_pred)
            p, r, f1, _ = precision_recall_fscore_support(
                y_true, y_pred, average="macro", zero_division=0
            )

            summary.append({
                "Model": folder,
                "Accuracy": round(acc, 4),
                "Precision": round(p, 4),
                "Recall": round(r, 4),
                "Macro-F1": round(f1, 4)
            })

            # Save confusion matrix
            cm = confusion_matrix(y_true, y_pred, labels=EMOTION_LABELS)
            plt.figure(figsize=(12, 10))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                        xticklabels=EMOTION_LABELS, yticklabels=EMOTION_LABELS)
            plt.title(f"Confusion Matrix: {folder}")
            plt.ylabel("Actual Label")
            plt.xlabel("Predicted Label")
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, f"confusion_matrix_{folder}.png"))
            plt.close()

    # Save summary CSV
    if summary:
        df = pd.DataFrame(summary)
        output_path = os.path.join(save_dir, filename)
        df.to_csv(output_path, index=False)
        print("\n### EMOTION CLASSIFICATION SUMMARY ###")
        print(df.to_markdown(index=False))
        print(f"\nSaved summary CSV and confusion matrices to: {save_dir}")
    else:
        print("❌ No data found for evaluation. Check your folder paths or file formats.")

# ===========================
# RUN
# ===========================
if __name__ == "__main__":
    evaluate_emotions()
