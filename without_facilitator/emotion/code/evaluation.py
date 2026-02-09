import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from google.colab import files

# ==========================================
# 1. CONFIGURATION (Matches your updated script)
# ==========================================
PRED_ROOT = "emotion_prediction_results" 
EMOTION_LABELS = [
    'neutral', 'surprise', 'fear', 'sadness', 'joy', 'anger', 
    'disgust', 'angry', 'happy', 'sad', 'frustrated', 'excited'
]

# ==========================================
# 2. DATA AGGREGATION
# ==========================================
overall_metrics = []

if not os.path.exists(PRED_ROOT):
    print(f"❌ Error: {PRED_ROOT} directory not found.")
else:
    model_folders = sorted([f for f in os.listdir(PRED_ROOT) if os.path.isdir(os.path.join(PRED_ROOT, f))])

    for folder in model_folders:
        y_true, y_pred = [], []
        folder_path = os.path.join(PRED_ROOT, folder)
        
        # CHANGED: Target files matching "prediction_transcript_X.json" (Files 1-35)
        result_files = [f for f in os.listdir(folder_path) if f.startswith("prediction_transcript_")]
        
        for f_name in result_files:
            with open(os.path.join(folder_path, f_name), 'r', encoding='utf-8') as f:
                data = json.load(f)
                for u in data['utterances']:
                    # Normalize labels to ensure clean comparison
                    true_label = str(u['golden']).strip().lower()
                    pred_label = str(u['predicted']).strip().lower()

                    if true_label in EMOTION_LABELS:
                        y_true.append(true_label)
                        y_pred.append(pred_label)

        if y_true:
            # Calculate Core Metrics
            acc = accuracy_score(y_true, y_pred)
            p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
            
            overall_metrics.append({
                "Model": folder.replace("_", " "),
                "Accuracy": acc,
                "Precision": p,
                "Recall": r,
                "Macro-F1": f1
            })

            # --- Visual: Confusion Matrix per Model ---
            cm = confusion_matrix(y_true, y_pred, labels=EMOTION_LABELS)
            plt.figure(figsize=(12, 10))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                        xticklabels=EMOTION_LABELS, yticklabels=EMOTION_LABELS)
            plt.title(f"Confusion Matrix: {folder}")
            plt.ylabel('Actual Label')
            plt.xlabel('Predicted Label')
            plt.tight_layout()
            plt.savefig(f"confusion_matrix_{folder}.png")
            plt.show()

# ==========================================
# 3. SUMMARY VISUALIZATION & EXPORT
# ==========================================
if overall_metrics:
    df_metrics = pd.DataFrame(overall_metrics)

    # --- Visual: Overall Performance Comparison ---
    df_melted = df_metrics.melt(id_vars="Model", value_vars=["Accuracy", "Macro-F1"])
    plt.figure(figsize=(14, 6))
    sns.barplot(data=df_melted, x="Model", y="value", hue="variable", palette="magma")
    plt.ylim(0, 1.05)
    plt.title("Emotion Model Comparison: Accuracy vs Macro-F1 (35 Files)", fontsize=16)
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig("benchmark_comparison.png")
    plt.show()

    # --- Final Save and Download ---
    df_metrics.to_csv("final_evaluation_metrics.csv", index=False)
    print("\n### FINAL EVALUATION SUMMARY ###")
    print(df_metrics.to_markdown(index=False))

    # Trigger file downloads in Colab
    for file_to_download in ["final_evaluation_metrics.csv", "benchmark_comparison.png"]:
        if os.path.exists(file_to_download):
            files.download(file_to_download)

    # Download all confusion matrices
    for folder in model_folders:
        cm_file = f"confusion_matrix_{folder}.png"
        if os.path.exists(cm_file):
            files.download(cm_file)
else:
    print("❌ No data was found to evaluate. Please check your file paths.")