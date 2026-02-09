import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from google.colab import files

# ==========================================
# 1. CONFIGURATION
# ==========================================
# This matches your folder name from the screenshot
PRED_ROOT = "intent_predictions" 

def normalize_intent(text):
    if not text: return "none"
    text = str(text).lower().strip().replace("_", " ").replace("-", " ")
    # Standardization for Intent
    if text == "apologise": return "apologize"
    return text

# ==========================================
# 2. DATA AGGREGATION & METRICS
# ==========================================
overall_metrics = []

if not os.path.exists(PRED_ROOT):
    print(f"❌ Error: Root folder '{PRED_ROOT}' not found. Please check the path.")
else:
    model_folders = sorted([f for f in os.listdir(PRED_ROOT) if os.path.isdir(os.path.join(PRED_ROOT, f))])

    for folder in model_folders:
        y_true, y_pred = [], []
        folder_path = os.path.join(PRED_ROOT, folder)
        
        # Load all result files (results_file_1.json, etc.)
        result_files = [f for f in os.listdir(folder_path) if f.startswith("results_file_")]
        
        for f_name in result_files:
            with open(os.path.join(folder_path, f_name), 'r', encoding='utf-8') as f:
                data = json.load(f)
                for u in data['utterances']:
                    # Use keys specific to your Intent JSONs
                    gold = normalize_intent(u.get('golden_intent', 'none'))
                    pred = normalize_intent(u.get('predicted_intent', 'none'))
                    y_true.append(gold)
                    y_pred.append(pred)

        if y_true:
            # Calculate all 6 requested metrics
            acc = accuracy_score(y_true, y_pred)
            # Macro metrics (P, R, F1)
            mp, mr, mf1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
            # Weighted metrics (WP, WF1)
            wp, _, wf1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
            
            overall_metrics.append({
                "Model": folder.replace("_", " "),
                "ACC": acc,
                "P": mp,
                "R": mr,
                "F1": mf1,
                "WP": wp,
                "WF1": wf1
            })

            # --- Visual: Confusion Matrix per Model (Same style as Emotion) ---
            unique_labels = sorted(list(set(y_true + y_pred)))
            cm = confusion_matrix(y_true, y_pred, labels=unique_labels)
            
            plt.figure(figsize=(14, 12))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                        xticklabels=unique_labels, yticklabels=unique_labels)
            plt.title(f"Intent Confusion Matrix: {folder}")
            plt.ylabel('Actual (Golden)')
            plt.xlabel('Predicted')
            plt.tight_layout()
            plt.savefig(f"cm_intent_{folder}.png")
            plt.close()

    # ==========================================
    # 3. SUMMARY VISUALIZATION & EXPORT
    # ==========================================
    if overall_metrics:
        df_metrics = pd.DataFrame(overall_metrics)

        # --- Visual: Overall Performance Comparison (Same style as Emotion) ---
        plt.figure(figsize=(14, 7))
        ax = df_metrics.plot(x="Model", y=["ACC", "F1", "WF1"], kind="bar", figsize=(14,7), 
                             color=['#3498db', '#e74c3c', '#2ecc71'], edgecolor='black')
        plt.ylim(0, 1.05)
        plt.title("Intent Benchmark: ACC vs Macro-F1 vs Weighted-F1", fontsize=16)
        plt.ylabel("Score")
        plt.grid(axis='y', linestyle='--', alpha=0.4)
        plt.legend(loc='upper right')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig("intent_benchmark_comparison.png")
        plt.show()

        # --- Final Save and Download ---
        csv_name = "intent_final_evaluation_metrics.csv"
        df_metrics.to_csv(csv_name, index=False)
        
        print("\n### INTENT EVALUATION SUMMARY ###")
        print(df_metrics.to_string(index=False))

        # Trigger downloads
        files.download(csv_name)
        files.download("intent_benchmark_comparison.png")
        for folder in model_folders:
            cm_file = f"cm_intent_{folder}.png"
            if os.path.exists(cm_file):
                files.download(cm_file)
    else:
        print("❌ No data found to evaluate. Check if JSON files exist in 'intent_predictions' subfolders.")