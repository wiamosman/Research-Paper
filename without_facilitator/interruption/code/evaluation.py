import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import shutil

# ==========================================
# 1. CONFIGURATION (Updated for your Mac Paths)
# ==========================================
# Path to where your JSON predictions are
RESULTS_BASE_DIR = r"/Users/apple/StudioProjects/Research Project/without_facilitator/interruption/Final_ChatTemplate_Results"

# Path where you want the charts and CSVs to be saved
EXPORT_DIR = r"/Users/apple/StudioProjects/Research Project/without_facilitator/interruption/evaluation_results"

if os.path.exists(EXPORT_DIR): 
    shutil.rmtree(EXPORT_DIR)
os.makedirs(EXPORT_DIR, exist_ok=True)

ROLE_LABELS = ['interrupted speaker', 'intervening speaker', 'none']
TYPE_LABELS = ['disruptive intervention', 'cooperative assistance', 'cooperative agreement', 'none']

def normalize(text):
    if text is None: return "none"
    return str(text).lower().strip()

def calculate_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
    wp, _, wf1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
    return [acc, p, r, f1, wp, wf1]

summary_rows = []

# ==========================================
# 2. PROCESSING EACH MODEL
# ==========================================
if not os.path.exists(RESULTS_BASE_DIR):
    print(f"❌ Error: {RESULTS_BASE_DIR} directory not found.")
else:
    model_folders = [f for f in os.listdir(RESULTS_BASE_DIR) if os.path.isdir(os.path.join(RESULTS_BASE_DIR, f))]
    
    for model_name in model_folders:
        model_path = os.path.join(RESULTS_BASE_DIR, model_name)
        file_list = [f for f in os.listdir(model_path) if f.startswith("results_file_") and f.endswith(".json")]
        
        if not file_list:
            print(f"⚠️ Warning: No result files found in {model_path}")
            continue
            
        print(f"--- Evaluating Model: {model_name} ---")
        
        combined_data = []
        for file_name in file_list:
            with open(os.path.join(model_path, file_name), 'r', encoding='utf-8') as f:
                file_content = json.load(f)
                if isinstance(file_content, list):
                    combined_data.extend(file_content)
                elif isinstance(file_content, dict) and 'predictions' in file_content:
                    combined_data.extend(file_content['predictions'])
                else:
                    combined_data.extend(file_content)

        if not combined_data:
            continue

        role_pairs = [(normalize(item.get('gold_role')), normalize(item.get('pred_role'))) for item in combined_data]
        type_pairs = [(normalize(item.get('gold_type')), normalize(item.get('pred_type'))) for item in combined_data]
        
        tasks = {"ROLE": (role_pairs, ROLE_LABELS), "TYPE": (type_pairs, TYPE_LABELS)}

        for task_name, (pairs, labels) in tasks.items():
            for mode in ["OVERALL", "ACTIVE"]:
                if mode == "OVERALL":
                    y_true = [p[0] for p in pairs]
                    y_pred = [p[1] for p in pairs]
                else:
                    y_true = [p[0] for p in pairs if p[0] != 'none']
                    y_pred = [p[1] for p in pairs if p[0] != 'none']
                
                if not y_true: continue
                
                m = calculate_metrics(y_true, y_pred)
                summary_rows.append({
                    "Model": model_name, "Task": task_name, "Mode": mode, "Samples": len(y_true),
                    "ACC": m[0], "P": m[1], "R": m[2], "F1": m[3], "WP": m[4], "WF1": m[5]
                })

                # Confusion Matrix Heatmap
                plt.figure(figsize=(8, 6))
                cm = confusion_matrix(y_true, y_pred, labels=labels)
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
                plt.title(f"{model_name}\n{task_name} Confusion Matrix ({mode})")
                plt.ylabel('Actual Label')
                plt.xlabel('Predicted Label')
                plt.tight_layout()
                plt.savefig(os.path.join(EXPORT_DIR, f"CM_{model_name}_{task_name}_{mode}.png"))
                plt.close()

# ==========================================
# 3. FINAL SUMMARY & CHARTS
# ==========================================
if summary_rows:
    df_final = pd.DataFrame(summary_rows)
    df_final.to_csv(os.path.join(EXPORT_DIR, "master_metrics_report.csv"), index=False)

    for metric in ["ACC", "F1"]:
        plt.figure(figsize=(12, 6))
        sns.barplot(data=df_final[df_final['Mode']=="OVERALL"], x="Model", y=metric, hue="Task", palette="viridis")
        plt.title(f"Model Comparison: Overall {metric}")
        plt.ylim(0, 1.0)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(os.path.join(EXPORT_DIR, f"overall_{metric.lower()}_comparison.png"))
        plt.close()

    print(f"\n✅ EVALUATION COMPLETE. Results saved to: {EXPORT_DIR}")
    print(df_final.to_string(index=False))
else:
    print("❌ No data found to evaluate.")