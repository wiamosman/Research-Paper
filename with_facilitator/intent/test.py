import os
import json
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

def evaluate_and_save(
    base_output_dir="/Users/apple/StudioProjects/Research Project/with_facilitator/intent/intent_results",
    save_dir="/Users/apple/StudioProjects/Research Project/with_facilitator/intent/results",
    filename="intent_results_summary.csv"
):
    summary = []
    os.makedirs(save_dir, exist_ok=True)

    folders = [
        d for d in os.listdir(base_output_dir)
        if os.path.isdir(os.path.join(base_output_dir, d))
    ]

    for folder in folders:
        y_true, y_pred = [], []
        folder_path = os.path.join(base_output_dir, folder)

        for fn in os.listdir(folder_path):
            if fn.endswith(".json"):
                with open(os.path.join(folder_path, fn), "r") as f:
                    data = json.load(f)
                    for u in data.get("utterances", []):
                        y_true.append(u["golden"])
                        y_pred.append(u["predicted"])

        if y_true:
            acc = accuracy_score(y_true, y_pred)
            _, _, f1, _ = precision_recall_fscore_support(
                y_true, y_pred, average="macro", zero_division=0
            )

            summary.append({
                "Model": folder,
                "Accuracy": f"{acc:.4f}",
                "Macro-F1": f"{f1:.4f}"
            })

    df = pd.DataFrame(summary)
    output_path = os.path.join(save_dir, filename)
    df.to_csv(output_path, index=False)

    print("\n### INTENT CLASSIFICATION SUMMARY ###")
    print(df.to_markdown(index=False) if not df.empty else "No results found.")
    print(f"\nSaved to: {output_path}")


if __name__ == "__main__":
    evaluate_and_save()
