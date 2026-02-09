import torch
import json
import os
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from tqdm.auto import tqdm
import re
import gc
import shutil
import traceback
from google.colab import files, userdata
from huggingface_hub import login

# ==========================================================
### 1. SETUP & AUTHENTICATION ###
# ==========================================================
try:
    hf_token = userdata.get('HF_TOKEN')
    if hf_token:
        login(token=hf_token)
        print("✅ Authenticated with Hugging Face.")
except Exception as e:
    print(f"⚠️ HF Login skipped: {e}")

# ==========================================================
### 2. RESEARCH-OPTIMIZED CONFIGURATION ###
# ==========================================================
DA_LABELS_RAW = [
    'greeting', 'question', 'answer', 'statement-opinion', 'statement-non-opinion',
    'apology', 'command', 'agreement', 'disagreement', 'acknowledge', 'backchannel', 'others'
]
DA_LABELS_LIST = [label.strip().lower() for label in DA_LABELS_RAW]
DA_LABELS_CSV = ', '.join(DA_LABELS_LIST)

FEW_SHOT_SYSTEM_PROMPT = f"""You are an expert dialogue act classifier.
Your task is to classify the 'Target' utterance based on the 'History'.

AUTHORIZED LABELS: [{DA_LABELS_CSV}]

DEFINITIONS & EXAMPLES:
- greeting: Opening a conversation. (e.g., "Hello!", "Hey Grandpa!")
- question: Any inquiry or request for information. (e.g., "What are we baking?", "Do you have the eggs?")
- answer: A direct response to a previous question. (e.g., "We are making cookies.", "Yes, I have them.")
- statement-opinion: Subjective judgments, beliefs, or feelings. (e.g., "I think this is fun.", "That sounds like a great idea!")
- statement-non-opinion: Objective facts, status updates, or descriptions of current actions. (e.g., "I am adding the flour now.", "The oven is preheated.")
- apology: Expressing regret or correcting your own error. (e.g., "Sorry, I meant three eggs.", "My apologies for the mix-up.")
- command: A direct instruction or order. (e.g., "Pour the milk.", "Pass me the bowl.")
- agreement: Confirming or accepting a suggestion/statement. (e.g., "Exactly.", "I agree.", "Yes, let's do that.")
- disagreement: Rejecting a suggestion or correcting a statement. (e.g., "I don't think so.", "No, that's wrong.")
- acknowledge: Showing you understood without necessarily agreeing. (e.g., "Okay.", "I see.", "Got it.")
- backchannel: Signals showing you are listening. (e.g., "Uh-huh.", "Mhm.")
- others: Filler or non-verbal sounds. (e.g., "[Laughs]", "Hmm...")

RULES:
1. Respond with ONLY the label name. No explanation.
2. If the Target describes an action being taken (e.g., "I'm setting up the camera"), classify as 'statement-non-opinion'.
3. A response to a question is 'answer'.
"""

# ==========================================================
### 3. UTILITIES & DATA LOADING ###
# ==========================================================
def get_file_pairs():
    """Matches audioXX.json with transcript_X.json strictly (Files 1-35)."""
    pairs = []
    for i in range(1, 36):
        audio_file = f"/content/file{i}.json"
        truth_file = f"/content/gemini_{i}.json"
        if os.path.exists(audio_file) and os.path.exists(truth_file):
            pairs.append((audio_file, truth_file, i))
    return pairs

def clean_label(label_str: str) -> str:
    """Returns matched label or raw cleaned string (no 'unknown')."""
    cleaned = label_str.strip().lower().split('\n')[0].replace('.', '').replace('"', '').replace("'", "")
    for label in DA_LABELS_LIST:
        if label in cleaned: return label
    return cleaned if cleaned else "others"

# ==========================================================
### 4. INFERENCE ENGINE (FACILITATED VERSION - 5 LABELS) ###
# ==========================================================
def run_classification_benchmark(model_name, hf_id, file_pairs, base_output_dir):
    print(f"\n🚀 STARTING MODEL: {model_name}")
    sanitized_name = model_name.replace(" ", "_").replace(".", "_")
    model_path = os.path.join(base_output_dir, sanitized_name)
    os.makedirs(model_path, exist_ok=True)

    is_internlm = "internlm" in hf_id.lower()
    trust = any(m in hf_id.lower() for m in ["internlm", "qwen", "deepseek"])

    try:
        tokenizer = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=trust)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.model_max_length = 2048

        model = AutoModelForCausalLM.from_pretrained(
            hf_id, torch_dtype=torch.bfloat16, device_map="auto",
            trust_remote_code=trust, low_cpu_mem_usage=True
        )

        for audio_path, truth_path, idx in file_pairs:
            with open(audio_path, 'r', encoding='utf-8') as f:
                audio_content = json.load(f)
            with open(truth_path, 'r', encoding='utf-8') as f:
                truth_content = json.load(f)

            audio_utts = audio_content.get('utterances', audio_content)
            truth_utts = truth_content.get('utterances', truth_content)
            
            slim_results = {"model_used": model_name, "file_index": idx, "utterances": []}

            for i in tqdm(range(len(audio_utts)), desc=f"{model_name} - File {idx}"):
                text = audio_utts[i].get('text', '')
                
                # FACILITATOR LOGIC: Extract 5 labels from PREVIOUS turn (turn i-1)
                if i > 0:
                    p_text = audio_utts[i-1].get('text', 'N/A')
                    p_intent = truth_utts[i-1].get('intent', 'none')
                    p_da = truth_utts[i-1].get('dialogue_act', 'none')
                    p_gap = truth_utts[i-1].get('generation_gap_indicator', 'none')
                    p_int_r = truth_utts[i-1].get('interruption_role', 'none')
                    p_int_t = truth_utts[i-1].get('interruption_type', 'none')
                    p_emo = truth_utts[i-1].get('emotion', 'none')

                    context_str = (
                        f"Previous Utterance Context:\n"
                        f"- Text: {p_text}\n"
                        f"- Emotion: {p_emo}\n"
                        f"- Intent: {p_intent}\n"
                        f"- Dialogue Act: {p_da}\n"
                        f"- Generation Gap: {p_gap}\n"
                        f"- Interruption Role: {p_int_r}\n"
                        f"- Interruption Type: {p_int_t}\n\n"
                    )
                else:
                    context_str = "Context: This is the start of the dialogue.\n\n"

                # Fetch ground truth for evaluation
                golden = "others"
                if i < len(truth_utts):
                    golden = str(truth_utts[i].get('dialogue_act', '')).lower().strip().replace('_', '-')

                user_prompt = f"{context_str}Target Utterance to classify: {text}\nDialogue Act:"

                messages = [
                    {"role": "system", "content": FEW_SHOT_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt}
                ]

                try:
                    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                except:
                    prompt = f"{FEW_SHOT_SYSTEM_PROMPT}\n\nUser: {user_prompt}\nAssistant: "

                inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(model.device)

                with torch.no_grad():
                    output = model.generate(
                        **inputs,
                        max_new_tokens=10,
                        do_sample=True if is_internlm else False,
                        temperature=0.01 if is_internlm else 1.0,
                        use_cache=not is_internlm,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id
                    )

                generated_ids = output[0][inputs.input_ids.shape[-1]:]
                raw_answer = tokenizer.decode(generated_ids, skip_special_tokens=True)
                predicted = clean_label(raw_answer)

                slim_results["utterances"].append({
                    "text": text, "golden": golden, "predicted": predicted, "raw": raw_answer.strip()
                })

            out_path = os.path.join(model_path, f"prediction_transcript_{idx}.json")
            with open(out_path, 'w', encoding='utf-8') as f:
                json.dump(slim_results, f, indent=4, ensure_ascii=False)

    except Exception as e:
        print(f"❌ ERROR with {model_name}: {e}")
        traceback.print_exc()
    finally:
        if 'model' in locals(): del model
        if 'tokenizer' in locals(): del tokenizer
        gc.collect()
        torch.cuda.empty_cache()

# ==========================================================
### 5. EVALUATION, 6. EXECUTION, 7. DOWNLOADS ###
# ==========================================================
def evaluate_and_save(base_output_dir):
    summary = []
    if not os.path.exists(base_output_dir): return
    folders = [d for d in os.listdir(base_output_dir) if os.path.isdir(os.path.join(base_output_dir, d))]

    for folder in folders:
        y_true, y_pred = [], []
        folder_path = os.path.join(base_output_dir, folder)
        for fn in os.listdir(folder_path):
            if fn.endswith(".json"):
                with open(os.path.join(folder_path, fn), 'r') as f:
                    data = json.load(f)
                    for u in data['utterances']:
                        gold_std = u['golden'].replace('_', '-')
                        if gold_std in DA_LABELS_LIST:
                            y_true.append(gold_std)
                            y_pred.append(u['predicted'])

        if y_true:
            acc = accuracy_score(y_true, y_pred)
            _, _, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=DA_LABELS_LIST, average="macro", zero_division=0)
            summary.append({"Model": folder, "Accuracy": acc, "Macro-F1": f1})

    if summary:
        df = pd.DataFrame(summary)
        df.to_csv("facilitated_da_summary.csv", index=False)
        print("\n### FACILITATED DA SUMMARY ###\n", df.to_string(index=False))

MODELS_LIST = {
    "InternLM-2.5-7B": "internlm/internlm2_5-7b-chat",
    "Qwen2.5-7B": "Qwen/Qwen2.5-7B-Instruct",
    "Mistral-7B": "mistralai/Mistral-7B-Instruct-v0.2",
    "Llama-3.1-8B": "meta-llama/Llama-3.1-8B-Instruct",
    "Llama-3.2-3B": "meta-llama/Llama-3.2-3B-Instruct",
    "Qwen2.5-1.5B": "Qwen/Qwen2.5-1.5B-Instruct"
}

RESULT_DIR = "facilitated_da_results"
if os.path.exists(RESULT_DIR): shutil.rmtree(RESULT_DIR)
os.makedirs(RESULT_DIR)

file_pairs = get_file_pairs()

if file_pairs:
    for name, hf_id in MODELS_LIST.items():
        run_classification_benchmark(name, hf_id, file_pairs, RESULT_DIR)

    evaluate_and_save(RESULT_DIR)
    shutil.make_archive("facilitated_da_results", 'zip', RESULT_DIR)

    if os.path.exists("facilitated_da_summary.csv"): files.download("facilitated_da_summary.csv")
    if os.path.exists("facilitated_da_results.zip"): files.download("facilitated_da_results.zip")
else:
    print("❌ No matching file pairs found.")