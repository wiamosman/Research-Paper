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
### 2. INTENT DEFINITIONS & SYNONYMS ###
# ==========================================================
INTENT_LABELS_RAW = [
    "complain", "praise", "apologise", "thank", "criticize", "agree", "taunt", "flaunt", "joke",
    "oppose", "comfort", "care", "inform", "advise", "arrange", "introduce", "leave", "prevent",
    "greet", "ask for help", "acknowledge", "asking for opinions", "confirm", "explain", "warn", "doubt", "refuse", "plan", "invite", "emphasize"
]

INTENT_LABELS_LIST = [label.strip().lower() for label in INTENT_LABELS_RAW]
INTENT_LABELS_CSV = ', '.join(INTENT_LABELS_LIST)

SYNONYM_MAP = {
    "thanks": "thank", "apologize": "apologise", "apology": "apologise",
    "great": "praise", "fantastic": "praise", "amazing": "praise",
    "disagreeing": "oppose", "refuse": "refuse", "requesting help": "ask for help",
    "asking for opinion": "asking for opinions", "acknowledgment": "acknowledge"
}

FEW_SHOT_SAMPLES = [
    {"text": "Hello, welcome back to the show.", "intent": "greet"},
    {"text": "That's not right; the oven temperature is too low.", "intent": "criticize"},
    {"text": "I think we should put the cake in the fridge for an hour first. What do you think?", "intent": "asking for opinions"},
    {"text": "I'm so sorry, I totally forgot the butter.", "intent": "apologise"},
    {"text": "That's a fantastic idea, I agree!", "intent": "praise"},
    {"text": "Aha, I see what you mean.", "intent": "acknowledge"},
]

def format_few_shot_examples(samples):
    formatted = []
    for s in samples:
        formatted.append(f"Utterance: {s['text']}\nIntent: {s['intent']}")
    return "\n\n".join(formatted)

FEW_SHOT_EXAMPLES_STRING = format_few_shot_examples(FEW_SHOT_SAMPLES)

FEW_SHOT_SYSTEM_PROMPT = f"""You are an expert dialogue intent classifier. 
Your task: Classify the utterance into EXACTLY ONE category from this list:
[{INTENT_LABELS_CSV}]

STRICT RULES:
1. Output ONLY the label word. No sentences, no "The intent is:".
2. If the utterance is short (e.g., "Aha", "Yeah", "Okay"), it is usually 'acknowledge' or 'confirm'.
3. If multiple intents seem possible, choose the one that most specifically describes the speaker's goal.
4. Do not use quotes.

{FEW_SHOT_EXAMPLES_STRING}"""

# ==========================================================
### 3. UTILITIES (STRICT PAIRING & CLEANING) ###
# ==========================================================
def get_file_pairs():
    pairs = []
    for i in range(1, 36):
        audio_file = f"/content/file{i}.json"
        truth_file = f"/content/gemini_{i}.json"
        if os.path.exists(audio_file) and os.path.exists(truth_file):
            pairs.append((audio_file, truth_file, i))
    return pairs

def clean_label(label_str: str) -> str:
    normalized_raw = label_str.lower().strip().replace('"', '').replace("'", "")
    for label in INTENT_LABELS_LIST:
        if label in normalized_raw:
            return label
    words = re.sub(r'[^\w\s]', ' ', label_str.lower()).split()
    for word in words:
        if word in INTENT_LABELS_LIST:
            return word
        if word in SYNONYM_MAP:
            return SYNONYM_MAP[word]
    return "unknown"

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
            
            results = {"model_used": model_name, "file_index": idx, "utterances": []}

            for i in tqdm(range(len(audio_utts)), desc=f"{model_name} - File {idx}"):
                text = audio_utts[i].get('text', '')
                
                # FACILITATOR LOGIC: Extract 5 labels from turn i-1 (No leakage of turn i)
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
                    context_str = "Context: This is the start of the conversation.\n\n"

                golden = str(truth_utts[i].get('intent', '')).lower().strip() if i < len(truth_utts) else "unknown"

                messages = [
                    {"role": "system", "content": FEW_SHOT_SYSTEM_PROMPT},
                    {"role": "user", "content": f"{context_str}Current Utterance to classify: {text}\nIntent:"}
                ]

                try:
                    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                except:
                    prompt = f"{FEW_SHOT_SYSTEM_PROMPT}\n\n{context_str}User: {text}\nAssistant:"

                inputs = tokenizer(prompt, return_tensors="pt", truncation=True).to(model.device)

                with torch.no_grad():
                    output = model.generate(
                        **inputs,
                        max_new_tokens=12, 
                        do_sample=False,
                        use_cache=False if is_internlm else True,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id
                    )

                generated_ids = output[0][inputs.input_ids.shape[-1]:]
                raw_answer = tokenizer.decode(generated_ids, skip_special_tokens=True)
                predicted = clean_label(raw_answer)

                results["utterances"].append({
                    "text": text,
                    "golden": golden,
                    "predicted": predicted,
                    "raw": raw_answer.strip(),
                    "status": "CORRECT" if predicted == golden else "WRONG"
                })

            out_path = os.path.join(model_path, f"prediction_transcript_{idx}.json")
            with open(out_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=4, ensure_ascii=False)

    except Exception as e:
        print(f"❌ ERROR with {model_name}: {e}")
        traceback.print_exc()
    finally:
        if 'model' in locals(): del model
        if 'tokenizer' in locals(): del tokenizer
        gc.collect()
        torch.cuda.empty_cache()

# ==========================================================
### 5. EVALUATION & EXPORT ###
# ==========================================================
def evaluate_and_save(base_output_dir):
    summary = []
    folders = [d for d in os.listdir(base_output_dir) if os.path.isdir(os.path.join(base_output_dir, d))]

    for folder in folders:
        y_true, y_pred = [], []
        folder_path = os.path.join(base_output_dir, folder)
        for fn in os.listdir(folder_path):
            if fn.endswith(".json"):
                with open(os.path.join(folder_path, fn), 'r') as f:
                    data = json.load(f)
                    for u in data['utterances']:
                        y_true.append(u['golden'])
                        y_pred.append(u['predicted'])

        if y_true:
            acc = accuracy_score(y_true, y_pred)
            _, _, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
            summary.append({"Model": folder, "Accuracy": f"{acc:.4f}", "Macro-F1": f"{f1:.4f}"})

    df = pd.DataFrame(summary)
    df.to_csv("facilitated_intent_summary.csv", index=False)
    print("\n### FACILITATED INTENT CLASSIFICATION SUMMARY ###")
    print(df.to_markdown(index=False) if not df.empty else "No results found.")

# ==========================================================
### 6. RUN ###
# ==========================================================
MODELS_LIST = {
    "InternLM-2.5-7B": "internlm/internlm2_5-7b-chat",
    "Qwen2.5-7B": "Qwen/Qwen2.5-7B-Instruct",
    "Mistral-7B": "mistralai/Mistral-7B-Instruct-v0.2",
    "Llama-3.1-8B": "meta-llama/Llama-3.1-8B-Instruct",
    "Llama-3.2-3B": "meta-llama/Llama-3.2-3B-Instruct",
    "Qwen2.5-1.5B": "Qwen/Qwen2.5-1.5B-Instruct"
}

RESULT_DIR = "facilitated_intent_results"
if os.path.exists(RESULT_DIR): shutil.rmtree(RESULT_DIR)
os.makedirs(RESULT_DIR)

file_pairs = get_file_pairs()

if file_pairs:
    for name, hf_id in MODELS_LIST.items():
        run_classification_benchmark(name, hf_id, file_pairs, RESULT_DIR)
    
    evaluate_and_save(RESULT_DIR)
    shutil.make_archive("facilitated_intent_results", 'zip', RESULT_DIR)
    files.download("facilitated_intent_results.zip")
    files.download("facilitated_intent_summary.csv")
else:
    print("❌ No data pairs found.")