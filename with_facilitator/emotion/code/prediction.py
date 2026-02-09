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
### 2. CONFIGURATION & EMOTION LABELS ###
# ==========================================================
EMOTION_LABELS_RAW = [
    'neutral', 'surprise', 'fear', 'sadness', 'joy', 'anger', 
    'disgust', 'angry', 'happy', 'sad', 'frustrated', 'excited'
]
EMOTION_LABELS_LIST = [label.strip().lower() for label in EMOTION_LABELS_RAW]
EMOTION_LABELS_CSV = ', '.join(EMOTION_LABELS_LIST)

FEW_SHOT_SAMPLES = [
    {"text": "Oh, that's just fine, I guess.", "emotion": "neutral"},
    {"text": "I can't believe I won the lottery! This is amazing!", "emotion": "excited"},
    {"text": "Get that spider away from me! Now!", "emotion": "fear"}, 
    {"text": "You seriously messed up the entire plan. I'm furious.", "emotion": "angry"},
    {"text": "I've been trying to fix this for hours and nothing is working!", "emotion": "frustrated"},
    {"text": "I'm so glad we finally got to spend time together.", "emotion": "happy"},
    {"text": "It's just heartbreaking to see it end this way.", "emotion": "sad"},
]

def format_few_shot_examples(samples):
    formatted = []
    for i, s in enumerate(samples):
        formatted.append(f"Utterance: {s['text']}\nEmotion: {s['emotion']}\n")
    return "\n".join(formatted)

FEW_SHOT_EXAMPLES_STRING = format_few_shot_examples(FEW_SHOT_SAMPLES)

FEW_SHOT_SYSTEM_PROMPT = f"""You are an expert dialogue emotion classifier. Your task is to classify the emotion expressed in the dialogue utterance provided.

The emotion must be **EXACTLY ONE** of the authorized emotion categories listed here (Total of {len(EMOTION_LABELS_LIST)}):
[{EMOTION_LABELS_CSV}]

Here are a few examples to guide your classification:
{FEW_SHOT_EXAMPLES_STRING}
--- End of Examples ---
Your final response must ONLY contain the predicted emotion label (e.g., 'joy', 'anger', 'disgust'). Do not write any explanation or surrounding text, and do not use quotes around the label."""


# ==========================================================
### 3. UTILITIES & DATA LOADING (STRICT PAIRING) ###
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
    """Extracts the first valid emotion found in the output string."""
    words = re.sub(r'[^\w\s]', ' ', label_str.lower()).split()
    for word in words:
        if word in EMOTION_LABELS_LIST:
            return word
    return "unknown"

# ==========================================================
### 4. STABLE INFERENCE ENGINE (FACILITATED VERSION - 5 LABELS) ###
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
        
        newline_token_ids = tokenizer.encode("\n", add_special_tokens=False)
        stop_id = newline_token_ids[-1] if newline_token_ids else tokenizer.eos_token_id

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

            # Loop through utterances in the audio file
            for i in tqdm(range(len(audio_utts)), desc=f"{model_name} - File {idx}"):
                text = audio_utts[i].get('text', '')
                
                # FACILITATOR LOGIC: Get context from PREVIOUS turn only (No leakage)
                if i > 0:
                    prev_text = audio_utts[i-1].get('text', 'N/A')
                    # Extracting all 5 facilitated dimensions from the truth transcript for turn i-1
                    prev_intent = truth_utts[i-1].get('intent', 'none')
                    prev_da = truth_utts[i-1].get('dialogue_act', 'none')
                    prev_gap = truth_utts[i-1].get('generation_gap_indicator', 'none')
                    prev_int_role = truth_utts[i-1].get('interruption_role', 'none')
                    prev_int_type = truth_utts[i-1].get('interruption_type', 'none')
                    prev_emo = truth_utts[i-1].get('emotion', 'none')

                    context_str = (
                        f"Previous Utterance Context:\n"
                        f"- Text: {prev_text}\n"
                        f"- Emotion: {prev_emo}\n"
                        f"- Intent: {prev_intent}\n"
                        f"- Dialogue Act: {prev_da}\n"
                        f"- Generation Gap: {prev_gap}\n"
                        f"- Interruption Role: {prev_int_role}\n"
                        f"- Interruption Type: {prev_int_type}\n\n"
                    )
                else:
                    context_str = "Context: This is the start of the conversation.\n\n"

                # Fetch ground truth for CURRENT utterance (for evaluation only, model never sees this)
                golden = "unknown"
                if i < len(truth_utts):
                    golden = str(truth_utts[i].get('emotion', '')).lower().strip()

                messages = [
                    {"role": "system", "content": FEW_SHOT_SYSTEM_PROMPT},
                    {"role": "user", "content": f"{context_str}Current Utterance to classify: {text}\nEmotion:"}
                ]

                try:
                    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                except:
                    prompt = f"{FEW_SHOT_SYSTEM_PROMPT}\n\n{context_str}User: {text}\nAssistant: "

                inputs = tokenizer(prompt, return_tensors="pt", truncation=True).to(model.device)

                with torch.no_grad():
                    output = model.generate(
                        **inputs,
                        max_new_tokens=8,
                        do_sample=False,
                        use_cache=False if is_internlm else True,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=[tokenizer.eos_token_id, stop_id]
                    )

                generated_ids = output[0][inputs.input_ids.shape[-1]:]
                raw_answer = tokenizer.decode(generated_ids, skip_special_tokens=True)
                predicted = clean_label(raw_answer)

                slim_results["utterances"].append({
                    "text": text,
                    "golden": golden,
                    "predicted": predicted,
                    "raw": raw_answer.strip()
                })

            # Output filenames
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
                        if u['golden'] in EMOTION_LABELS_LIST:
                            y_true.append(u['golden'])
                            y_pred.append(u['predicted'])

        if y_true:
            acc = accuracy_score(y_true, y_pred)
            _, _, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=EMOTION_LABELS_LIST, average="macro", zero_division=0)
            summary.append({"Model": folder, "Accuracy": f"{acc:.4f}", "Macro-F1": f"{f1:.4f}"})

    df = pd.DataFrame(summary)
    df.to_csv("results_summary_full_facilitator.csv", index=False)
    print("\n### BENCHMARK SUMMARY (FULL FACILITATOR) ###")
    print(df.to_markdown(index=False) if not df.empty else "No results to display.")

# ==========================================================
### 6. EXECUTION ###
# ==========================================================
MODELS_LIST = {
    "InternLM-2.5-7B": "internlm/internlm2_5-7b-chat",
    "Qwen2.5-7B": "Qwen/Qwen2.5-7B-Instruct",
    "Mistral-7B": "mistralai/Mistral-7B-Instruct-v0.2",
    "Llama-3.1-8B": "meta-llama/Llama-3.1-8B-Instruct",
    "Llama-3.2-3B": "meta-llama/Llama-3.2-3B-Instruct",
    "Qwen2.5-1.5B": "Qwen/Qwen2.5-1.5B-Instruct"
}

RESULT_DIR = "full_facilitator_prediction_results"
if os.path.exists(RESULT_DIR): shutil.rmtree(RESULT_DIR)
os.makedirs(RESULT_DIR)

file_pairs = get_file_pairs()

if file_pairs:
    print(f"📂 Found {len(file_pairs)} valid audio/transcript pairs.")
    for name, hf_id in MODELS_LIST.items():
        run_classification_benchmark(name, hf_id, file_pairs, RESULT_DIR)
    
    evaluate_and_save(RESULT_DIR)
    
    shutil.make_archive("full_facilitator_results", 'zip', RESULT_DIR)
    files.download("full_facilitator_results.zip")
    files.download("results_summary_full_facilitator.csv")
else:
    print("❌ No matching audioXX.json and transcript_X.json pairs found.")