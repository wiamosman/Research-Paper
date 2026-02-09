import torch
import json
import os
import gc
import shutil
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm.auto import tqdm
from google.colab import files

# ==========================================================
### 1. DEFINITIONS & CHAT STRUCTURE ###
# ==========================================================
ROLE_LABELS = ['interrupted speaker', 'intervening speaker', 'none']
TYPE_LABELS = ['disruptive intervention', 'cooperative assistance', 'cooperative agreement', 'none']

SYSTEM_PROMPT = """You are an expert conversational analyst. Task: Classify the 'Target' utterance's role and type.

STRICT RULES:
1. Output ONLY the Role and Type labels.
2. DO NOT provide explanations, reasoning, or extra text.
3. Use ONLY these exact strings:
   - Roles: interrupted speaker, intervening speaker, none
   - Types: disruptive intervention, cooperative assistance, cooperative agreement, none
4. Use the provided PREVIOUS TURN CONTEXT (Emotion, Intent, and Interruption Role) to determine if the TARGET is responding naturally or breaking the flow of conversation.
ROLES:
- interrupted speaker: Target was cut off by the other person.
- intervening speaker: Target cut off the other person.
- none: Natural flow.

TYPES (Only for intervening speaker):
- disruptive intervention: Target changes the topic or steals the floor.
- cooperative assistance: Target finishes the other person's sentence or helps with a word.
- cooperative agreement: Target overlaps briefly to say "Right" or "Exactly".
- none: If role is not 'intervening speaker'.


OUTPUT FORMAT:
Role: <label>
Type: <label>"""

FEW_SHOT = [
    {
        "role": "user",
        "content": "CONVERSATION HISTORY:\nSpeaker B: How long do you soak them for?\n\nTARGET FOR ANALYSIS:\nSpeaker A (Target): About 30 minutes."
    },
    {
        "role": "assistant",
        "content": "Role: none\nType: none"
    },
    {
        "role": "user",
        "content": "CONVERSATION HISTORY:\nSpeaker B: You need to add the sugar and then--\n\nTARGET FOR ANALYSIS:\nSpeaker A (Target): Wait, how much sugar?"
    },
    {
        "role": "assistant",
        "content": "Role: intervening speaker\nType: disruptive intervention"
    },
    {
        "role": "user",
        "content": "CONVERSATION HISTORY:\nSpeaker B: First you wash the mushrooms and..\n\nTARGET FOR ANALYSIS:\nSpeaker A (Target): Then we fry them?"
    },
    {
        "role": "assistant",
        "content": "Role: intervening speaker\nType: cooperative assistance"
    },
     {
    "role": "user",
    "content": "CONVERSATION HISTORY:\nSpeaker B: So the main issue is that the oven needs to be preheated—\n\nTARGET FOR ANALYSIS:\nSpeaker A (Target): Right."
},
{
    "role": "assistant",
    "content": "Role: intervening speaker\nType: cooperative agreement"
}


]

# ==========================================================
### 2. PARSING ###
# ==========================================================
def parse_output(raw_str):
    raw_str = raw_str.lower().strip()
    p_role, p_type = "none", "none"

    if "intervening" in raw_str or "interrupting" in raw_str:
        p_role = "intervening speaker"
    elif "interrupted" in raw_str:
        p_role = "interrupted speaker"

    for t in TYPE_LABELS:
        if t in raw_str:
            p_type = t
            break

    return p_role, p_type

# ==========================================================
### 3. INFERENCE ENGINE (FACILITATED VERSION - 5 LABELS) ###
# ==========================================================
def run_benchmark_file_by_file(model_name, hf_id, base_dir, input_path='/content'):
    print(f"\n🚀 MODEL: {model_name}")
    model_folder = os.path.join(base_dir, model_name.replace("/", "_"))
    os.makedirs(model_folder, exist_ok=True)

    is_intern = "internlm" in hf_id.lower()
    trust = is_intern or "qwen" in hf_id.lower()

    tokenizer = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=trust)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        hf_id,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=trust
    )

    for i in range(1, 36):
        audio_f = f"/content/file{i}.json"
        truth_f = f"/content/gemini_{i}.json"

        if not (os.path.exists(audio_f) and os.path.exists(truth_f)):
            continue

        with open(audio_f) as fa, open(truth_f) as ft:
            audio_data = json.load(fa).get('utterances', [])
            truth_data = json.load(ft).get('utterances', [])

        file_results = []
        for idx in tqdm(range(len(audio_data)), desc=f"File {i}"):
            target_u = audio_data[idx]

            # FACILITATOR LOGIC: Extract diagnostic history from previous turn (idx-1)
            if idx > 0:
                p_u = audio_data[idx-1]
                p_t = truth_data[idx-1]

                context_final = (
                    f"PREVIOUS TURN CONTEXT:\n"
                    f"- Speaker: {p_u['speaker']}\n"
                    f"- Text: {p_u['text']}\n"
                    f"- Emotion: {p_t.get('emotion', 'none')}\n"
                    f"- Intent: {p_t.get('intent', 'none')}\n"
                    f"- Dialogue Act: {p_t.get('dialogue_act', 'none')}\n"
                    f"- Generation Gap: {p_t.get('generation_gap_indicator', 'none')}\n"
                    f"- Interruption Role: {p_t.get('interruption_role', 'none')}\n"
                    f"- Interruption Type: {p_t.get('interruption_type', 'none')}"
                )
            else:
                context_final = "CONVERSATION HISTORY: No prior context (Start of dialogue)."

            target_line = f"Speaker A ({target_u['speaker']}) (Target): {target_u['text']}"

            messages = [{"role": "system", "content": SYSTEM_PROMPT}] + FEW_SHOT + [
                {"role": "user", "content": f"{context_final}\n\nTARGET FOR ANALYSIS:\n{target_line}"}
            ]

            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    max_new_tokens=20,
                    do_sample=True if is_intern else False,
                    temperature=0.01 if is_intern else 1.0,
                    use_cache=False if is_intern else True,
                    pad_token_id=tokenizer.eos_token_id
                )

            raw = tokenizer.decode(out[0][inputs.input_ids.shape[-1]:], skip_special_tokens=True)
            role, itype = parse_output(raw)

            file_results.append({
                "index": idx,
                "context": context_final,
                "target": target_line,
                "gold_role": str(truth_data[idx].get('interruption_role', 'none')).lower(),
                "gold_type": str(truth_data[idx].get('interruption_type', 'none')).lower(),
                "pred_role": role,
                "pred_type": itype,
                "raw_output": raw.strip()
            })

        with open(os.path.join(model_folder, f"results_file_{i}.json"), "w") as f:
            json.dump(file_results, f, indent=4)

    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()

# ==========================================================
### 4. EXECUTION ###
# ==========================================================
MODELS = {
    "InternLM-2.5-7B": "internlm/internlm2_5-7b-chat",
    "Qwen2.5-7B": "Qwen/Qwen2.5-7B-Instruct",
    "Mistral-7B": "mistralai/Mistral-7B-Instruct-v0.2",
    "Llama-3.1-8B": "meta-llama/Llama-3.1-8B-Instruct",
    "Llama-3.2-3B": "meta-llama/Llama-3.2-3B-Instruct",
    "Qwen2.5-1.5B": "Qwen/Qwen2.5-1.5B-Instruct"
}

RAW_OUTPUT_DIR = "facilitated_interruption_results"
if os.path.exists(RAW_OUTPUT_DIR):
    shutil.rmtree(RAW_OUTPUT_DIR)
os.makedirs(RAW_OUTPUT_DIR)

for name, hf_id in MODELS.items():
    try:
        run_benchmark_file_by_file(name, hf_id, RAW_OUTPUT_DIR)
    except Exception as e:
        print(f"❌ Failed running {name}: {e}")

shutil.make_archive("Facilitated_Interruption_Results", "zip", RAW_OUTPUT_DIR)
files.download("Facilitated_Interruption_Results.zip")