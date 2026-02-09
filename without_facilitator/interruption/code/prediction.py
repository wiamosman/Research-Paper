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

SYSTEM_PROMPT = """You are an expert conversational analyst specializing in Turn-taking and Overlap.

TASK:
Analyze if the 'Target' utterance is part of an interruption. 

RULES:
1. 'none': Use this if the Target is responding to a question, starting after the previous speaker finished, or providing a standard backchannel (e.g., "Aha", "Yeah") that doesn't stop the flow.
2. 'interrupted speaker': Use ONLY if the Target's text ends abruptly (e.g., with '--' or '..') because Speaker B started talking.
3. 'intervening speaker': Use ONLY if the Target starts talking while the previous speaker was in the middle of a sentence.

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
        "content": "Role: none\nType: none" # Natural Q&A is not an interruption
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
    }
]
# ==========================================================
### 2. PARSING & INFERENCE ENGINE ###
# ==========================================================
def parse_output(raw_str):
    raw_str = raw_str.lower().strip()
    p_role, p_type = "none", "none"
    for r in ROLE_LABELS:
        if r in raw_str: p_role = r; break
    for t in TYPE_LABELS:
        if t in raw_str: p_type = t; break
    return p_role, p_type

def run_benchmark_file_by_file(model_name, hf_id, base_dir, input_path='/content'):
    print(f"\n🚀 MODEL: {model_name}")
    model_folder = os.path.join(base_dir, model_name.replace("/", "_"))
    os.makedirs(model_folder, exist_ok=True)
    
    tokenizer = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        hf_id, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True
    )
    
    is_intern = "internlm" in hf_id.lower()

    for i in range(1, 36):
        audio_f = f"{input_path}/audio{i:02d}.json"
        truth_f = f"{input_path}/transcript_{i}.json"
        
        if os.path.exists(audio_f) and os.path.exists(truth_f):
            with open(audio_f, 'r') as fa, open(truth_f, 'r') as ft:
                audio_data = json.load(fa).get('utterances', [])
                truth_data = json.load(ft).get('utterances', [])
            
            file_results = []
            for idx in tqdm(range(len(audio_data)), desc=f"File {i}"):
                target_u = audio_data[idx]
                context_units = audio_data[max(0, idx-2):idx]
                
                ctx_str = ""
                for c_u in context_units:
                    s_label = "Speaker A" if c_u['speaker'] == target_u['speaker'] else "Speaker B"
                    ctx_str += f"{s_label} ({c_u['speaker']}): {c_u['text']}\n"
                
                context_final = ctx_str.strip() if ctx_str else "No prior context."
                target_line = f"Speaker A ({target_u['speaker']}) (Target): {target_u['text']}"
                
                # Official Chat Template Construction
                messages = [{"role": "system", "content": SYSTEM_PROMPT}] + FEW_SHOT + [
                    {"role": "user", "content": f"CONVERSATION HISTORY:\n{context_final}\n\nTARGET FOR ANALYSIS:\n{target_line}"}
                ]
                
                full_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = tokenizer(full_prompt, return_tensors="pt").to(model.device)
                
                with torch.no_grad():
                    out = model.generate(
                        **inputs, 
                        max_new_tokens=30, 
                        do_sample=False, 
                        pad_token_id=tokenizer.eos_token_id,
                        use_cache=not is_intern 
                    )
                
                raw_gen = tokenizer.decode(out[0][inputs.input_ids.shape[-1]:], skip_special_tokens=True)
                role, itype = parse_output(raw_gen)
                
                file_results.append({
                    "index": idx,
                    "context": context_final,
                    "target": target_line,
                    "gold_role": str(truth_data[idx].get('interruption_role', 'none')).lower(),
                    "gold_type": str(truth_data[idx].get('interruption_type', 'none')).lower(),
                    "pred_role": role,
                    "pred_type": itype,
                    "raw_output": raw_gen.strip()
                })
            
            with open(os.path.join(model_folder, f"results_file_{i}.json"), 'w') as f:
                json.dump(file_results, f, indent=4)

    del model, tokenizer; gc.collect(); torch.cuda.empty_cache()

# ==========================================================
### 3. EXECUTION ###
# ==========================================================
MODELS = {
    "InternLM-2.5-7B": "internlm/internlm2_5-7b-chat",
    "Qwen2.5-7B": "Qwen/Qwen2.5-7B-Instruct",
    "Mistral-7B": "mistralai/Mistral-7B-Instruct-v0.2",
    "Llama-3.1-8B": "meta-llama/Llama-3.1-8B-Instruct",
    "Llama-3.2-3B": "meta-llama/Llama-3.2-3B-Instruct",
    "Qwen2.5-1.5B": "Qwen/Qwen2.5-1.5B-Instruct"
}

RAW_OUTPUT_DIR = "interruption_results_final"
if os.path.exists(RAW_OUTPUT_DIR): shutil.rmtree(RAW_OUTPUT_DIR)
os.makedirs(RAW_OUTPUT_DIR)

for name, hf_id in MODELS.items():
    try:
        run_benchmark_file_by_file(name, hf_id, RAW_OUTPUT_DIR)
    except Exception as e:
        print(f"❌ Failed running {name}: {e}")

shutil.make_archive("Final_ChatTemplate_Results", 'zip', RAW_OUTPUT_DIR)
files.download("Final_ChatTemplate_Results.zip")