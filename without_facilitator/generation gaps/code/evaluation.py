import torch
import json
import os
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm.auto import tqdm
import gc
import shutil
import traceback
from google.colab import files

# ==========================================
# 1. ENHANCED SYSTEM PROMPT & VALID LABELS
# ==========================================
VALID_LABELS = ['slang mismatch', 'perceived disrespect', 'stereotyped expectation', 'ignored input', 'method divergence', 'digital disparity', 'none']

SYSTEM_PROMPT = f"""You are an expert in intergenerational linguistics. Analyze the conversational turn between a grandparent and grandchild for Generational Gap Indicators.

CRITICAL INSTRUCTIONS:
1. Compare the TARGET turn against the PREVIOUS CONTEXT.
2. Identify shifts in tone, emotional friction, or signs of confusion between speakers.
3. Use the Context to detect if the Target is a non-sequitur, an interruption, or an emotional escalation.

LABEL DEFINITIONS:
- slang mismatch: Confusion over modern slang or age-specific expressions.
- perceived disrespect: Dismissive or rude behavior triggered by generational differences.
- stereotyped expectation: When a speaker makes a NEGATIVE generalization or assumption about the other person based specifically on their AGE (e.g., assuming a grandparent is slow or a grandchild is lazy).
- ignored input: Explicitly disregarding advice or instructions from another generation.
- method divergence: A difference in approach for a non-tech task where there is expressed tension, friction, or dislike. Simply describing a different method is NOT enough; there must be conflict or expressed annoyance.
- digital disparity: Stress or confusion related specifically to using modern digital technology.
- none: Neutral, cooperative, or playful turns with no generational tension.

Your response must ONLY contain the label name from this list: [{', '.join(VALID_LABELS)}]."""

# Official Chat Template Message History (Few-Shot)
FEW_SHOT_MESSAGES = [
    {"role": "system", "content": SYSTEM_PROMPT},
    
    # Example 1: Turn 0 / Beginning (None)
    {"role": "user", "content": "Context: None (Beginning of conversation)\nTarget: Speaker A (grandson): 'Hey Grandma, are you ready to start the video?'"},
    {"role": "assistant", "content": "none"},

    # Example 2: Slang Mismatch (Grandparent confused by Grandchild)
    {"role": "user", "content": "Context: Speaker A (grandson): 'That stream was totally bussin'.'\nTarget: Speaker B (grandmother): 'What is a bussin? Is that a type of vehicle?'"},
    {"role": "assistant", "content": "slang mismatch"},

    # Example 3: Stereotyped Expectation (Grandparent labeling Grandchild)
    {"role": "user", "content": "Context: Speaker A (grandson): 'I'm a bit tired today.'\nTarget: Speaker B (grandmother): 'Typical. Your generation has no stamina because you never go outside.'"},
    {"role": "assistant", "content": "stereotyped expectation"},

    # Example 4: Perceived Disrespect (Grandchild rude to Grandparent)
    {"role": "user", "content": "Context: Speaker A (grandmother): 'Let me show you how to knead the dough properly.'\nTarget: Speaker B (grandson): 'I don't care how you did it in the stone age, just let me do it my way.'"},
    {"role": "assistant", "content": "perceived disrespect"},

    # Example 5: Method Divergence (Grandparent dislikes modern way)
    {"role": "user", "content": "Context: Speaker A (grandson): 'I just use the microwave to melt the butter.'\nTarget: Speaker B (grandmother): 'That is a lazy, terrible way to bake. It ruins the consistency! You must use the stovetop.'"},
    {"role": "assistant", "content": "method divergence"},

    # Example 6: Digital Disparity (Grandparent struggling with tech)
    {"role": "user", "content": "Context: Speaker A (grandson): 'Just click the link in the bio.'\nTarget: Speaker B (grandmother): 'I've been clicking the screen for ten minutes and nothing is happening! This machine is making me cry.'"},
    {"role": "assistant", "content": "digital disparity"}
]

# ==========================================
# 2. UTILITIES (INTERNAL F1 FIX)
# ==========================================

def clean_label(raw_ans: str) -> str:
    """Extracts the label while giving priority to minority gap classes over 'none'."""
    raw_ans = raw_ans.lower().strip()
    # F1 Optimization: Search for gap indicators first to avoid 'none' bias
    found_gaps = [l for l in VALID_LABELS if l != 'none' and l in raw_ans]
    if found_gaps:
        # Returns the first identified gap label found in the response
        return found_gaps[0]
    return "none"

# ==========================================
# 3. INFERENCE ENGINE (INTERNLM ERROR FIX)
# ==========================================

def run_classification_benchmark(model_name, hf_id, base_output_dir):
    print(f"\n🚀 STARTING MODEL: {model_name}")
    sanitized_name = model_name.replace(" ", "_").replace(".", "_")
    model_path = os.path.join(base_output_dir, sanitized_name)
    os.makedirs(model_path, exist_ok=True)

    trust = any(m in hf_id.lower() for m in ["internlm", "qwen", "deepseek"])
    is_internlm = "internlm" in hf_id.lower()

    try:
        tokenizer = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=trust)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            hf_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=trust
        ).eval()

        # Loop through files 1 to 35
        for i in range(1, 36):
            audio_f = f"/content/file{i}.json"
            truth_f = f"/content/gemini_{i}.json"

            if not (os.path.exists(audio_f) and os.path.exists(truth_f)):
                continue
            
            with open(audio_f, 'r') as fa:
                audio_data = json.load(fa).get('utterances', [])
            with open(truth_f, 'r') as ft:
                truth_data = json.load(ft).get('utterances', [])

            slim_results = {"model_used": model_name, "file_index": i, "utterances": []}

            for idx in tqdm(range(len(audio_data)), desc=f"{model_name} - File {i}"):
                u_target = audio_data[idx]
                
                # --- DYNAMIC CONTEXT BUILDING ---
                if idx == 0:
                    context_str = "None (Beginning of conversation)"
                elif idx == 1:
                    u_p1 = audio_data[0]
                    context_str = f"Speaker A ({u_p1.get('speaker')}): {u_p1.get('text')}"
                else:
                    u_p1 = audio_data[idx-2]
                    u_p2 = audio_data[idx-1]
                    context_str = f"Speaker A ({u_p1.get('speaker')}): {u_p1.get('text')} | Speaker B ({u_p2.get('speaker')}): {u_p2.get('text')}"
                
                target_str = f"Target ({u_target.get('speaker')}): {u_target.get('text')}"
                
                current_messages = FEW_SHOT_MESSAGES + [
                    {
                        "role": "user", 
                        "content": (
                            f"PREVIOUS CONTEXT:\n{context_str}\n\n"
                            f"TARGET TURN:\n{target_str}\n\n"
                            "INSTRUCTION: Based on the tone shift and intent between the Context and the Target, "
                            "identify the Generational Gap Indicator. Provide the label only."
                        )
                    }
                ]
                
                prompt = tokenizer.apply_chat_template(current_messages, tokenize=False, add_generation_prompt=True)
                inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

                with torch.no_grad():
                    # INTERNAL FIX: use_cache=False for InternLM to prevent the tensor size mismatch error.
                    # max_new_tokens=20 to ensure long labels like 'stereotyped expectation' are captured.
                    output = model.generate(
                        **inputs,
                        max_new_tokens=20,
                        do_sample=False,
                        use_cache=not is_internlm,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id
                    )

                raw_answer = tokenizer.decode(output[0][inputs.input_ids.shape[-1]:], skip_special_tokens=True)
                predicted = clean_label(raw_answer)

                # Gold Label Extraction
                gk = next((k for k in truth_data[idx].keys() if 'gap' in k.lower()), None)
                gold_label = str(truth_data[idx].get(gk, 'none')).lower().strip() if gk else 'none'

                slim_results["utterances"].append({
                    "turn_index": idx,
                    "context": context_str,
                    "target": target_str,
                    "gold_label": gold_label,
                    "predicted_label": predicted
                })

            with open(os.path.join(model_path, f"results_file_{i}.json"), 'w', encoding='utf-8') as f:
                json.dump(slim_results, f, indent=4, ensure_ascii=False)

    except Exception as e:
        print(f"❌ ERROR with {model_name}: {e}")
        traceback.print_exc()
    finally:
        if 'model' in locals(): del model
        gc.collect()
        torch.cuda.empty_cache()

# ==========================================
# 4. EXECUTION
# ==========================================

MODELS_TO_TEST = {
    "InternLM-2.5-7B": "internlm/internlm2_5-7b-chat",
    "Qwen2.5-7B": "Qwen/Qwen2.5-7B-Instruct",
    "Mistral-7B": "mistralai/Mistral-7B-Instruct-v0.2",
    "Llama-3.1-8B": "meta-llama/Llama-3.1-8B-Instruct",
    "Llama-3.2-3B": "meta-llama/Llama-3.2-3B-Instruct",
    "Qwen2.5-1.5B": "Qwen/Qwen2.5-1.5B-Instruct"
}

RESULT_DIR = "prediction_ggi"
if os.path.exists(RESULT_DIR): shutil.rmtree(RESULT_DIR)
os.makedirs(RESULT_DIR)

for name, hf_id in MODELS_TO_TEST.items():
    run_classification_benchmark(name, hf_id, RESULT_DIR)

shutil.make_archive("GGI_Final_Results", 'zip', RESULT_DIR)
files.download("GGI_Final_Results.zip")