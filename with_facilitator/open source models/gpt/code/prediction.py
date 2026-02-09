import os
import json
import time
import requests
import re

# --- UNIVERSITY NETWORK SETUP ---
os.environ['NO_PROXY'] = '*'
os.environ['http_proxy'] = ''
os.environ['https_proxy'] = ''

# --- CONFIGURATION ---
API_KEY = "d640cca140b14737b2176bf670b08c8dd6b3cbe280284d5881e6f5321708a921"
URL = "https://aigc-api.hkust-gz.edu.cn/v1/chat/completions"
MODEL_ID = "gpt-4o-2024-08-06"

# Paths
UNLABELED_DIR = "/Users/apple/StudioProjects/Research Project/facilitator/without_labels"
LABELED_DIR = "/Users/apple/StudioProjects/Research Project/dataset/facilitator_labeled"
OUTPUT_DIR = "/Users/apple/StudioProjects/Research Project/facilitator/gpt4"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- THE EXPERT SYSTEM PROMPT ---
SYSTEM_PROMPT = """You are an Expert Computational Linguist. Label conversational data with high precision.

### ANALYTIC RULES:
1. Use ONLY the provided label sets.
2. Resolve ambiguity using the provided history.

### LABEL SETS:
- intent: [complain, praise, apologize, thank, criticize, agree, taunt, flaunt, joke, oppose, comfort, care, inform, advise, arrange, introduce, leave, prevent, greet, ask for help, doubt, acknowledge, refuse, warn, emphasize, asking for opinions, confirm, explain, invite, plan]
- dialogue_act: [greeting, question, answer, statement-opinion, statement-non-opinion, apology, command, agreement, disagreement, acknowledge, backchannel, others]
- emotion: [angry, happy, sad, neutral, frustrated, excited, surprise, fear, joy, disgust]
- generation_gap_indicator: [slang mismatch, perceived disrespect, stereotyped expectation, ignored input, method divergence, digital disparity, none]
- interruption_role: [interrupted speaker, intervening speaker, none]
- interruption_type: [disruptive intervention, cooperative assistance, cooperative agreement, none]

OUTPUT FORMAT:
Return ONLY a valid JSON object:
{"speaker": "...", "text": "...", "intent": "...", "dialogue_act": "...", "emotion": "...", "generation_gap_indicator": "...", "interruption_role": "...", "interruption_type": "..."}"""

def clean_and_parse_json(raw_text, speaker_name):
    """Uses your exact cleaning logic."""
    try:
        match = re.search(r'\{.*\}', raw_text, re.DOTALL)
        if match:
            raw_data = json.loads(match.group())
            final_turn = {
                "speaker": speaker_name,
                "text": raw_data.get("text", "")
            }
            keys_to_capture = ["intent", "dialogue_act", "emotion", "generation_gap_indicator", "interruption_role", "interruption_type"]
            for key in keys_to_capture:
                found_key = next((k for k in raw_data if k.lower() == key.lower()), None)
                final_turn[key] = raw_data[found_key] if found_key else "none"
            return final_turn
    except Exception as e:
        print(f"      [Parse Error] {e}")
    return None

def call_expert_labeler_api(history_slice, target_utterance):
    """Identical to your university calling logic."""
    speaker_name = target_utterance.get("speaker", "Unknown")
    user_message = (
        f"PAST CONTEXT HISTORY:\n{json.dumps(history_slice, indent=2)}\n\n"
        f"CURRENT UTTERANCE TO LABEL:\n{json.dumps(target_utterance, indent=2)}\n"
        f"ACTION: Provide labels for the current utterance."
    )
    
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"}
    payload = {
        "model": MODEL_ID,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message}
        ],
        "temperature": 0.0
    }

    session = requests.Session()
    session.trust_env = False 

    for attempt in range(3):
        try:
            response = session.post(URL, headers=headers, json=payload, timeout=60)
            if response.status_code == 200:
                resp_json = response.json()
                if 'choices' in resp_json:
                    content = resp_json['choices'][0]['message']['content']
                    parsed = clean_and_parse_json(content, speaker_name)
                    if parsed: return parsed
                else:
                    print(f"      [API Error] 'choices' missing. Response: {resp_json}")
            else:
                print(f"      [API Error] Status {response.status_code}: {response.text}")
        except Exception as e:
            print(f"      [API Connection Error] {e}")
            time.sleep(2)
    return None

def run_labeling_process():
    for i in range(1, 36):
        unlabeled_path = os.path.join(UNLABELED_DIR, f"file{i}.json")
        context_path = os.path.join(LABELED_DIR, f"fac_{i}.json")
        
        if not os.path.exists(unlabeled_path) or not os.path.exists(context_path):
            continue

        print(f"\n--- Expert Labeling: File {i} ---")
        
        with open(unlabeled_path, 'r', encoding='utf-8') as f:
            unlabeled_data = json.load(f)
        with open(context_path, 'r', encoding='utf-8') as f:
            labeled_context = json.load(f)

        # Handle Dict vs List structure
        unlabeled_list = unlabeled_data["utterances"] if isinstance(unlabeled_data, dict) else unlabeled_data
        context_list = labeled_context["utterances"] if isinstance(labeled_context, dict) else labeled_context

        final_output = []

        for idx, turn in enumerate(unlabeled_list):
            # Take up to 8 turns of history for better AI understanding
            history_slice = context_list[max(0, idx-8):idx]
            
            print(f"   Labeling Turn {idx+1}/{len(unlabeled_list)} ({turn.get('speaker')})")
            ai_labeled_turn = call_expert_labeler_api(history_slice, turn)
            
            if ai_labeled_turn:
                final_output.append(ai_labeled_turn)
            else:
                # Keep original data if API fails to prevent losing text
                final_output.append(turn)

        # Save result
        out_file = os.path.join(OUTPUT_DIR, f"expert_labeled_file{i}.json")
        with open(out_file, 'w', encoding='utf-8') as f:
            json.dump(final_output, f, indent=2, ensure_ascii=False)
        print(f"Finished File {i}")

if __name__ == "__main__":
    run_labeling_process()