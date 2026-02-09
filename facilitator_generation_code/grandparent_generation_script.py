import os
import json
import time
import requests
import re

# --- UNIVERSITY NETWORK SETUP ---
os.environ['NO_PROXY'] = '*'
os.environ['http_proxy'] = ''
os.environ['https_proxy'] = ''

API_KEY = "KEY"
URL = "https://aigc-api.hkust-gz.edu.cn/v1/chat/completions"
MODEL_ID = "gpt-4o-2024-08-06"

DATASET_PATH = "/Users/apple/StudioProjects/Research Project/dataset/labeled_data"
OUTPUT_ROOT = "/Users/apple/StudioProjects/Research Project/phase1_grandparent_results"

# --- MASTER LABEL RANGES ---
VALID_LABELS = {
    "intent": ["acknowledge", "advise", "agree", "apologise", "arrange", "ask for help", "asking for opinions", "care", "comfort", "complain", "confirm", "criticize", "doubt", "emphasize", "explain", "flaunt", "greet", "inform", "introduce", "invite", "joke", "leave", "oppose", "plan", "praise", "prevent", "refuse", "taunt", "thank", "warn"],
    "dialogue_act": ["greeting", "question", "answer", "statement-opinion", "statement-non-opinion", "apology", "command", "agreement", "disagreement", "acknowledge", "backchannel", "others"],
    "emotion": ["angry", "happy", "sad", "neutral", "frustrated", "excited", "surprise", "fear", "joy", "disgust"],
    "generation_gap_indicator": ["slang mismatch", "perceived disrespect", "stereotyped expectation", "ignored input", "method divergence", "digital disparity", "none"],
    "interruption_role": ["interrupted speaker", "intervening speaker", "none"],
    "interruption_type": ["disruptive intervention", "cooperative assistance", "cooperative agreement", "none"]
}

def clean_and_parse_json(raw_text, speaker_name):
    try:
        match = re.search(r'\{.*\}', raw_text, re.DOTALL)
        if match:
            raw_data = json.loads(match.group())
            # We initialize with AI's text and speaker
            final_turn = {
                "speaker": speaker_name,
                "text": raw_data.get("text", "")
            }
            
            # Use AI's prediction directly without forcing "none"
            # We just normalize the keys so they match your JSON structure
            keys_to_capture = ["intent", "dialogue_act", "emotion", "generation_gap_indicator", "interruption_role", "interruption_type"]
            
            for key in keys_to_capture:
                # Find the key in raw_data (handling potential case differences from AI)
                found_key = next((k for k in raw_data if k.lower() == key.lower()), None)
                if found_key:
                    # Keep AI's raw prediction
                    final_turn[key] = raw_data[found_key]
                else:
                    # Only use "none" if the AI completely forgot to include the key
                    final_turn[key] = "none"
            
            return final_turn
    except:
        return None

def call_gp_api(history_slice, speaker_name):
    system_prompt = f"""You are a {speaker_name} having a conversation with your grandchild. 

### YOUR TASK:
- Read and understand the provided conversation history, specifically the latest turns from your grandchild.
- Analyze the Grandchild's Context, Review the labels attached to your grandchild’s last turn, including their intent, dialogue_act, emotion, and any intergenerational gaps or interruptions affecting the conversation to understand their current state of mind.
- Use Labels Only as Helpers, Treat the grandchild's labels only as context to help you understand the tone and perspective of your grandchild.
- Generate the next response text for {speaker_name} and predict the appropriate labels for your own turn based on the context.

### DEFINITIONS & EXAMPLES:
- generation_gap_indicator:
    * slang mismatch: Confusion caused by age-specific slang.
    * perceived disrespect: Rude or dismissive behavior.
    * stereotyped expectation: Generalizations negatively(e.g., "Kids today are lazy...").
    * ignored input: Disregarding advice/wisdom.
    * method divergence: Traditional vs Modern approaches.
    * digital disparity: Stress/confusion using tech.

### LABEL RANGES (STAY WITHIN THESE):
- intent: {VALID_LABELS['intent']}
- dialogue_act: {VALID_LABELS['dialogue_act']}
- emotion: {VALID_LABELS['emotion']}
- generation_gap_indicator: {VALID_LABELS['generation_gap_indicator']}
- interruption_role: {VALID_LABELS['interruption_role']}
- interruption_type: {VALID_LABELS['interruption_type']}

OUTPUT FORMAT:
Return ONLY a valid JSON object:
{{"speaker": "{speaker_name}", "text": "...", "intent": "", "dialogue_act": "", "emotion": "", "generation_gap_indicator": "", "interruption_role": "", "interruption_type": ""}}"""

    user_message = (
        f"PAST CONVERSATION HISTORY:\n{json.dumps(history_slice, indent=2)}\n\n"
        f"ACTION: Generate the next response for {speaker_name}."
    )
    
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"}
    payload = {
        "model": MODEL_ID,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message}
        ],
        "temperature": 0.0
    }

    session = requests.Session()
    session.trust_env = False 

    for attempt in range(3):
        try:
            print(f"      [API] Requesting Turn (Attempt {attempt+1})...")
            response = session.post(URL, headers=headers, json=payload, timeout=60)
            if response.status_code == 200:
                content = response.json()['choices'][0]['message']['content']
                parsed = clean_and_parse_json(content, speaker_name)
                if parsed: return parsed
        except Exception as e:
            print(f"      [API] Connection error: {e}")
            time.sleep(2)
    return None

def run_experiment():
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    
    for i in range(1, 36):
        file_name = f"transcript_{i}.json"
        file_path = os.path.join(DATASET_PATH, file_name)

        if not os.path.exists(file_path):
            continue

        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        original_utterances = data.get("utterances", [])
        new_utterances = []
        
        print(f"\n--- Processing: {file_name} ---")

        for turn_idx, turn in enumerate(original_utterances):
            original_speaker = turn.get("speaker", "Unknown")
            spk_lower = original_speaker.lower()
            
            is_gp = "grand" in spk_lower and not any(x in spk_lower for x in ["child", "son", "daughter"])
            
            if is_gp:
                print(f"   [PREDICT] Turn {turn_idx+1}/{len(original_utterances)} ({original_speaker})")
                history_slice = new_utterances[-8:] # Increased to 8 for better memory
                
                ai_response = call_gp_api(history_slice, original_speaker)
                
                if ai_response:
                    new_utterances.append(ai_response)
                else:
                    new_utterances.append(turn)
            else:
                print(f"   [KEEP]    Turn {turn_idx+1}/{len(original_utterances)} ({original_speaker})")
                new_utterances.append(turn)

        data["utterances"] = new_utterances
        output_path = os.path.join(OUTPUT_ROOT, f"identity_preserved_{file_name}")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"Finished: {file_name}")

if __name__ == "__main__":
    run_experiment()