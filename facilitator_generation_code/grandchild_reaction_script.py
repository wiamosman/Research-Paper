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

# Load from Phase 1 Results
DATASET_PATH = "/Users/apple/StudioProjects/Research Project/phase1_grandparent_results"
OUTPUT_ROOT = "/Users/apple/StudioProjects/Research Project/phase2_grandchild_results"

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
            final_turn = {"speaker": speaker_name, "text": raw_data.get("text", "")}
            for label_key, allowed_list in VALID_LABELS.items():
                found_key = next((k for k in raw_data if k.lower() == label_key.lower()), None)
                if found_key:
                    val = str(raw_data[found_key]).lower().strip().replace("-", "_")
                    final_turn[label_key] = val if val in allowed_list else ("none" if "none" in allowed_list else allowed_list[0])
                else:
                    final_turn[label_key] = "none"
            return final_turn
    except:
        return None

def call_grandchild_api(history_slice, speaker_name):
    system_prompt = f"""You are a {speaker_name} having a conversation with your grandparent. 

### YOUR TASK:
- Read and understand the provided conversation history, specifically the latest turns from your grandparent.
- Analyze your Grandparent's Context, Review the labels attached to your grandparent’s last turn, including their intent, dialogue_act, emotion, and any intergenerational gaps or interruptions affecting the conversation to understand their current state of mind.
- Use Labels as Helpers, Treat the grandparent's labels only as context to help you understand your grandparent's tone and perspective.
- Generate your next response text and predict the labels for your own turn based on the context.

### DEFINITIONS & EXAMPLES:
- generation_gap_indicator:
    * slang mismatch: Confusion caused by age-specific slang (e.g., "vibin", "no cap").
    * perceived disrespect: Rude, dismissive behavior (e.g., "Whatever, you're old").
    * stereotyped expectation: Generalizations (e.g., "Kids today are always on phones").
    * ignored input: Disregarding advice or wisdom.
    * method divergence: Traditional vs Modern non-tech approaches (e.g., mail vs email).
    * digital disparity: Stress/confusion using digital devices.
- interruption_role:
    * interrupted speaker: Your turn was cut off by the other.
    * intervening speaker: You break into the other's turn.
- interruption_type:
    * disruptive intervention: Takes or redirects the floor ("Stop, that’s wrong").
    * cooperative assistance: Helps complete a turn ("—the conference?").
    * cooperative agreement: Brief overlap showing agreement ("Exactly!").

LABEL RANGES:
- intent: {VALID_LABELS['intent']}
- dialogue_act: {VALID_LABELS['dialogue_act']}
- emotion: {VALID_LABELS['emotion']}
- generation_gap_indicator: {VALID_LABELS['generation_gap_indicator']}
- interruption_role: {VALID_LABELS['interruption_role']}
- interruption_type: {VALID_LABELS['interruption_type']}

OUTPUT FORMAT:
Return ONLY a valid JSON object:
{{"speaker": "{speaker_name}", "text": "...", "intent": "", "dialogue_act": "", "emotion": "", "generation_gap_indicator": "", "interruption_role": "", "interruption_type": ""}}"""

    user_message = f"PAST CONVERSATION HISTORY:\n{json.dumps(history_slice, indent=2)}\n\nACTION: Generate the next response for {speaker_name}."
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"}
    payload = {
        "model": MODEL_ID,
        "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_message}],
        "temperature": 0.0
    }

    session = requests.Session()
    session.trust_env = False 

    for attempt in range(3):
        try:
            response = session.post(URL, headers=headers, json=payload, timeout=45)
            res_json = response.json()
            if response.status_code == 200 and 'choices' in res_json:
                content = res_json['choices'][0]['message']['content']
                parsed = clean_and_parse_json(content, speaker_name)
                if parsed: return parsed
            else:
                print(f"API Error: {res_json.get('msg', 'Unknown Status')}")
        except Exception as e:
            print(f"Network error: {e}")
            time.sleep(1)
    return None

def run_phase2():
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    for i in range(1, 36):
        file_name = f"identity_preserved_transcript_{i}.json"
        file_path = os.path.join(DATASET_PATH, file_name)
        if not os.path.exists(file_path): continue
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        new_utterances = []
        for turn_idx, turn in enumerate(data.get("utterances", [])):
            speaker = turn.get("speaker", "Unknown")
            is_gc = any(x in speaker.lower() for x in ["child", "son", "daughter"]) and "grand" in speaker.lower()
            if is_gc:
                print(f"Processing Phase 2: {file_name} Turn {turn_idx}")
                ai_res = call_grandchild_api(new_utterances[-4:], speaker)
                new_utterances.append(ai_res if ai_res else turn)
            else:
                new_utterances.append(turn)
        
        data["utterances"] = new_utterances
        with open(os.path.join(OUTPUT_ROOT, f"phase2_complete_{file_name}"), "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

if __name__ == "__main__":
    run_phase2()