# Across the Ages: A Multi-Agent LLM Workflow for Bridging Intergenerational Communication Gaps

## 📄 Abstract
Intergenerational communication is critical for fostering mutual understanding, emotional connection, and relational well-being between grandparents and grandchildren. However, differences in communication styles and values often manifest as misunderstandings and social friction, creating persistent communication gaps. 

While LLMs have been proposed as potential mediators, they often struggle to navigate the complex dynamics of intergenerational relationships, failing to recognize the unwritten rules of age-diverse conversations. In this paper, we investigate the capacity of LLMs to act as **intergenerational facilitators** in a family context. Our experimental results demonstrate that providing diagnostic awareness and real-time social cues—such as generation gap indicators and emotional signals—significantly mitigates communication gaps and enhances dialogue fluidity. This work introduces a specialized LLM framework for developing socially intelligent agents capable of bridging the generational divide.


## 📊 Experimental Setup & Data
The project evaluates the model's ability to predict **5 Social Cues**:
1. **Intent**
2. **Dialogue Act**
3. **Emotion**
4. **Interruption Role and Type**
5. **Generation Gap Indication**

### Models Evaluated
We benchmarked **6 Open-Source models** alongside  **Closed-Source models**:

**Open-Source Models:**
* Mistral-7B
* InternLM-2.5-7B
* Qwen2.5-7B
* Qwen2.5-1.5B
* Llama-3.1-8B
* Llama-3.2-3B
  
**Closed-Source Models:**
* GPT-4
* Gemini 3 Flash



## 📂 Project Structure

| Folder | Content Description |
| :--- | :--- |
| `/without facilitator` | Baseline experiments: Prompts and predictions for all models without facilitation logic. |
| `/with facilitator` | Facilitated experiments: Prompts and predictions for all models using the specialized framework. |
| `/facilitator_generation_code` | Source code for the simulated grandparent and grandchild agent behaviors. |


