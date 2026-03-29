import os
import json
import logging
from groq import Groq
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Groq client
# The user needs to set GROQ_API_KEY in their environment variables
try:
    client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
except Exception as e:
    logger.warning(f"Groq API key not found or invalid: {e}")
    client = None

# Using the stable, capable LLaMA 3.3 70B model for extraction/generation
MODEL_NAME = "llama-3.3-70b-versatile"

def _get_symptoms_list():
    """Load the master list of 132 symptoms to pass into the prompt."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    symptoms_path = os.path.join(base_dir, "model", "symptoms_list.json")
    try:
        with open(symptoms_path, "r") as f:
            return json.load(f)
    except Exception:
        return []

def extract_symptoms_with_llm(user_input: str, current_symptoms: list = None) -> dict:
    """
    Extracts symptoms from user input, matching them to the canonical list.
    Returns a strict JSON dictionary.
    """
    if not client:
        return {"error": "Groq API key not configured."}
        
    if current_symptoms is None:
        current_symptoms = []
        
    canonical_list = _get_symptoms_list()
    
    system_prompt = f"""You are a medical symptom extraction AI. 
The user will describe how they are feeling, or ask to add/remove symptoms.
Your job is to identify the symptoms and match them ONLY to this canonical list:
{', '.join(canonical_list)}

Currently tracked symptoms for this patient: {current_symptoms}

RULES:
1. Normalize user terms to the canonical list (e.g., "throw up" -> "vomiting", "head hurts" -> "headache").
2. Identify NEW symptoms they are reporting.
3. Identify symptoms they want REMOVED (e.g., "I don't have a fever anymore" -> remove "high_fever").
4. NEVER hallucinate symptoms outside the canonical list.
5. You must respond with STRICT JSON ONLY. No markdown, no conversational text.

EXPECTED JSON FORMAT:
{{
  "new_symptoms": ["symptom1", "symptom2"],
  "remove_symptoms": ["symptom3"],
  "explanation": "Brief reasoning (e.g., mapped 'head hurts' to 'headache')"
}}"""

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_input}
            ],
            response_format={"type": "json_object"},
            temperature=0.1,  # Low temp for deterministic extraction
            max_tokens=300
        )
        
        result_str = response.choices[0].message.content
        logger.info(f"LLM Extraction returned: {result_str}")
        
        # Clean the string from Markdown formatting to ensure valid JSON parsing
        import re
        clean_str = re.sub(r'```(?:json)?\s*|\s*```', '', result_str).strip()
        
        return json.loads(clean_str)
        
    except Exception as e:
        logger.error(f"LLM Extraction Error: {e}")
        return {"error": str(e)}

def update_session_memory(current_symptoms: list, llm_extraction: dict) -> list:
    """
    Updates the session memory list based on the extracted JSON.
    Avoids duplicates.
    """
    updated_list = set(current_symptoms)
    
    # Add new symptoms
    if "new_symptoms" in llm_extraction:
        for sym in llm_extraction["new_symptoms"]:
            updated_list.add(sym)
            
    # Remove negated symptoms
    if "remove_symptoms" in llm_extraction:
        for sym in llm_extraction["remove_symptoms"]:
            updated_list.discard(sym)
            
    return list(updated_list)

def generate_ai_response(
    user_input: str, 
    chat_history: list, 
    tracked_symptoms: list, 
    prediction_result: dict = None
) -> str:
    """
    Generates the final conversational response.
    Behaves smartly:
    - If prediction is passed: explains it + medical disclaimer
    - If no prediction: asks follow-up questions or answers general queries
    """
    if not client:
        return "I'm offline right now because the Groq API key is missing. Please configure it to chat with me!"
        
    # Base system instruction
    system_prompt = """You are HealthBot, a helpful and empathetic AI symptom checker.
You are chatting with a patient. Be compassionate, clear, and concise.

IMPORTANT RULES:
1. Keep responses to 2-3 short paragraphs.
2. If the user asks a general question, answer it politely.
3. If they need to provide more symptoms, ask them specific follow-up questions like "Do you also have a fever?"
"""

    # Build context from current state
    context = f"\n\nCURRENT TRACKED SYMPTOMS: {tracked_symptoms}\n"
    
    if prediction_result and prediction_result.get("success"):
        disease = prediction_result["disease"]
        conf = prediction_result["confidence"]
        conf_str = f"({conf}% confidence)" if conf else "(Confidence unavailable)"
        
        context += f"""
THE ML MODEL HAS MADE A PREDICTION:
Disease: {disease} {conf_str}

=> The patient has provided enough symptoms for a diagnosis.
=> Gently explain what {disease} is, mention the confidence score, and suggest general next steps (e.g., rest, hydration, seeing a doctor).
"""
    elif len(tracked_symptoms) > 0:
        context += """
=> The patient has provided some symptoms, but we need AT LEAST 3 to run the prediction model.
=> Please acknowledge their symptoms and ask follow-up questions to gather more details.
"""
    else:
        context += """
=> No symptoms tracked yet. Greet them and ask how they are feeling today.
"""

    # Assemble messages for Groq
    # chat_history format expects [{"role": "user", "content": "..."}]
    messages = [
        {"role": "system", "content": system_prompt + context}
    ]
    
    # Append last 5 turns for context memory
    messages.extend(chat_history[-5:])
    
    # Append the latest user input
    messages.append({"role": "user", "content": user_input})

    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile", # Slightly larger model for better conversational reasoning
            messages=messages,
            temperature=0.7,
            max_tokens=800
        )
        return response.choices[0].message.content
        
    except Exception as e:
        logger.error(f"LLM Generation Error: {e}")
        return "I'm having trouble thinking right now due to a connection error. Please try again in a moment."
