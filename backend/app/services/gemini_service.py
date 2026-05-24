import os
import json
import asyncio
import google.generativeai as genai
from typing import Dict, Any

# Configure Gemini Client
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)

async def analyze_claim_with_gemini(text: str, max_retries: int = 3, timeout_seconds: float = 8.0) -> Dict[str, Any]:
    """
    Asynchronously analyzes a news claim using Google Gemini API.
    Includes proper error handling, response timeout wrapping, structured JSON validation, 
    and a robust retry mechanism with exponential backoff.
    """
    if not GEMINI_API_KEY:
        print("Warning: GEMINI_API_KEY is not configured in the environment.")
        return get_gemini_fallback_response("Context Auditor credentials are not configured. Could not perform advanced context audit.", text)

    prompt = (
        "You are a STRICT FACTUAL VERIFICATION AI. Your ONLY mission is to determine whether this statement "
        "is factually, scientifically, and logically accurate in the real world.\n\n"
        "CRITICAL RULES — YOU MUST FOLLOW THESE:\n"
        "1. Do NOT evaluate based on writing quality, neutral tone, or formal phrasing.\n"
        "2. Do NOT trust a statement simply because it sounds academic or scientific.\n"
        "3. A well-written, grammatically correct, neutrally-worded sentence does NOT mean it is factually true.\n"
        "4. If a claim is physically impossible, biologically impossible, or technologically impossible, classify it as Fake.\n"
        "5. If no credible, verifiable real-world evidence exists to support this claim, classify it as Fake.\n"
        "6. Evaluate ONLY these four criteria in priority order:\n"
        "   a. factual_correctness: Is this a known, verifiable real-world fact?\n"
        "   b. scientific_realism: Is this physically, biologically, or technologically possible?\n"
        "   c. logical_consistency: Does this contradict known scientific laws or established principles?\n"
        "   d. evidence_existence: Does verifiable, peer-reviewed, or credible public evidence exist for this claim?\n"
        "7. Tone and writing style should have the LOWEST possible influence on your verdict.\n\n"
        "EXAMPLES OF CORRECT CLASSIFICATION:\n"
        "- 'Sun rises in the East' → Real (established astronomical fact)\n"
        "- 'Researchers train pigeons to deliver Wi-Fi signals' → Fake (biological/technological impossibility)\n"
        "- 'Humans can breathe underwater naturally' → Fake (biological impossibility)\n"
        "- 'India landed Chandrayaan-3 on the Moon' → Real (verifiable event)\n\n"
        f"Statement to Evaluate:\n\"\"\"\n{text}\n\"\"\"\n\n"
        "Your response MUST be a valid JSON object matching exactly this structure:\n"
        "{\n"
        "  \"prediction\": \"Fake\" | \"Real\",\n"
        "  \"confidence\": 0 to 100 (integer — how confident are you in your factual verdict?),\n"
        "  \"factual_plausibility\": 0 to 100 (integer — how plausible is this claim based on real-world facts?),\n"
        "  \"scientific_realism\": 0 to 100 (integer — how physically/biologically/technologically realistic is this?),\n"
        "  \"bias_detected\": true | false,\n"
        "  \"clickbait_score\": 0 to 100 (integer representing percentage),\n"
        "  \"emotional_tone\": \"string representing the dominant emotional tone (e.g., Fear, Sensational, Neutral)\",\n"
        "  \"risk_factors\": [\n"
        "    \"list of specific factual, scientific, or logical problems found with this claim\"\n"
        "  ],\n"
        "  \"explanation\": \"detailed paragraph: explain exactly WHY this is factually true or false, citing specific scientific or logical reasons\"\n"
        "}"
    )

    generation_config = {
        "response_mime_type": "application/json",
        "temperature": 0.1  # Lower temperature = more deterministic, factual outputs
    }

    backoff = 1.0
    for attempt in range(1, max_retries + 1):
        try:
            print(f"Interrogating Gemini model '{GEMINI_MODEL}' (Attempt {attempt}/{max_retries})...")
            
            # Execute Gemini call inside a thread pool to avoid blocking the asyncio loop, wrapped in wait_for
            model = genai.GenerativeModel(GEMINI_MODEL)
            loop = asyncio.get_event_loop()
            
            response = await asyncio.wait_for(
                loop.run_in_executor(
                    None,
                    lambda: model.generate_content(prompt, generation_config=generation_config)
                ),
                timeout=timeout_seconds
            )
            
            # Clean up the output in case the API wrapped it in markdown code fences
            raw_text = response.text.strip()
            if raw_text.startswith("```"):
                if raw_text.startswith("```json"):
                    raw_text = raw_text[7:]
                else:
                    raw_text = raw_text[3:]
                if raw_text.endswith("```"):
                    raw_text = raw_text[:-3]
                raw_text = raw_text.strip()
                
            parsed_json = json.loads(raw_text)
            
            # Basic validation of the required fields
            required_keys = ["prediction", "confidence", "bias_detected", "clickbait_score", "emotional_tone", "risk_factors", "explanation"]
            if all(k in parsed_json for k in required_keys):
                # Ensure correct types
                parsed_json["confidence"] = int(parsed_json["confidence"])
                parsed_json["clickbait_score"] = int(parsed_json["clickbait_score"])
                parsed_json["bias_detected"] = bool(parsed_json["bias_detected"])
                # Normalize new factual fields (with safe defaults)
                parsed_json["factual_plausibility"] = int(parsed_json.get("factual_plausibility", parsed_json["confidence"]))
                parsed_json["scientific_realism"] = int(parsed_json.get("scientific_realism", parsed_json["confidence"]))
                if parsed_json["prediction"] not in ["Fake", "Real"]:
                    parsed_json["prediction"] = "Fake" if parsed_json["prediction"].lower() == "fake" else "Real"
                
                print("Gemini factual analysis completed successfully!")
                return parsed_json
            else:
                raise ValueError("Parsed JSON is missing one or more required fields.")
                
        except asyncio.TimeoutError:
            print(f"Gemini API request timed out after {timeout_seconds}s on attempt {attempt}.")
        except Exception as e:
            print(f"Error calling Gemini on attempt {attempt}: {e}")
            
        # If not on the last attempt, wait before retrying
        if attempt < max_retries:
            print(f"Retrying Gemini query in {backoff:.1f}s...")
            await asyncio.sleep(backoff)
            backoff *= 2.0

    print("Contextual audit failed or exhausted all retries. Falling back to local offline heuristic reports.")
    return get_gemini_fallback_response("API limits exceeded or network timeout. Reverting to secondary model prediction.", text)

def get_gemini_fallback_response(message: str, text: str = "") -> Dict[str, Any]:
    """Generates a structured fallback response if the Gemini API call fails, using simple lexical heuristics."""
    clickbait_words = ["shocking", "must watch", "conspiracy", "unbelievable", "exposed", "miracle", "hidden"]
    text_lower = text.lower()
    
    has_clickbait = any(w in text_lower for w in clickbait_words)
    exclamation_count = text.count("!")
    
    if has_clickbait or exclamation_count > 1:
        pred = "Fake"
        confidence = 65
        tone = "Sensational"
        factors = ["Sensational lexical indicators found offline", "High clickbait word matching"]
    else:
        pred = "Real"
        confidence = 60
        tone = "Neutral"
        factors = ["No obvious sensationalism found offline", "Relying on structural heuristics"]
        
    return {
        "prediction": pred,
        "confidence": confidence,
        "bias_detected": has_clickbait,
        "clickbait_score": 75 if has_clickbait else 15,
        "emotional_tone": tone,
        "risk_factors": factors + ["Advanced context audit offline", "Relying strictly on local predictions"],
        "explanation": f"Detailed AI-based analysis is currently offline. {message}"
    }
