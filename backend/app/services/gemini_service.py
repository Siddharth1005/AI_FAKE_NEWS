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
        "You are the PRIMARY FACTUAL REASONING ENGINE. Your mission is to perform strict factual validation, "
        "contradiction detection, commonsense reasoning, and scientific/geopolitical plausibility audit on the statement.\n\n"
        "CRITICAL RULES — YOU MUST FOLLOW THESE:\n"
        "1. Do NOT evaluate based on writing tone, grammar quality, sentence smoothness, or clickbait words.\n"
        "2. Do NOT trust a statement simply because it sounds academic, scientific, or highly professional.\n"
        "3. A neutrally worded, grammatically perfect sentence does NOT mean it is factually true.\n"
        "4. Prioritize: factual correctness, logical consistency, scientific realism, historical correctness, and entity relationships.\n"
        "5. Classify the claim into exactly one of these four verdicts:\n"
        "   - 'TRUE': Obvious, verifiable real-world facts with solid evidence.\n"
        "   - 'FAKE': Proven lies, scientific impossibilities, historical contradictions, or complete fabrications.\n"
        "   - 'MISLEADING': Claims that contain a mix of truth and falsehood, spin facts out of context, or add wild conspiracies.\n"
        "   - 'NEEDS REVIEW': Unverifiable claims, ambiguous statements, or things that lack sufficient consensus.\n\n"
        "EXAMPLES OF VERDICTS:\n"
        "- 'Sun rises in the East every morning' → TRUE\n"
        "- 'Researchers train pigeons to deliver Wi-Fi signals' → FAKE (biological/technological impossibility)\n"
        "- 'Narendra Modi is the President of USA' → FAKE (factual entity mismatch)\n"
        "- 'India landed Chandrayaan-3 on the Moon to look for secret alien gold' → MISLEADING (mixes landing fact with wild spin)\n\n"
        f"Statement to Evaluate:\n\"\"\"\n{text}\n\"\"\"\n\n"
        "Your response MUST be a valid JSON object matching exactly this structure:\n"
        "{\n"
        "  \"prediction\": \"TRUE\" | \"FAKE\" | \"MISLEADING\" | \"NEEDS REVIEW\",\n"
        "  \"confidence\": 0 to 100 (integer — how confident are you in your factual verdict?),\n"
        "  \"factual_plausibility\": 0 to 100 (integer — how plausible is this claim based on real-world facts?),\n"
        "  \"scientific_realism\": 0 to 100 (integer — how physically/biologically/technologically realistic is this?),\n"
        "  \"bias_detected\": true | false,\n"
        "  \"clickbait_score\": 0 to 100 (integer representing percentage),\n"
        "  \"emotional_tone\": \"string representing the dominant emotional tone\",\n"
        "  \"risk_factors\": [\n"
        "    \"list of specific factual, scientific, historical, or logical problems found with this claim\"\n"
        "  ],\n"
        "  \"explanation\": \"detailed paragraph: explain exactly WHY this is factually true or false, citing specific scientific, logical, or entity verification reasons\"\n"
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
                
                # Strict normalization of prediction output
                valid_preds = ["TRUE", "FAKE", "MISLEADING", "NEEDS REVIEW"]
                pred_upper = str(parsed_json["prediction"]).upper().strip()
                if pred_upper not in valid_preds:
                    if "TRUE" in pred_upper or "REAL" in pred_upper:
                        parsed_json["prediction"] = "TRUE"
                    elif "FAKE" in pred_upper or "FALSE" in pred_upper:
                        parsed_json["prediction"] = "FAKE"
                    elif "MISLEADING" in pred_upper:
                        parsed_json["prediction"] = "MISLEADING"
                    else:
                        parsed_json["prediction"] = "NEEDS REVIEW"
                else:
                    parsed_json["prediction"] = pred_upper
                
                print(f"Gemini factual analysis completed successfully! Verdict: {parsed_json['prediction']}")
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
        pred = "FAKE"
        confidence = 65
        tone = "Sensational"
        factors = ["Sensational lexical indicators found offline", "High clickbait word matching"]
    else:
        pred = "TRUE"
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

