import os
import asyncio
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

print(f"Loaded GEMINI_API_KEY: {GEMINI_API_KEY[:10]}...{GEMINI_API_KEY[-5:] if len(GEMINI_API_KEY) > 5 else ''}")
print(f"Loaded GEMINI_MODEL: {GEMINI_MODEL}")

if not GEMINI_API_KEY:
    print("No API Key loaded!")
    exit(1)

genai.configure(api_key=GEMINI_API_KEY)

async def test_call():
    model = genai.GenerativeModel(GEMINI_MODEL)
    try:
        print("Calling Gemini generate_content directly...")
        response = model.generate_content("Hello! Are you online? Respond in one sentence.")
        print("Response text:")
        print(response.text)
    except Exception as e:
        print(f"Exception raised: {e}")

asyncio.run(test_call())
