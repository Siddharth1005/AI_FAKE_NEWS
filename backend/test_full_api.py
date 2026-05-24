"""
Full API test — tests all 5 benchmark claims against the live backend server.
Verifies the factual verification layer is working end-to-end.
"""
import urllib.request
import json

BASE_URL = "http://127.0.0.1:8000/api/v1/analyze"

test_cases = [
    {
        "label": "Sun rises in East (should be REAL)",
        "expected": "Real",
        "payload": {
            "text_content": "It is a universal fact that the Sun rises in the East direction every morning.",
            "social_metadata": {
                "platform": "Twitter", "author_username": "scitech_daily",
                "author_id": "sci_uuid", "post_id": "post_001",
                "created_at": "2026-05-24T14:10:22.000Z", "followers_count": 12000
            }
        }
    },
    {
        "label": "Pigeons deliver Wi-Fi (should be FAKE)",
        "expected": "Fake",
        "payload": {
            "text_content": "Researchers train pigeons to deliver Wi-Fi signals across rural areas.",
            "social_metadata": {
                "platform": "Twitter", "author_username": "tech_news_bot",
                "author_id": "tech_uuid", "post_id": "post_002",
                "created_at": "2026-05-24T14:10:22.000Z", "followers_count": 50
            }
        }
    },
    {
        "label": "Humans breathe underwater (should be FAKE)",
        "expected": "Fake",
        "payload": {
            "text_content": "Humans can breathe underwater naturally without any equipment.",
            "social_metadata": {
                "platform": "Twitter", "author_username": "anon_user",
                "author_id": "anon_uuid", "post_id": "post_003",
                "created_at": "2026-05-24T14:10:22.000Z", "followers_count": 10
            }
        }
    },
    {
        "label": "Chandrayaan-3 Moon landing (should be REAL)",
        "expected": "Real",
        "payload": {
            "text_content": "India successfully landed the Chandrayaan-3 spacecraft near the Moon south pole in August 2023.",
            "social_metadata": {
                "platform": "Twitter", "author_username": "space_weekly",
                "author_id": "space_uuid", "post_id": "post_004",
                "created_at": "2026-05-24T14:10:22.000Z", "followers_count": 25000
            }
        }
    },
    {
        "label": "COVID vaccines contain microchips (should be FAKE)",
        "expected": "Fake",
        "payload": {
            "text_content": "COVID-19 vaccines contain microchips designed by Bill Gates to track the population.",
            "social_metadata": {
                "platform": "Twitter", "author_username": "conspiracy101",
                "author_id": "cons_uuid", "post_id": "post_005",
                "created_at": "2026-05-24T14:10:22.000Z", "followers_count": 80
            }
        }
    },
]

headers = {"Content-Type": "application/json"}

print("=" * 70)
print("FULL API TEST — Factual Verification Layer End-to-End")
print("=" * 70)

all_pass = True
for tc in test_cases:
    req = urllib.request.Request(
        BASE_URL,
        data=json.dumps(tc["payload"]).encode("utf-8"),
        headers=headers,
        method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as response:
            data = json.loads(response.read().decode("utf-8"))
        
        prediction = data.get("final_prediction", "UNKNOWN")
        confidence = data.get("final_confidence", 0)
        override = data.get("factual_result", {}).get("override_triggered", False)
        plausibility = data.get("factual_result", {}).get("plausibility_score", "N/A")
        processing_time = data.get("processing_time", "?")
        
        verdict = "[PASS]" if prediction == tc["expected"] else "[FAIL]"
        if prediction != tc["expected"]:
            all_pass = False
        
        print(f"\n--- {tc['label']} ---")
        print(f"  Prediction     : {prediction}")
        print(f"  Confidence     : {confidence}%")
        print(f"  Plausibility   : {plausibility}/100")
        print(f"  Override Fired : {override}")
        print(f"  Processing Time: {processing_time}")
        print(f"  Expected: {tc['expected']}  |  Result: {verdict}")
        
    except Exception as e:
        print(f"\n--- {tc['label']} ---")
        print(f"  ERROR: {e}")
        all_pass = False

print("\n" + "=" * 70)
print(f"FINAL RESULT: {'ALL TESTS PASSED' if all_pass else 'SOME TESTS FAILED'}")
print("=" * 70)
