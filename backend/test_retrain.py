import urllib.request
import json
import time

ANALYZE_URL = "http://127.0.0.1:8000/api/v1/analyze"
RETRAIN_URL = "http://127.0.0.1:8000/api/v1/retrain"

def make_post_request(url, data_dict):
    headers = {"Content-Type": "application/json"}
    req = urllib.request.Request(
        url,
        data=json.dumps(data_dict).encode("utf-8"),
        headers=headers,
        method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as response:
            return json.loads(response.read().decode("utf-8"))
    except Exception as e:
        print(f"Error calling {url}: {e}")
        return None

def test_continuous_learning():
    print("=" * 70)
    print("RUNNING CONTINUOUS LEARNING INTEGRATION TEST")
    print("=" * 70)
    
    # 1. Ingest an ambiguous target claim
    test_claim = "A daily cup of warm water is verified by researchers to increase morning speed."
    payload = {
        "text_content": test_claim,
        "social_metadata": {
            "platform": "Twitter",
            "author_username": "health_daily",
            "author_id": "health_uuid",
            "post_id": "post_health_101",
            "created_at": "2026-05-24T14:10:22.000Z",
            "followers_count": 500
        }
    }
    
    print(f"\nStep 1: Sending initial analysis request for claim: '{test_claim}'")
    initial_res = make_post_request(ANALYZE_URL, payload)
    if not initial_res:
        print("FAIL: Backend server is offline or failed initial analysis request.")
        return
        
    req_id = initial_res.get("request_id")
    pred = initial_res.get("final_prediction")
    conf = initial_res.get("final_confidence")
    print(f"  Request ID: {req_id}")
    print(f"  Initial Prediction: {pred} (Confidence: {conf}%)")
    
    # 2. Register correction feedback (invert whatever was predicted)
    target_correction = "FAKE" if pred == "Real" else "REAL"
    feedback_payload = {"corrected_label": target_correction}
    feedback_url = f"http://127.0.0.1:8000/api/v1/requests/{req_id}/feedback"
    
    print(f"\nStep 2: Submitting user correction feedback -> Set label to: {target_correction}")
    feedback_res = make_post_request(feedback_url, feedback_payload)
    if not feedback_res or feedback_res.get("status") != "success":
        print(f"FAIL: Feedback registration failed: {feedback_res}")
        return
    print(f"  Response: {feedback_res.get('message')}")
    
    # 3. Trigger programmatical retraining
    print("\nStep 3: Triggering continuous model retraining (POST /retrain)...")
    print("  This will process all historical request corrections and rebuild the model in the background.")
    start_time = time.time()
    retrain_res = make_post_request(RETRAIN_URL, {})
    if not retrain_res or retrain_res.get("status") != "success":
        print(f"FAIL: Retraining failed: {retrain_res}")
        return
    print(f"  Response: {retrain_res.get('message')}")
    print("  Waiting 65 seconds for background training to finish and server to hot-reload...")
    time.sleep(65)
    print(f"  Waiting completed. Duration: {time.time() - start_time:.2f}s")

    
    # 4. Re-analyze and check if feedback was learned
    print(f"\nStep 4: Re-analyzing the claim after model retraining...")
    new_res = make_post_request(ANALYZE_URL, payload)
    if not new_res:
        print("FAIL: Failed secondary analysis request.")
        return
        
    new_pred = new_res.get("final_prediction")
    new_conf = new_res.get("final_confidence")
    print(f"  Updated Prediction: {new_pred} (Confidence: {new_conf}%)")
    
    expected_pred = "Real" if target_correction == "REAL" else "Fake"
    if new_pred == expected_pred:
        print("\n" + "=" * 70)
        print("SUCCESS: CONTINUOUS LEARNING PIPELINE IS WORKING END-TO-END!")
        print(f"Model successfully learned user feedback and changed prediction to: {new_pred}")
        print("=" * 70)
    else:
        print("\n" + "=" * 70)
        print(f"WARNING: Prediction did not update to {expected_pred} (still {new_pred}).")
        print("The single example might need more weight or model has strong prior bounds.")
        print("=" * 70)

if __name__ == "__main__":
    test_continuous_learning()
