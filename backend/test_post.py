import urllib.request
import json

url = "http://127.0.0.1:8000/api/v1/analyze"
payload = {
    "text_content": "it is a universal truth that Sun Rises in the East direction.",
    "social_metadata": {
        "platform": "Twitter",
        "author_username": "scitech_daily",
        "author_id": "sci_uuid",
        "post_id": "post_456",
        "created_at": "2026-05-24T14:10:22.000Z",
        "followers_count": 12000
    }
}

headers = {
    "Content-Type": "application/json"
}

req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")

try:
    print("Sending POST request to /api/v1/analyze on port 8000...")
    with urllib.request.urlopen(req) as response:
        status_code = response.getcode()
        body = response.read().decode("utf-8")
        print(f"Status Code: {status_code}")
        print("Response Body:")
        print(json.dumps(json.loads(body), indent=2))
except urllib.error.HTTPError as e:
    print(f"HTTP Error: {e.code}")
    print(e.read().decode("utf-8"))
except Exception as e:
    print(f"Error occurred: {e}")
