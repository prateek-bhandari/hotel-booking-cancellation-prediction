
import requests

url = "http://localhost:11434/api/generate"

payload = {
    "model": "gemma4",
    "prompt": """
    You are an AI assistant for hotel management.

    Explain three practical ways a hotel can manage
    reservations that have a high cancellation risk.

    Keep the explanation simple and practical.
    """,
    "stream": False,
    "think": False,
    "options": {
        "temperature": 0.3,
        "num_predict": 500
    }
}

try:
    response = requests.post(
        url,
        json=payload,
        timeout=180
    )

    response.raise_for_status()

    result = response.json()

    print("Gemma 4 Response:")
    print(result["response"])

except requests.exceptions.RequestException as error:
    print("Ollama API error:", error)
